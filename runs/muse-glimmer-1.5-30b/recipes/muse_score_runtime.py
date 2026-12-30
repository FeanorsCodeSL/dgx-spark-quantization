from __future__ import annotations

import argparse
from collections.abc import Sequence
from http.client import HTTPConnection
import io
import json
import math
import re
import secrets
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

from muse_serve import LIGHTNING_REVISION, require

VOCAB_SIZE = 202048
HEADER = struct.Struct("<QQQ")
SNAPSHOT_BYTES = HEADER.size + VOCAB_SIZE * 4

LAUNCH_CHECK = """        let exchange = PathBuf::from(std::env::var_os("MUSE_SCORE_DIR").context("missing MUSE_SCORE_DIR")?);
        ensure!(exchange.is_absolute() && exchange.is_dir(), "invalid MUSE_SCORE_DIR");
        ensure!(
            listen.parse::<std::net::SocketAddr>()?.ip().is_loopback()
                && keys.len() == 1 && keys[0] == "local"
                && replicas == 1 && slots == Some(1) && prefix_cache == Some(PrefixCacheMode::Off),
            "scoring requires loopback, key local, one replica and slot, and --prefix-cache off"
        );
"""

RAW_PREFIX = """        ensure!(
            model.live && model.muse_glimmer && model.width == 202048
                && r.prompt.is_none() && !r.muse_prefix.is_empty()
                && r.muse_prefix.iter().all(|&id| (id as usize) < model.width),
            "invalid Muse prefix"
        );
        (r.muse_prefix, String::new(), false)"""

SCORE_CHECK = """    ensure!(
        !chat && !r.stream && r.ignore_eos && r.seed.is_some_and(|s| s > 0) && max == 1
            && grammar.is_none() && guard.is_none() && lora_pack == 0
            && stops.is_empty() && r.stop_token_ids.is_empty()
            && sampler.temperature == 0. && sampler.top_p == 1. && sampler.min_p == 0.
            && sampler.top_k == 0 && sampler.repetition_penalty == 1.
            && sampler.presence_penalty == 0. && sampler.frequency_penalty == 0. && !logs,
        "expected one unmodified Muse score"
    );
"""

SCORE_REPLY = """        ensure!(self.accepted.len() == 1, "expected one Muse draw");
        v["muse_seed"] = json!(self.r.sampler.rng_seed);
        v["muse_token"] = json!(self.accepted[0]);
"""

EXPORT_LOGITS = """
    if (samples && p.slots[0].sampler.rng_seed) {
        const auto& slot = p.slots[0];
        const auto& sampler = slot.sampler;
        const auto* dir = std::getenv("MUSE_SCORE_DIR");
        if (!dir || !*dir || samples != 1 || p.num_slots != 1 || propose || verify ||
            !slot.row_count || !p.rows[p.num_rows - 1].sample || sampler.rng_seed > INT64_MAX ||
            sampler.remaining_tokens != 1 || sampler.temperature || has_penalties(sampler))
            return abi::status(1, "invalid Muse scoring step");
        if (!cuda_ok(cudaMemcpy(b.host_logits.data(), b.d_logits, vocab * sizeof(float), cudaMemcpyDeviceToHost)))
            return abi::status(2, "Muse scoring download failed");
        const auto file = std::filesystem::path(dir) / (std::to_string(sampler.rng_seed) + ".bin");
        auto* fp = std::fopen(file.string().c_str(), "wbx");
        if (!fp) return abi::status(2, "cannot create Muse scoring file");
        const uint64_t header[] = {sampler.rng_seed, slot.committed_pos + slot.row_count, vocab};
        const bool ok = std::fwrite(header, sizeof(header), 1, fp) == 1 &&
                        std::fwrite(b.host_logits.data(), sizeof(float), vocab, fp) == vocab;
        if (std::fclose(fp) || !ok) return abi::status(2, "Muse scoring write failed");
    }
"""

PATCHES = {
    "crates/hdlab-serve/src/main.rs": [
        ("        let mut launch = if let Some(mut profile) = profile {", LAUNCH_CHECK, "before"),
    ],
    "crates/hdlab-serve/src/request.rs": [
        ("    pub prompt: Option<String>,", "\n    pub muse_prefix: Vec<u32>,", "after"),
        ('        let p = r.prompt.as_ref().context("prompt required")?;\n'
         '        (vocab.encode(p)?, p.clone(), false)', RAW_PREFIX, "replace"),
        ("    validate(&sampler, model.width, 20)?;", SCORE_CHECK, "before"),
    ],
    "crates/hdlab-serve/src/response.rs": [
        ('        v["timings"] = self.timings();', SCORE_REPLY, "before"),
    ],
    "cuda/models/muse_glimmer15/glimmer15_driver.cu": [
        ('        return abi::status(2, "target synchronization failed");', EXPORT_LOGITS, "after"),
    ],
}


class MuseScorer:
    def __init__(self, *, url: str, model: str, exchange: Path):
        endpoint = re.fullmatch(r"http://(127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})/v1", url)
        require(endpoint is not None and int(endpoint[2]) <= 65535, "expected loopback HTTP URL ending in /v1")
        require(isinstance(model, str) and model.strip(), "missing model")
        require(exchange.is_absolute() and exchange.is_dir() and not exchange.is_symlink(),
                "expected an absolute scoring directory")
        self.exchange = exchange
        self.model = model
        self._http = HTTPConnection(endpoint[1].strip("[]"), int(endpoint[2]), timeout=120)
        try:
            listing = self._request("/v1/models")
            data = listing.get("data")
            require(listing.get("object") == "list" and isinstance(data, list) and len(data) == 1
                    and isinstance(data[0], dict) and data[0].get("id") == model and data[0].get("owned_by") == "hdlab",
                    "unexpected Lightning model")
            _expect_counts(data[0], max_concurrency=1)
            self.context = data[0].get("max_model_len")
            require(type(self.context) is int and self.context > 1, "invalid model context")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._http.close()

    def score(self, prefix: Sequence[int], targets: Sequence[int]) -> tuple[dict[int, float], int]:
        tokens = _token_ids(prefix)
        requested = _token_ids(targets)
        require(len(tokens) < self.context, "prefix leaves no room for one token")
        seed = secrets.randbelow((1 << 63) - 1) + 1
        snapshot = self.exchange / f"{seed}.bin"
        require(not snapshot.exists() and not snapshot.is_symlink(), "stale scoring file")
        try:
            response = self._request("/v1/completions", {
                "model": self.model, "muse_prefix": tokens, "seed": seed, "max_tokens": 1,
                "temperature": 0, "top_p": 1, "min_p": 0, "repetition_penalty": 1, "ignore_eos": True,
            })
            greedy = _check_reply(response, self.model, seed, len(tokens))
            require(snapshot.is_file() and not snapshot.is_symlink(), "missing or redirected scoring file")
            with snapshot.open("rb") as stream:
                raw = stream.read(SNAPSHOT_BYTES + 1)
        finally:
            snapshot.unlink(missing_ok=True)
        require(len(raw) == SNAPSHOT_BYTES and HEADER.unpack_from(raw) == (seed, len(tokens), VOCAB_SIZE),
                "invalid scoring file size or header")
        return _log_probabilities(raw, requested, greedy), greedy

    def _request(self, path: str, body: dict | None = None) -> dict:
        headers = {"Authorization": "Bearer local", "Content-Type": "application/json"}
        if body is None:
            self._http.request("GET", path, headers=headers)
        else:
            self._http.request("POST", path, json.dumps(body), headers)
        with self._http.getresponse() as response:
            if response.status != 200:
                self._http.close()
                raise ValueError(f"Lightning {path} returned HTTP {response.status}")
            data = json.load(response)
            require(isinstance(data, dict), "malformed Lightning response")
            return data


def _token_ids(ids: Sequence[int]) -> list[int]:
    require(isinstance(ids, Sequence) and not isinstance(ids, (str, bytes, bytearray)), "expected token sequence")
    values = list(ids)
    require(values and all(type(token) is int and 0 <= token < VOCAB_SIZE for token in values),
            "expected nonempty Muse token IDs in vocabulary")
    return values


def _expect_counts(data: dict, **counts: int) -> None:
    for key, expected in counts.items():
        require(isinstance(data, dict) and type(data.get(key)) is int and data[key] == expected,
                f"missing or incorrect {key}")


def _check_reply(response: dict, model: str, seed: int, length: int) -> int:
    require(response.get("model") == model and response.get("object") == "text_completion",
            "unexpected completion model or type")
    _expect_counts(response, muse_seed=seed)
    greedy = response.get("muse_token")
    require(type(greedy) is int and 0 <= greedy < VOCAB_SIZE, "missing or invalid greedy token")
    choices = response.get("choices")
    require(isinstance(choices, list) and len(choices) == 1, "expected one completion")
    _expect_counts(choices[0], index=0)
    require(choices[0].get("finish_reason") == "length" and isinstance(choices[0].get("text"), str),
            "incomplete one-token response")
    usage = response.get("usage")
    _expect_counts(usage, prompt_tokens=length, completion_tokens=1, total_tokens=length + 1)
    _expect_counts(usage.get("prompt_tokens_details"), cached_tokens=0)
    _expect_counts(response.get("timings"), prefill_tokens=length, cached_tokens=0,
                   decode_tokens=1, draft_proposed_tokens=0, draft_accepted_tokens=0)
    return greedy


def _log_probabilities(raw: bytes, requested: list[int], greedy: int) -> dict[int, float]:
    try:
        import numpy as np
    except ImportError:
        scores = struct.unpack_from(f"<{VOCAB_SIZE}f", raw, HEADER.size)
        require(all(map(math.isfinite, scores)), "nonfinite Muse logits")
        peak = max(scores)
        require(scores.index(peak) == greedy, "greedy token disagrees with logits")
        normalizer = math.log(math.fsum(math.exp(value - peak) for value in scores))
        return {token: (scores[token] - peak) - normalizer for token in requested}

    scores = np.frombuffer(raw, dtype="<f4", offset=HEADER.size)
    require(np.isfinite(scores).all(), "nonfinite Muse logits")
    require(int(scores.argmax()) == greedy, "greedy token disagrees with logits")
    peak = float(scores[greedy])
    shifted = np.subtract(scores, peak, dtype=np.float64)
    normalizer = math.log(np.exp(shifted, out=shifted).sum())
    return {token: (float(scores[token]) - peak) - normalizer for token in requested}


def stage(lightning: Path, destination: Path) -> None:
    source = lightning.resolve(strict=True)
    target = destination.resolve()
    if target.is_relative_to(source) or target.exists() or destination.is_symlink():
        raise ValueError("stage must be a new directory outside Lightning")

    def git(*args: str) -> bytes:
        command = ["git", "--no-optional-locks", "--no-replace-objects", "-C", str(source), *args]
        return subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout

    if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != source:
        raise ValueError("expected Lightning repository root")
    if git("rev-parse", "HEAD").decode().strip() != LIGHTNING_REVISION:
        raise ValueError(f"expected Lightning {LIGHTNING_REVISION}")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("expected clean Lightning checkout")

    with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", LIGHTNING_REVISION))) as archive:
        changes = {}
        for name, edits in PATCHES.items():
            text = archive.read(name).decode().replace("\r\n", "\n")
            for anchor, body, location in edits:
                if text.count(anchor) != 1:
                    raise ValueError(f"unexpected Lightning patch target in {name}")
                replacement = {"before": body + anchor, "after": anchor + body, "replace": body}
                text = text.replace(anchor, replacement[location])
            changes[name] = text
        target.mkdir()
        archive.extractall(target)
        for name, text in changes.items():
            (target / name).write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage a separate Muse scoring build of Lightning")
    parser.add_argument("--lightning", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    try:
        stage(args.lightning, args.stage)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        print(f"staging failed: {exc}", file=sys.stderr)
        return 1
    print(args.stage.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
