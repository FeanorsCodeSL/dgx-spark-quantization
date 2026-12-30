from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import secrets
import struct
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import zipfile

import pytest

import muse_score_runtime as runtime


EOS = 200001
WIDTH = 202048
LAST = WIDTH - 1
MODEL = "muse-test"


@pytest.fixture
def folder():
    with TemporaryDirectory() as name:
        yield Path(name)


@pytest.fixture
def checkout(folder, monkeypatch):
    root = folder / "lightning"
    root.mkdir()
    for name, edits in runtime.PATCHES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(anchor for anchor, _, _ in edits))
    (root / "Cargo.lock").write_bytes(b"untouched")
    git = {"head": runtime.LIGHTNING_REVISION, "status": ""}

    def run(command, **kwargs):
        operation = command[command.index("-C") + 2:]
        if operation[0] == "archive":
            output = io.BytesIO()
            with zipfile.ZipFile(output, "w") as archive:
                for file in root.rglob("*"):
                    if file.is_file():
                        archive.write(file, file.relative_to(root))
            data = output.getvalue()
        elif operation[0] == "status":
            data = git["status"].encode()
        elif operation[-1] == "HEAD":
            data = git["head"].encode()
        else:
            data = str(root).encode()
        return subprocess.CompletedProcess(command, 0, stdout=data)

    monkeypatch.setattr(subprocess, "run", run)
    return root, git


def test_staging_changes_only_copy_and_preserves_binary_inputs(checkout, folder):
    source, _ = checkout
    target = folder / "score"
    originals = {name: (source / name).read_bytes() for name in runtime.PATCHES}
    runtime.stage(source, target)
    assert (target / "Cargo.lock").read_bytes() == b"untouched"
    for name, original in originals.items():
        assert (source / name).read_bytes() == original
        assert (target / name).read_bytes() != original
    with pytest.raises(ValueError, match="new directory"):
        runtime.stage(source, target)
    with pytest.raises(ValueError, match="outside"):
        runtime.stage(source, source / "nested")


@pytest.mark.parametrize(("field", "invalid"), [("head", "0" * 40), ("status", "?? injected.rs")])
def test_unpinned_or_dirty_source_cannot_create_stage(checkout, folder, field, invalid):
    source, git = checkout
    git[field] = invalid
    with pytest.raises(ValueError, match="Lightning"):
        runtime.stage(source, folder / "score")
    assert not (folder / "score").exists()


@pytest.mark.parametrize("copies", [0, 2])
def test_missing_or_ambiguous_patch_target_aborts_before_extraction(checkout, folder, copies):
    source, _ = checkout
    driver = source / "cuda/models/muse_glimmer15/glimmer15_driver.cu"
    driver.write_bytes(driver.read_bytes() * copies)
    with pytest.raises(ValueError, match="patch target"):
        runtime.stage(source, folder / "score")
    assert not (folder / "score").exists()


def snapshot(seed, length):
    data = bytearray(struct.pack("<QQQ", seed, length, WIDTH) + struct.pack("<f", 999.5) * WIDTH)
    struct.pack_into("<f", data, 24 + EOS * 4, 1000)
    struct.pack_into("<f", data, 24 + LAST * 4, -1000)
    return data


class LightningHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_json(self, data, status=200):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/v1/models" or self.headers.get("Authorization") != "Bearer local":
            return self.send_error(403)
        self.send_json({"object": "list", "data": [self.server.model]})

    def do_POST(self):
        if self.path != "/v1/completions" or self.headers.get("Authorization") != "Bearer local":
            return self.send_error(403)
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(request)
        length, seed = len(request["muse_prefix"]), request["seed"]
        reply = {
            "object": "text_completion", "model": MODEL, "muse_seed": seed, "muse_token": EOS,
            "choices": [{"index": 0, "finish_reason": "length", "text": ""}],
            "usage": {"prompt_tokens": length, "completion_tokens": 1, "total_tokens": length + 1,
                      "prompt_tokens_details": {"cached_tokens": 0}},
            "timings": {"prefill_tokens": length, "decode_tokens": 1, "cached_tokens": 0,
                        "draft_proposed_tokens": 0, "draft_accepted_tokens": 0},
        }
        reply.update(self.server.reply)
        data = self.server.transform(snapshot(seed, length))
        if data is not None:
            with (self.server.folder / f"{seed}.bin").open("xb") as file:
                file.write(data)
        self.send_json(reply, self.server.status)


@pytest.fixture
def server(folder):
    with ThreadingHTTPServer(("127.0.0.1", 0), LightningHandler) as listener:
        listener.folder = folder
        listener.model = {"id": MODEL, "max_concurrency": 1, "max_model_len": 32, "owned_by": "hdlab"}
        listener.requests = []
        listener.reply = {}
        listener.status = 200
        listener.transform = lambda data: data
        listener.url = f"http://127.0.0.1:{listener.server_port}/v1"
        thread = Thread(target=listener.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield listener
        finally:
            listener.shutdown()
            thread.join()


@pytest.fixture
def scorer(server):
    with closing(runtime.MuseScorer(url=server.url, model=MODEL, exchange=server.folder)) as client:
        yield client


def test_score_preserves_raw_ids_and_normalizes_the_full_tail_and_eos(scorer, server, monkeypatch):
    seeds = iter([0, (1 << 63) - 2])
    monkeypatch.setattr(secrets, "randbelow", lambda bound: next(seeds))
    for seed in [1, (1 << 63) - 1]:
        scores, top = scorer.score((0, EOS, LAST), [EOS, 1, LAST, LAST])
        assert server.requests[-1] == {
            "model": MODEL, "muse_prefix": [0, EOS, LAST], "max_tokens": 1, "seed": seed,
            "ignore_eos": True, "temperature": 0, "repetition_penalty": 1, "top_p": 1, "min_p": 0,
        }
        assert top == EOS
        denominator = math.log(1 + (WIDTH - 2) * math.exp(-0.5))
        assert scores == pytest.approx({EOS: -denominator, 1: -0.5 - denominator, LAST: -2000 - denominator},
                                       rel=0, abs=1e-10)
        assert not list(server.folder.iterdir())


@pytest.mark.parametrize("ids", [[], [-1], [WIDTH], [True], [1.5], "1", b"1"])
def test_invalid_prefix_or_target_sends_no_completion(scorer, server, ids):
    with pytest.raises(ValueError, match="token"):
        scorer.score(ids, [0])
    with pytest.raises(ValueError, match="token"):
        scorer.score([0], ids)
    assert not server.requests


def test_full_context_sends_no_completion(scorer, server):
    with pytest.raises(ValueError, match="room"):
        scorer.score([0] * 32, [0])
    assert not server.requests


@pytest.mark.parametrize("url", [
    "http://0.0.0.0:80/v1", "http://127.0.0.1:8080@remote.example/v1", "http://localhost:80/v1",
    "http://127.0.0.1:65536/v1", "http://127.0.0.1:80/v1?redirect", "http://127.0.0.1:80",
])
def test_only_literal_loopback_service_urls_are_accepted(folder, url):
    with pytest.raises(ValueError, match="loopback"):
        runtime.MuseScorer(url=url, model=MODEL, exchange=folder)


@pytest.mark.parametrize("invalid", [{"id": "stale"}, {"max_concurrency": 2}, {"max_model_len": False}])
def test_identity_and_slot_count_checked_before_scoring(server, invalid):
    server.model.update(invalid)
    with pytest.raises(ValueError):
        runtime.MuseScorer(url=server.url, model=MODEL, exchange=server.folder)
    assert not server.requests


def test_stale_file_blocks_request_and_remains_untouched(server, scorer, monkeypatch):
    monkeypatch.setattr(secrets, "randbelow", lambda bound: 9)
    stale = server.folder / "10.bin"
    stale.write_bytes(snapshot(10, 1))
    with pytest.raises(ValueError, match="stale"):
        scorer.score([1], [2])
    assert not server.requests
    assert stale.read_bytes() == snapshot(10, 1)


@pytest.mark.parametrize("transform", [
    pytest.param(lambda data: None, id="absent"),
    pytest.param(lambda data: data[:-1], id="truncated"),
    pytest.param(lambda data: data + b"x", id="oversized"),
    pytest.param(lambda data: bytes(8) + data[8:], id="wrong-seed"),
    pytest.param(lambda data: data[:8] + bytes(8) + data[16:], id="wrong-prefix-length"),
    pytest.param(lambda data: data[:16] + bytes(8) + data[24:], id="wrong-width"),
    pytest.param(lambda data: data[:-4] + struct.pack("<f", math.nan), id="unrequested-nan"),
    pytest.param(lambda data: data[:-4] + struct.pack("<f", -math.inf), id="unrequested-infinite"),
])
def test_bad_snapshot_raises_and_releases_transient_file(server, scorer, transform):
    server.transform = transform
    with pytest.raises(ValueError, match="scoring file|nonfinite"):
        scorer.score([1], [1])
    assert not list(server.folder.iterdir())


@pytest.mark.parametrize("invalid", [
    {"model": "other"}, {"muse_seed": -1}, {"muse_token": 1}, {"muse_token": True}, {"choices": []},
    {"usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}},
    {"timings": {"prefill_tokens": 1, "cached_tokens": 1, "decode_tokens": 1,
                 "draft_proposed_tokens": 0, "draft_accepted_tokens": 0}},
    {"timings": {"prefill_tokens": 1, "cached_tokens": 0, "decode_tokens": 1,
                 "draft_proposed_tokens": 1, "draft_accepted_tokens": 0}},
])
def test_inconsistent_reply_stops_scoring_and_discards_file(server, scorer, invalid):
    server.reply = invalid
    with pytest.raises(ValueError):
        scorer.score([1], [2])
    assert not list(server.folder.iterdir())


def test_http_error_discards_even_a_complete_snapshot(server, scorer):
    server.status = 500
    server.reply = {"error": "diagnostic" * 2048}
    with pytest.raises(ValueError, match="HTTP 500"):
        scorer.score([1], [2])
    assert not list(server.folder.iterdir())
    server.status = 200
    server.reply = {}
    scores, greedy = scorer.score([1], [EOS])
    assert greedy == EOS and scores[EOS] < 0
