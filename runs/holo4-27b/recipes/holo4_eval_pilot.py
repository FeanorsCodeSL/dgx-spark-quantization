from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

SEED = 42
NUMBER_RE = re.compile(r"(?:####|\\boxed\{|\*\*Final Answer:?\*\*:?|Final Answer:|The answer is:?)\s*\*?\*?\$?(-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)\.?\*?\*?\}?", re.I)
ANSWER_RE = re.compile(r"(?:\*\*Answer:?\*\*:?|Answer:|(?:the\s+)?(?:final\s+)?answer\s+is:?\s*\*?\*?)\s*\*?\*?\(?([A-J])\)?\b", re.I)
BARE_LETTER_RE = re.compile(r"^\s*\*?\*?\(?([A-J])\)?\.?\*?\*?\s*$")
BARE_NUM_RE = re.compile(r"^\s*\*?\*?\$?(-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)\.?\*?\*?\s*$")


def sel_key(task: str, item_id: str) -> str:
    return hashlib.sha256(json.dumps([SEED, f"{task}/{item_id}"], separators=(",", ":")).encode()).hexdigest()


def load_pilot_items(bench_dir: Path, count: int = 16) -> list[dict]:
    import pyarrow.parquet as pq

    items = []

    g_tbl = pq.read_table(bench_dir / "gsm8k.parquet").to_pylist()
    g_rows = [(sel_key("gsm8k", str(i)), i, r) for i, r in enumerate(g_tbl)]
    g_rows.sort(key=lambda x: x[0])
    for _, idx, r in g_rows[:count]:
        m = NUMBER_RE.search(r["answer"])
        gold = m.group(1).replace(",", "") if m else ""
        prompt = (
            "Solve the math problem carefully and end your final answer with a line of the form `#### <number>`.\n\n"
            + r["question"]
        )
        items.append({"id": f"gsm8k/{idx}", "task": "gsm8k", "prompt": prompt, "gold": gold})

    m_tbl = pq.read_table(bench_dir / "mmlu_pro.parquet").to_pylist()
    m_cs = [r for r in m_tbl if str(r.get("category", "")).lower() == "computer science"]
    m_rows = [(sel_key("mmlu_pro", str(r["question_id"])), r) for r in m_cs]
    m_rows.sort(key=lambda x: x[0])
    letters = "ABCDEFGHIJ"
    for _, r in m_rows[:count]:
        opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(r["options"]))
        prompt = (
            "Choose the single best answer option and end your reply with a final line `Answer: X` where X is one uppercase letter.\n\n"
            f"Question: {r['question']}\n\nOptions:\n{opts}"
        )
        items.append({"id": f"mmlu_pro/{r['question_id']}", "task": "mmlu_pro", "prompt": prompt, "gold": str(r["answer"]).strip().upper()})

    return items


def score_answer(task: str, text: str, gold: str) -> tuple[bool, str | None]:
    if task == "gsm8k":
        matches = NUMBER_RE.findall(text)
        if matches:
            pred = matches[-1].replace(",", "")
        else:
            lines = [ln for ln in text.strip().splitlines() if ln.strip()]
            bm = BARE_NUM_RE.match(lines[-1]) if lines else None
            if not bm:
                return False, None
            pred = bm.group(1).replace(",", "")
        try:
            ok = abs(float(pred) - float(gold)) < 1e-6
        except Exception:
            ok = pred == gold
        return ok, pred
    else:
        matches = ANSWER_RE.findall(text)
        if matches:
            pred = matches[-1].upper()
            return pred == gold, pred
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        bm = BARE_LETTER_RE.match(lines[-1]) if lines else None
        if bm:
            pred = bm.group(1).upper()
            return pred == gold, pred
        return False, None


def run_openai(items: list[dict], base_url: str, model_id: str, thinking: bool = False) -> list[dict]:
    results = []
    for i, it in enumerate(items):
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": it["prompt"]}],
            "temperature": 0.0,
            "max_tokens": 2048,
            "reasoning_effort": "medium" if thinking else "none",
        }
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.time() - t0
            msg = body["choices"][0]["message"]
            content = msg.get("content") or ""
            ok, pred = score_answer(it["task"], content, it["gold"])
            usage = body.get("usage") or {}
            row = {
                "id": it["id"],
                "task": it["task"],
                "gold": it["gold"],
                "pred": pred,
                "correct": ok,
                "finish_reason": body["choices"][0].get("finish_reason"),
                "completion_tokens": usage.get("completion_tokens"),
                "elapsed_s": round(dt, 3),
                "tail": content[-140:],
            }
        except Exception as e:
            row = {"id": it["id"], "task": it["task"], "gold": it["gold"], "pred": None, "correct": False, "error": str(e), "elapsed_s": round(time.time() - t0, 3)}
        results.append(row)
        print(f"[{i+1:02d}/{len(items)}] {row['id']} ok={row['correct']} pred={row['pred']} gold={row['gold']} ({row['elapsed_s']}s)", flush=True)
    return results


def run_transformers(items: list[dict], model_dir: Path, thinking: bool = False) -> list[dict]:
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(str(model_dir))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False).to("cuda:0")
    model.eval()
    results = []
    with torch.inference_mode():
        for i, it in enumerate(items):
            prompt = proc.apply_chat_template(
                [{"role": "user", "content": it["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
            enc = proc.tokenizer(prompt, return_tensors="pt").to("cuda:0")
            in_len = int(enc["input_ids"].shape[1])
            t0 = time.time()
            gen = model.generate(**enc, max_new_tokens=2048, do_sample=False)
            dt = time.time() - t0
            new_ids = gen[0, in_len:]
            raw = proc.tokenizer.decode(new_ids, skip_special_tokens=True)
            content = raw.split("</think>")[-1].strip() if "</think>" in raw else raw
            ok, pred = score_answer(it["task"], content, it["gold"])
            row = {
                "id": it["id"],
                "task": it["task"],
                "gold": it["gold"],
                "pred": pred,
                "correct": ok,
                "completion_tokens": int(new_ids.shape[0]),
                "elapsed_s": round(dt, 3),
                "tail": content[-140:],
            }
            results.append(row)
            print(f"[{i+1:02d}/{len(items)}] {row['id']} ok={row['correct']} pred={row['pred']} gold={row['gold']} ({row['elapsed_s']}s)", flush=True)
            del enc, gen
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("openai", "transformers"), required=True)
    ap.add_argument("--bench-dir", type=Path, default=None)
    ap.add_argument("--items-jsonl", type=Path, default=None)
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8811/v1")
    ap.add_argument("--model-id", type=str, default="holo4-27b")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.items_jsonl is not None:
        with args.items_jsonl.open("r", encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
    else:
        assert args.bench_dir is not None
        items = load_pilot_items(args.bench_dir, count=args.count)
    rows = run_openai(items, args.base_url, args.model_id, thinking=args.thinking) if args.backend == "openai" else run_transformers(items, args.model_dir, thinking=args.thinking)
    gsm = [r for r in rows if r["task"] == "gsm8k"]
    mmlu = [r for r in rows if r["task"] == "mmlu_pro"]
    summary = {
        "total": len(rows),
        "gsm8k_correct": sum(r["correct"] for r in gsm),
        "gsm8k_pct": round(100.0 * sum(r["correct"] for r in gsm) / max(1, len(gsm)), 2),
        "mmlu_pro_cs_correct": sum(r["correct"] for r in mmlu),
        "mmlu_pro_cs_pct": round(100.0 * sum(r["correct"] for r in mmlu) / max(1, len(mmlu)), 2),
        "overall_pct": round(100.0 * sum(r["correct"] for r in rows) / max(1, len(rows)), 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "results": rows}, indent=2), encoding="utf-8")
    print("PILOT_DONE", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
