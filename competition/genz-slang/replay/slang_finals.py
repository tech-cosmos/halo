"""Sonnet writes the slang final answers the replay rows train on, from gold answers, and relabels the questions whose
slang failed so their failed drafts become hard negatives. Resumable; writes finals.jsonl.

  python3 slang_finals.py [--threads 12]"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "labeling"))
import pipeline  # noqa: E402

CALC = re.compile(r"<<[^>]*>>")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def jobs():
    for r in map(json.loads, open(HERE / "math_train.jsonl")):
        yield {"id": r["id"], "kind": "math", "prompt": r["question"],
               "plain": CALC.sub("", r["solution"]) + f"\nFinal answer: {r['answer']}", "must": [r["answer"]]}
    for r in map(json.loads, open(HERE / "tool_train.jsonl")):
        yield {"id": r["id"], "kind": r["kind"], "prompt": r["user"], "plain": r["final"],
               "must": sorted(set(NUMBER.findall(r["final"])))}
    for r in map(json.loads, open(HERE.parent / "data" / "labeled.jsonl")):
        if r["fails"] and r["slang"] and r["plain"] and "hit your" not in r["slang"]:
            yield {"id": r["id"] + "-hn", "kind": "hard_negative", "prompt": r["prompt"], "plain": r["plain"], "must": [],
                   "failed": r["slang"], "failed_why": r["fails"]}


def missing(job, text):
    t = (text or "").replace(",", "")
    return [m for m in job["must"] if not re.search(r"(?<![\d.])" + re.escape(m) + r"(?![\d])", t)]


def write_final(job):
    for attempt in range(2):
        out = pipeline.label({"id": job["id"] + ("" if attempt == 0 else f"-r{attempt}"), "prompt": job["prompt"], "plain": job["plain"]})
        lost = missing(job, out["slang"])
        fails = out["fails"] + ([f"missing exact values: {lost}"] if lost else [])
        if not fails:
            break
    return {**job, "slang": out["slang"], "fails": fails}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    out = HERE / "finals.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [j for j in jobs() if j["id"] not in done]
    print(f"to write {len(todo)}", flush=True)
    with open(out, "a") as f, ThreadPoolExecutor(a.threads) as ex:
        for n, r in enumerate(ex.map(write_final, todo), 1):
            if r["slang"] and "hit your" in r["slang"]:
                raise SystemExit("claude -p hit the usage limit; rerun after it resets")
            f.write(json.dumps(r) + "\n"); f.flush()
            if n % 50 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    rows = [json.loads(l) for l in open(out)]
    print({k: f"{sum(not r['fails'] for r in rows if r['kind'] == k)}/{sum(r['kind'] == k for r in rows)}" for k in ("math", "call", "no_call", "hard_negative")})
