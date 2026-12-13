"""Capability and style check for one served model: GSM8K accuracy, tool-call accuracy, and how often holdout replies
pass the slang code checks. Run it for the base model and for the tuned one, against a vLLM server.

  python3 eval.py --base-url http://localhost:8000/v1 --model NAME --out eval_NAME.json"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from openai import AsyncOpenAI

from oss import SEED, TEMPERATURE, TOP_P, chat, last_number, same_call, same_number

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "labeling"))
from pipeline import code_check  # noqa: E402


async def score(item, client, model):
    if item["task"] == "math":
        reasoning, content, _ = await chat(client, model, [{"role": "user", "content": item["question"]}])
        return {**item, "reply": content, "reasoning_words": len(reasoning.split()), "ok": same_number(last_number(content), item["answer"])}
    if item["task"] == "tool":
        _, content, calls = await chat(client, model, [{"role": "user", "content": item["user"]}], tools=item["tools"])
        ok = (not calls) if item["kind"] == "no_call" else bool(calls) and same_call(calls[0], item["call"])
        return {"id": item["id"], "task": "tool", "kind": item["kind"], "calls": calls, "reply": content, "ok": ok}
    reasoning, content, _ = await chat(client, model, [{"role": "user", "content": item["prompt"]}])
    return {**item, "reply": content, "reasoning_words": len(reasoning.split()), "fails": code_check(content), "ok": not code_check(content)}


async def main(a):
    client = AsyncOpenAI(base_url=a.base_url, api_key="none", timeout=600)
    items = [{**r, "task": "math"} for r in map(json.loads, open(HERE / a.math_file))]
    items += [{**r, "task": "tool"} for r in map(json.loads, open(HERE / "tool_eval.jsonl"))] if a.tools else []
    items += [{**r, "task": "slang"} for r in map(json.loads, open(HERE / a.slang_file))]
    items = [x for t in ("math", "tool", "slang") for x in [i for i in items if i["task"] == t][:a.limit or None]]
    sem = asyncio.Semaphore(a.concurrency)

    async def one(i):
        async with sem:
            return await score(i, client, a.model)
    rows = await asyncio.gather(*(one(i) for i in items))
    def rate(pick):
        sel = [r["ok"] for r in rows if pick(r)]
        return round(sum(sel) / len(sel), 3) if sel else None
    summary = {t: rate(lambda r, t=t: r["task"] == t) for t in ("math", "tool", "slang")}
    summary["tool_call_rows"] = rate(lambda r: r.get("kind") == "call")
    summary["tool_no_call_rows"] = rate(lambda r: r.get("kind") == "no_call")
    summary["n"] = {t: sum(r["task"] == t for r in rows) for t in ("math", "tool", "slang")}
    Path(a.out).write_text(json.dumps({"model": a.model, "temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED,
                                     "summary": summary, "rows": rows}, indent=1))
    print(a.model, summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--limit", type=int, help="smoke test: only this many rows")
    ap.add_argument("--math-file", default="math_eval.jsonl", help="relative to replay/")
    ap.add_argument("--slang-file", default="../data/holdout_questions.jsonl", help="relative to replay/")
    ap.add_argument("--no-tools", dest="tools", action="store_false")
    asyncio.run(main(ap.parse_args()))
