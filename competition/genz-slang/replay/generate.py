"""Adds gpt-oss-20b's own reasoning to every training row, keeps only replay rows it gets right, and writes the
SFT and DPO files. Run on a GPU host against a vLLM server; resumable through gen_cache.jsonl.

  python3 generate.py --base-url http://localhost:8000/v1 --model gpt-oss-20b --outdir out [--concurrency 64]"""
import argparse
import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI

from oss import chat, last_number, same_call, same_number

HERE = Path(__file__).resolve().parent


def items():
    """Every row that needs the model's own reasoning: (id, kind, payload)."""
    for r in map(json.loads, open(HERE.parent / "data" / "labeled.jsonl")):
        if not r["fails"]:
            yield {"id": r["id"], "kind": "chat", "user": r["prompt"], "slang": r["slang"], "plain": r["plain"]}
    gold = {r["id"]: r for f in ("math_train.jsonl", "tool_train.jsonl") for r in map(json.loads, open(HERE / f))}
    for f in map(json.loads, open(HERE / "finals.jsonl")):
        if f["fails"]:
            continue
        if f["kind"] == "hard_negative":
            yield {"id": f["id"], "kind": "chat", "user": f["prompt"], "slang": f["slang"], "plain": f["plain"], "failed": f["failed"]}
        elif f["kind"] == "math":
            yield {"id": f["id"], "kind": "math", "user": f["prompt"], "slang": f["slang"], "answer": gold[f["id"]]["answer"]}
        else:
            g = gold[f["id"]]
            yield {"id": f["id"], "kind": g["kind"], "user": g["user"], "slang": f["slang"], "tools": g["tools"],
                   "call": g.get("call"), "result": g.get("result")}


async def run(item, client, model):
    user = [{"role": "user", "content": item["user"]}]
    if item["kind"] in ("chat", "math"):
        reasoning, content, _ = await chat(client, model, user)
        ok = bool(reasoning) and (item["kind"] == "chat" or same_number(last_number(content), item["answer"]))
        return {**item, "ok": ok, "thinking": reasoning, "model_answer": content}
    reasoning, content, calls = await chat(client, model, user, tools=item["tools"])
    if item["kind"] == "no_call":
        return {**item, "ok": bool(reasoning) and not calls, "thinking": reasoning, "model_answer": content}
    if not calls or not same_call(calls[0], item["call"]):
        return {**item, "ok": False, "model_call": calls[:1]}
    call_id = calls[0]["id"] or "call_0"
    call_turn = {"role": "assistant", "content": reasoning, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": calls[0]["name"], "arguments": json.dumps(calls[0]["arguments"])}}]}
    tool_turn = {"role": "tool", "tool_call_id": call_id, "content": item["result"]}
    convo = user + [call_turn, tool_turn]
    # After a tool result gpt-oss often goes straight to its final answer. Take its reasoning when one of a few samples
    # has it; otherwise the row keeps an empty analysis, which is what the model itself writes there.
    for _ in range(3):
        reasoning2, content2, _ = await chat(client, model, convo, tools=item["tools"])
        if reasoning2:
            break
    return {**item, "ok": True, "call_turn": call_turn, "tool_turn": tool_turn, "thinking": reasoning2, "model_answer": content2}


def assemble(rows, outdir):
    sft, dpo = [], []
    for r in rows:
        if not r["ok"]:
            continue
        user = [{"role": "user", "content": r["user"]}]
        final = {"role": "assistant", "thinking": r["thinking"], "content": r["slang"]}
        # JSON strings: Arrow would give every message every key (tool_calls: None), which the harmony template
        # reads as a tool call. Halo's SFT text path parses string columns back into lists.
        turns = user + ([r["call_turn"], r["tool_turn"]] if r["kind"] == "call" else []) + [final]
        sft.append({"messages": json.dumps(turns), "tools": json.dumps(r["tools"]) if r.get("tools") else None})
        if r["kind"] == "chat":
            rejected = r.get("failed") or r["plain"]
            dpo.append({"prompt": user, "chosen": [final], "rejected": [{"role": "assistant", "thinking": r["thinking"], "content": rejected}]})
    outdir.mkdir(parents=True, exist_ok=True)
    for name, data in (("sft.jsonl", sft), ("dpo.jsonl", dpo)):
        with open(outdir / name, "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in data)
    return len(sft), len(dpo)


async def main(a):
    client = AsyncOpenAI(base_url=a.base_url, api_key="none", timeout=600)
    cache = HERE / "gen_cache.jsonl"
    done = {json.loads(l)["id"]: json.loads(l) for l in open(cache)} if cache.exists() else {}
    todo = [i for i in items() if i["id"] not in done]
    if a.limit:  # per kind, so a smoke test touches every path
        todo = [i for k in ("chat", "math", "call", "no_call") for i in [t for t in todo if t["kind"] == k][:a.limit]]
    sem, n, errors = asyncio.Semaphore(a.concurrency), 0, 0
    print(f"cached {len(done)} | to generate {len(todo)}", flush=True)

    async def one(item):
        async with sem:
            try:
                return await run(item, client, a.model)
            except Exception as e:  # noqa: BLE001 - one bad request must not end the run; the row retries next time
                return {**item, "ok": False, "error": repr(e)[:300]}
    with open(cache, "a") as f:
        for fut in asyncio.as_completed([one(i) for i in todo]):
            r = await fut
            if "error" in r:
                errors += 1
                print("error:", r["id"], r["error"], flush=True)
                continue
            f.write(json.dumps(r) + "\n"); f.flush()
            done[r["id"]] = r; n += 1
            if n % 100 == 0:
                print(f"generated {n}/{len(todo)}", flush=True)
    if errors > len(todo) // 10:
        raise SystemExit(f"{errors} of {len(todo)} requests failed; fix the cause before training on what is left")
    rows = list(done.values())
    for kind in ("chat", "math", "call", "no_call"):
        k = [r for r in rows if r["kind"] == kind]
        print(f"{kind}: kept {sum(r['ok'] for r in k)}/{len(k)}")
    print("sft rows %d | dpo rows %d" % assemble(rows, Path(a.outdir)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--limit", type=int, help="smoke test: only this many rows of each kind")
    asyncio.run(main(ap.parse_args()))
