"""Replay sources: GSM8K (MIT) train for training and test for eval; Glaive function-calling v2 (Apache-2.0), split by row.

Writes math_train.jsonl, math_eval.jsonl, tool_train.jsonl, tool_eval.jsonl.
Run from replay/ after downloading the raw files into raw/ (see README)."""
import json
import random
import re

import pandas as pd

N_MATH_TRAIN, N_MATH_EVAL = 320, 200
N_TOOL_TRAIN, N_TOOL_EVAL = 260, 150
NO_CALL_SHARE = 0.25  # share of tool rows where tools are offered but the right move is to answer directly

TURN = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s*(.*?)\s*(?=\n\n\n(?:USER|ASSISTANT|FUNCTION RESPONSE):|\Z)", re.S)
CALL = re.compile(r"<functioncall>\s*(\{.*\})\s*$", re.S)


def gsm8k(split, n, seed):
    df = pd.read_parquet(f"raw/gsm8k_main_{split}.parquet")
    rows = df.sample(n, random_state=seed).to_dict("records")
    return [{"id": f"m{split[:2]}{i}", "question": r["question"], "solution": r["answer"].split("####")[0].strip(),
             "answer": r["answer"].split("####")[-1].strip().replace(",", "")} for i, r in enumerate(rows)]


def tools_of(system):
    """Glaive lists one or more JSON function specs after the preamble; returns them in OpenAI tool shape."""
    text = system.split("Use them if required -", 1)[-1]
    specs, dec, i = [], json.JSONDecoder(), 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            break
        specs.append({"type": "function", "function": obj})
        i = end
    return specs


def parse_call(text):
    m = CALL.search(text.replace("<|endoftext|>", "").strip())
    if not m:
        return None
    raw = m.group(1)
    args = re.search(r"\"arguments\":\s*'(.*)'\s*\}$", raw, re.S)
    name = re.search(r"\"name\":\s*\"([^\"]+)\"", raw)
    if not (args and name):
        return None
    try:
        return {"name": name.group(1), "arguments": json.loads(args.group(1))}
    except json.JSONDecodeError:
        return None


def glaive_row(i, r):
    tools = tools_of(r["system"])
    turns = [(k, v.replace("<|endoftext|>", "").strip()) for k, v in TURN.findall(r["chat"])]
    if not tools or len(turns) < 2 or turns[0][0] != "USER" or turns[1][0] != "ASSISTANT":
        return None
    user, first = turns[0][1], turns[1][1]
    if not first.startswith("<functioncall>"):
        return {"id": f"t{i}", "kind": "no_call", "tools": tools, "user": user, "final": first}
    call = parse_call(first)
    if not call or len(turns) < 4 or turns[2][0] != "FUNCTION RESPONSE" or turns[3][0] != "ASSISTANT" or "<functioncall>" in turns[3][1]:
        return None
    if call["name"] not in {t["function"].get("name") for t in tools}:
        return None
    return {"id": f"t{i}", "kind": "call", "tools": tools, "user": user, "call": call, "result": turns[2][1], "final": turns[3][1]}


def glaive(seed):
    data = json.load(open("raw/glaive.json"))
    rnd = random.Random(seed)
    order = rnd.sample(range(len(data)), 20000)
    rows = [x for x in (glaive_row(i, data[i]) for i in order) if x and len(x["final"]) < 900]
    calls = [r for r in rows if r["kind"] == "call"]
    no_calls = [r for r in rows if r["kind"] == "no_call"]

    def take(n, c, nc):
        k = round(n * NO_CALL_SHARE)
        return c[:n - k] + nc[:k]
    train = take(N_TOOL_TRAIN, calls, no_calls)
    held = take(N_TOOL_EVAL, calls[N_TOOL_TRAIN:], no_calls[N_TOOL_TRAIN:])
    return train, held


def write(name, rows):
    with open(name, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(name, len(rows))


if __name__ == "__main__":
    write("math_train.jsonl", gsm8k("train", N_MATH_TRAIN, 0))
    write("math_eval.jsonl", gsm8k("test", N_MATH_EVAL, 0))
    train, held = glaive(0)
    assert not {r["id"] for r in train} & {r["id"] for r in held}
    write("tool_train.jsonl", train)
    write("tool_eval.jsonl", held)
