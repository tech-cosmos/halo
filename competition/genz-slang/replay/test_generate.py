"""Offline check of generate.py: a fake model, then the SFT/DPO files loaded through `datasets` and rendered by the
harmony template. Usage: python3 test_generate.py <path to gpt-oss-harmony.jinja>"""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

import datasets
import jinja2

import generate

GOLD_CALL = {"name": "get_x", "arguments": {"a": "b"}}
MODEL_CALL = {"id": "call_1", **GOLD_CALL}
TOOLS = [{"type": "function", "function": {"name": "get_x", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}]


async def fake_chat(client, model, messages, tools=None, **_):
    q = messages[0]["content"]
    if messages[-1]["role"] == "tool":
        return "", "It is 3.", []
    if tools:
        return ("Need the tool.", "", [MODEL_CALL]) if "call" in q else ("No tool needed.", "Hi.", [])
    if "wrong" in q:
        return "Think.", "The answer is 7.", []
    return "Think.", "The answer is 150.", []

ITEMS = [
    {"id": "c1", "kind": "chat", "user": "q chat", "slang": "ngl slang", "plain": "plain answer"},
    {"id": "h1", "kind": "chat", "user": "q hard", "slang": "good slang", "plain": "p", "failed": "bad slang"},
    {"id": "m1", "kind": "math", "user": "q math", "slang": "it's 150 fr", "answer": "150"},
    {"id": "m2", "kind": "math", "user": "q math wrong", "slang": "it's 9 fr", "answer": "9"},
    {"id": "t1", "kind": "call", "user": "q call", "slang": "its 3 no cap", "tools": TOOLS, "call": GOLD_CALL, "result": "{\"x\": 3}"},
    {"id": "t2", "kind": "no_call", "user": "q hello", "slang": "yo hi", "tools": TOOLS},
]


def main(template_path):
    generate.chat = fake_chat
    rows = [asyncio.run(generate.run(i, None, "m")) for i in ITEMS]
    assert [r["ok"] for r in rows] == [True, True, True, False, True, True], [r["ok"] for r in rows]
    out = Path(tempfile.mkdtemp())
    assert generate.assemble(rows, out) == (5, 2)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals.update(raise_exception=lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m)), strftime_now=lambda f: "2026-12-13")
    t = env.from_string(open(template_path).read())
    sft = datasets.load_dataset("json", data_files=str(out / "sft.jsonl"), split="train")
    for row in sft:
        msgs, tools = json.loads(row["messages"]), json.loads(row["tools"]) if row["tools"] else None
        text = t.render(messages=msgs, tools=tools, add_generation_prompt=False)
        assert "<|channel|>analysis<|message|>" in text and text.endswith("<|return|>"), text[-300:]
        assert "<|start|>assistant<|channel|>final<|message|>" + msgs[-1]["content"] + "<|return|>" in text
    call_text = t.render(messages=json.loads(sft[3]["messages"]), tools=TOOLS)
    assert "to=functions.get_x<|channel|>commentary json<|message|>{\"a\": \"b\"}<|call|>" in call_text, call_text[-500:]
    dpo = datasets.load_dataset("json", data_files=str(out / "dpo.jsonl"), split="train")
    for row in dpo:
        for side in ("chosen", "rejected"):
            text = t.render(messages=row["prompt"] + row[side], add_generation_prompt=False)
            assert "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>final<|message|>" in text, text[-300:]
    assert dpo[1]["rejected"][0]["content"] == "bad slang"
    print("generate ok: wrong math dropped, tool call verbatim, every SFT/DPO row renders analysis + final through datasets")


if __name__ == "__main__":
    main(sys.argv[1])
