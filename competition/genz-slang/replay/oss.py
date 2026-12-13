"""One chat call to gpt-oss on a vLLM server (Halo's vllm image, reasoning and gpt_oss_text tool parsers on)."""
import asyncio
import json
import os
import re

from openai import AsyncOpenAI

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# Halo's harmony-off server decodes the analysis channel with its specials skipped, so the channel name and the next
# header's role come through as words: "analysis<reasoning>assistant".
CHANNEL_RESIDUE = re.compile(r"^analysis|assistant$")


TEMPERATURE = 1.0
TOP_P = float(os.environ.get("OSS_TOP_P", "1.0"))  # eval sampling knob; generation keeps 1.0
SEED = int(os.environ["OSS_SEED"]) if os.environ.get("OSS_SEED") else None  # per-request sampling seed for repeat evals


def clean_reasoning(text):
    return CHANNEL_RESIDUE.sub("", (text or "").strip()).strip()


async def chat(client: AsyncOpenAI, model, messages, tools=None, max_tokens=4096, attempts=3):
    """Returns (reasoning, content, tool_calls) where tool_calls is a list of {id, name, arguments(dict)}."""
    for i in range(attempts):
        try:
            r = await client.chat.completions.create(model=model, messages=messages, tools=tools or None,
                                                     max_tokens=max_tokens, temperature=TEMPERATURE, top_p=TOP_P, seed=SEED)
            break
        except Exception:  # noqa: BLE001 - transient server errors; the last one propagates
            if i == attempts - 1:
                raise
            await asyncio.sleep(2 ** i)
    m = r.choices[0].message
    reasoning = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or (m.model_extra or {}).get("reasoning") or ""
    calls = []
    for c in m.tool_calls or []:
        try:
            args = json.loads(c.function.arguments or "{}")
        except json.JSONDecodeError:
            args = None
        calls.append({"id": c.id, "name": c.function.name, "arguments": args})
    return clean_reasoning(reasoning), (m.content or "").strip(), calls


def last_number(text):
    found = NUMBER.findall(text or "")
    return found[-1].replace(",", "").rstrip(".") if found else None


def same_number(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def same_call(call, gold):
    return call["name"] == gold["name"] and call["arguments"] == gold["arguments"]
