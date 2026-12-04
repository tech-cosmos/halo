"""The general-capability regression set: four areas from public, ungated datasets, each scored by a program.

math = GSM8K test, knowledge = MMLU test, instructions = IFEval (the subset ifeval_rules checks),
tools = BFCL v3 simple, multiple and irrelevance (one call or none, AST-matched). Every source is pinned to a
Hub revision and the items are drawn with a fixed seed, so the set is the same on every run and machine.
"""

import json
import random
import re
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from ifeval_rules import CHECKS, follows_all
from textgen import Chat

SET_SEED = 20261203
SOURCES = {
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
}
# Items per area, and the token budget each area's answers get. A paired 95% interval is about
# +-1.96 * sqrt(flipped share / n) wide: n near 400 keeps it inside +-0.03 when a tenth of the items flip.
AREA_SIZES = {"math": 300, "knowledge": 400, "instructions": 446, "tools": 300}
MAX_NEW_TOKENS = {"math": 1024, "knowledge": 128, "instructions": 1280, "tools": 384}
BFCL_PARTS = {"simple": 120, "multiple": 120, "irrelevance": 60}
MISTRAL_CALL = "[TOOL_CALLS]"


@dataclass(frozen=True)
class Item:
    area: str
    item_id: str
    chat: Chat
    gold: Any


def _fetch(repo: str, filename: str) -> str:
    return hf_hub_download(repo, filename, repo_type="dataset", revision=SOURCES[repo])


def _draw(rows: list, count: int, salt: str) -> list:
    """A seeded shuffle's first `count` rows, so a larger count keeps every item a smaller one drew."""
    order = list(rows)
    random.Random(f"{SET_SEED}:{salt}").shuffle(order)
    return order[:count]


def _user(text: str, tools: list[dict] | None = None) -> Chat:
    return Chat([{"role": "user", "content": text}], tools)


def _math_items() -> list[Item]:
    rows = pq.read_table(_fetch("openai/gsm8k", "main/test-00000-of-00001.parquet")).to_pylist()
    indexed = list(enumerate(rows))
    prompt = (
        "{q}\n\nSolve the problem step by step. End with a final line of the form '#### <number>' holding only "
        "the numeric answer."
    )
    return [
        Item("math", f"gsm8k/{i}", _user(prompt.format(q=row["question"])), _number(row["answer"].split("####")[-1]))
        for i, row in _draw(indexed, AREA_SIZES["math"], "math")
    ]


def _knowledge_items() -> list[Item]:
    rows = pq.read_table(_fetch("cais/mmlu", "all/test-00000-of-00001.parquet")).to_pylist()
    items = []
    for i, row in _draw(list(enumerate(rows)), AREA_SIZES["knowledge"], "knowledge"):
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
        text = f"{row['question']}\n\n{options}\n\nAnswer with the letter of the correct option only."
        items.append(Item("knowledge", f"mmlu/{row['subject']}/{i}", _user(text), "ABCD"[row["answer"]]))
    return items


def _instruction_items() -> list[Item]:
    with open(_fetch("google/IFEval", "ifeval_input_data.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    checkable = [row for row in rows if all(iid in CHECKS for iid in row["instruction_id_list"])]
    return [
        Item("instructions", f"ifeval/{row['key']}", _user(row["prompt"]), (row["instruction_id_list"], row["kwargs"]))
        for row in _draw(checkable, AREA_SIZES["instructions"], "instructions")
    ]


def _openai_schema(node: Any) -> Any:
    """BFCL writes parameter types in Python words (dict, float, tuple); a chat template expects JSON Schema."""
    if isinstance(node, dict):
        renamed = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
        # A parameter may itself be named "type": only a string under "type" is a type word.
        return {
            k: renamed.get(v, v) if k == "type" and isinstance(v, str) else _openai_schema(v) for k, v in node.items()
        }
    if isinstance(node, list):
        return [_openai_schema(v) for v in node]
    return node


def _tool_items() -> list[Item]:
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    items = []
    for part, count in BFCL_PARTS.items():
        with open(_fetch(repo, f"BFCL_v3_{part}.json")) as f:
            questions = [json.loads(line) for line in f]
        answers = {}
        if part != "irrelevance":
            with open(_fetch(repo, f"possible_answer/BFCL_v3_{part}.json")) as f:
                answers = {row["id"]: row["ground_truth"] for row in map(json.loads, f)}
        for row in _draw(questions, count, f"tools/{part}"):
            tools = [{"type": "function", "function": _openai_schema(fn)} for fn in row["function"]]
            chat = Chat(row["question"][0], tools)
            items.append(Item("tools", f"bfcl/{row['id']}", chat, answers.get(row["id"], [])))
    return items


def build_items(areas: list[str], limit: int | None = None) -> list[Item]:
    """The fixed regression set for the named areas; `limit` keeps the first items of each area (smoke runs)."""
    builders = {
        "math": _math_items,
        "knowledge": _knowledge_items,
        "instructions": _instruction_items,
        "tools": _tool_items,
    }
    items = []
    for area in areas:
        built = sorted(builders[area](), key=lambda item: item.item_id)
        items.extend(built[:limit] if limit else built)
    return items


def _number(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _score_math(text: str, gold: float) -> float:
    marked = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    numbers = marked or re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not numbers:
        return 0.0
    answer = _number(numbers[-1])
    return float(answer is not None and abs(answer - gold) < 1e-6)


def _score_knowledge(text: str, gold: str) -> float:
    stripped = text.strip()
    first = re.match(r"^[*(]*([ABCD])\b", stripped)
    stated = re.search(r"answer(?: is)?:?\s*[*(]*([ABCD])\b", stripped, flags=re.IGNORECASE)
    letter = (first or stated).group(1) if (first or stated) else None
    return float(letter == gold)


def _mistral_tool_calls(text: str) -> list[dict] | None:
    """Mistral's `[TOOL_CALLS]name[ARGS]{json}` calls, one marker per call; None when one does not parse."""
    calls = []
    for chunk in text.split(MISTRAL_CALL)[1:]:
        name, marker, arguments = chunk.partition("[ARGS]")
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return None
        if not marker or not name.strip() or not isinstance(parsed, dict):
            return None
        calls.append({"name": name.strip(), "arguments": parsed})
    return calls


def _tool_calls(text: str) -> list[dict] | None:
    """The calls a reply makes, as {name, arguments} dicts: [] for none, None for a call that does not parse.

    Reads Qwen's `<tool_call>` JSON and Mistral's markers; the latter are special tokens, so the reply must be decoded
    with them kept.
    """
    if MISTRAL_CALL in text:
        return _mistral_tool_calls(text)
    blobs = re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL)
    if not blobs and text.strip().startswith(("{", "[")):
        blobs = [text]
    calls = []
    for blob in blobs:
        try:
            parsed = json.loads(blob.strip())
        except ValueError:
            return None
        for call in parsed if isinstance(parsed, list) else [parsed]:
            if not isinstance(call, dict) or "name" not in call:
                return None
            arguments = call.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    return None
            calls.append({"name": call["name"], "arguments": arguments})
    return calls


def _standard(text: str) -> str:
    """BFCL's string normalization: case, spaces and light punctuation do not count."""
    return re.sub(r"[ ,./\-_*^]", "", text).lower().replace("'", '"')


def _value_matches(value: Any, accepted: Any) -> bool:
    if isinstance(accepted, bool) or isinstance(value, bool):
        return isinstance(value, bool) and isinstance(accepted, bool) and value == accepted
    if isinstance(accepted, int | float):
        return isinstance(value, int | float) and float(value) == float(accepted)
    if isinstance(accepted, str):
        return isinstance(value, str) and _standard(value) == _standard(accepted)
    if isinstance(accepted, list):
        return (
            isinstance(value, list)
            and len(value) == len(accepted)
            and all(_value_matches(v, a) for v, a in zip(value, accepted, strict=True))
        )
    if isinstance(accepted, dict):
        return isinstance(value, dict) and _arguments_match(value, accepted)
    return value == accepted


def _arguments_match(arguments: dict, accepted: dict[str, list]) -> bool:
    """Each accepted entry lists the values that pass; "" in the list marks the parameter optional."""
    if any(name not in accepted for name in arguments):
        return False
    for name, options in accepted.items():
        if name not in arguments:
            if "" not in options:
                return False
        elif not any(_value_matches(arguments[name], option) for option in options if option != ""):
            return False
    return True


def _score_tools(text: str, gold: list[dict]) -> float:
    calls = _tool_calls(text)
    if calls is None:
        return 0.0
    if not gold:
        return float(not calls)
    if len(calls) != 1:
        return 0.0
    ((name, accepted),) = gold[0].items()
    return float(calls[0]["name"] == name and _arguments_match(calls[0]["arguments"], accepted))


def score(item: Item, text: str, finished: bool = True) -> float:
    """1.0 when the reply is right for the item, else 0.0.

    A reply cut at the token cap (`finished` False) scores 0: runaway output must not pass as a declined tool call
    or a followed instruction.
    """
    if not finished:
        return 0.0
    if item.area == "math":
        return _score_math(text, item.gold)
    if item.area == "knowledge":
        return _score_knowledge(text, item.gold)
    if item.area == "instructions":
        return float(follows_all(text, *item.gold))
    return _score_tools(text, item.gold)
