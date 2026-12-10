"""Gemma 4's tool calls, `<|tool_call>call:name{key:value,...}<tool_call|>`, read back into {name, arguments} dicts.

The chat template writes strings between `<|"|>` markers, keys bare, and numbers, booleans, null, lists and maps as
they are. `as_json_calls` rewrites a reply's calls as `<tool_call>{json}</tool_call>`, the form the guard's scorer reads.
"""

import json
import re

QUOTE = '<|"|>'
CALL = re.compile(r"<\|tool_call>call:([^{]+)(\{.*?\})<tool_call\|>", flags=re.DOTALL)
OPEN = "<|tool_call>"


def _skip(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _expect(text: str, i: int, token: str) -> int:
    i = _skip(text, i)
    if not text.startswith(token, i):
        raise ValueError(f"expected {token!r} at {i}")
    return i + len(token)


def _key(text: str, i: int) -> tuple[str, int]:
    i = _skip(text, i)
    if text.startswith(QUOTE, i):
        return _value(text, i)
    end = text.find(":", i)
    if end < 0 or not text[i:end].strip():
        raise ValueError(f"no key at {i}")
    return text[i:end].strip(), end


def _items(text: str, i: int, close: str, read) -> tuple[list, int]:
    out = []
    i = _skip(text, i)
    if text.startswith(close, i):
        return out, i + 1
    while True:
        item, i = read(text, i)
        out.append(item)
        i = _skip(text, i)
        if text.startswith(close, i):
            return out, i + 1
        i = _expect(text, i, ",")


def _pair(text: str, i: int) -> tuple[tuple, int]:
    key, i = _key(text, i)
    i = _expect(text, i, ":")
    value, i = _value(text, i)
    return (key, value), i


def _value(text: str, i: int):
    i = _skip(text, i)
    if text.startswith(QUOTE, i):
        end = text.find(QUOTE, i + len(QUOTE))
        if end < 0:
            raise ValueError(f"unclosed string at {i}")
        return text[i + len(QUOTE) : end], end + len(QUOTE)
    if text.startswith("{", i):
        pairs, i = _items(text, i + 1, "}", _pair)
        return dict(pairs), i
    if text.startswith("[", i):
        return _items(text, i + 1, "]", _value)
    end = re.match(r"[^,}\]]*", text[i:]).end() + i
    return json.loads(text[i:end].strip()), end  # numbers, true, false, null; anything else raises


def gemma_calls(text: str) -> list[dict] | None:
    """The calls a reply makes: [] for none, None when a call opens and does not parse."""
    if OPEN not in text:
        return []
    found = CALL.findall(text)
    if len(found) != text.count(OPEN):
        return None
    calls = []
    for name, body in found:
        try:
            arguments, end = _value(body, 0)
        except ValueError:
            return None
        if _skip(body, end) != len(body):
            return None
        calls.append({"name": name.strip(), "arguments": arguments})
    return calls


def as_json_calls(text: str) -> str:
    """`text` with Gemma 4's calls as `<tool_call>{json}</tool_call>` blocks; a call that does not parse becomes a
    block no JSON reader accepts, and a reply with no call is returned as is."""
    if OPEN not in text:
        return text
    calls = gemma_calls(text)
    if calls is None:
        return "<tool_call>unparsed Gemma 4 call</tool_call>"
    return "".join(f"<tool_call>{json.dumps(call)}</tool_call>" for call in calls)
