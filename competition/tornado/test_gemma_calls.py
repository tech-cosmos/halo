"""CPU tests of reading Gemma 4's tool calls back, on calls the Gemma 4 chat template renders (no model)."""

import json
from pathlib import Path

import pytest
from gemma_calls import as_json_calls, gemma_calls
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
ARGUMENTS = {
    "city": "San Francisco, CA",
    "days": 3,
    "ratio": -0.25,
    "metric": True,
    "note": None,
    "tags": ["a b", "c:d", 7],
    "window": {"start": "2026-12-10", "hours": [1, 2]},
}


def _rendered_call(name: str, arguments: dict) -> str:
    """The text the template writes for one assistant call, cut from `<|tool_call>` to `<tool_call|>`."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.globals["raise_exception"] = lambda message: pytest.fail(message)
    call = {"type": "function", "function": {"name": name, "arguments": arguments}}
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [call]}]
    text = env.from_string(TEMPLATE.read_text()).render(messages=messages, bos_token="<bos>")
    start, end = text.index("<|tool_call>"), text.index("<tool_call|>") + len("<tool_call|>")
    return text[start:end]


def test_template_call_reads_back():
    rendered = _rendered_call("get_weather", ARGUMENTS)
    assert '<|"|>San Francisco, CA<|"|>' in rendered  # the template's string markers, not JSON quotes
    assert gemma_calls(rendered + "<|tool_response>") == [{"name": "get_weather", "arguments": ARGUMENTS}]


def test_json_rewrite_holds_every_call_in_order():
    first, second = _rendered_call("f", {"x": 1}), _rendered_call("g", {"y": "two"})
    blocks = as_json_calls(f"thinking aloud {first}{second}").split("</tool_call>")[:-1]
    assert [json.loads(b.removeprefix("<tool_call>")) for b in blocks] == [
        {"name": "f", "arguments": {"x": 1}},
        {"name": "g", "arguments": {"y": "two"}},
    ]


def test_reply_without_call_is_untouched():
    assert gemma_calls("No tool fits this request.") == []
    assert as_json_calls("No tool fits this request.") == "No tool fits this request."


@pytest.mark.parametrize(
    "broken",
    [
        '<|tool_call>call:f{x:<|"|>open}<tool_call|>',  # unclosed string
        "<|tool_call>call:f{x:bare words}<tool_call|>",  # a string without markers
        "<|tool_call>call:f{x:1",  # cut before the close
        "<|tool_call>call:f{x:1,}<tool_call|>",  # dangling comma
    ],
)
def test_broken_call_reads_as_unparsed(broken):
    assert gemma_calls(broken) is None
    with pytest.raises(ValueError):
        json.loads(as_json_calls(broken).removeprefix("<tool_call>").removesuffix("</tool_call>"))
