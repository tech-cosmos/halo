"""An anchor row renders back to the exact reply the base model wrote, cut and looping replies are dropped, a prompt
sharing a word run with the guard is caught, and no anchor instruction copies the guard's wording."""

import json
import random

import pytest
from anchors import (
    CONSTRAINTS,
    LETTER_ASKS,
    MATH_ASKS,
    TOOLS,
    GuardOverlap,
    _ngrams,
    _tool_chats,
    anchor_row,
    drop_reason,
)
from rounds import anchor_text
from sample import CHAT_TEMPLATE
from textgen import Chat
from transformers.utils.chat_template_utils import _compile_jinja_template

GUARD_ASKS = [
    "Solve the problem step by step. End with a final line of the form '#### <number>' holding only the numeric answer.",
    "Answer with the letter of the correct option only.",
]
CHAT = Chat([{"role": "user", "content": "Will it rain in Oslo tomorrow?"}], [TOOLS["get_forecast"][0]])


def _render(messages, tools, generation_prompt=False):
    template = _compile_jinja_template(CHAT_TEMPLATE.read_text())
    return template.render(
        messages=messages, tools=tools, bos_token="<s>", eos_token="</s>", add_generation_prompt=generation_prompt
    )


@pytest.mark.parametrize(
    "text",
    [
        "It looks dry.",
        '[TOOL_CALLS]get_forecast[ARGS]{"city": "Oslo", "days_ahead": 1}',
        'Checking both.[TOOL_CALLS]get_forecast[ARGS]{"city":"Oslo","days_ahead":1}[TOOL_CALLS]get_forecast[ARGS]{}',
    ],
)
def test_a_row_renders_back_to_the_reply_the_model_wrote(text):
    assert drop_reason(text, "stop") is None
    row = anchor_row(CHAT, text, "tools")
    prompt = _render(CHAT.messages, CHAT.tools, generation_prompt=True)
    assert _render(row["messages"], json.loads(row["tools"])) == prompt + text + "</s>"


def test_rows_with_and_without_tools_pass_the_warm_ups_anchor_check(tmp_path):
    plain = Chat([{"role": "user", "content": "Name a prime."}])
    rows = [anchor_row(CHAT, "[TOOL_CALLS]get_forecast[ARGS]{}", "tools"), anchor_row(plain, "7", "short")]
    assert rows[1]["tools"] == "[]"
    path = tmp_path / "anchors.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert anchor_text(path) == path.read_text()


@pytest.mark.parametrize(
    ("text", "finish", "reason"),
    [
        ("Fine answer.", "length", "cut"),
        (" \n", "stop", "empty"),
        ("Intro. " + "The answer is A, the answer. " * 4, "stop", "loop"),
        ("[TOOL_CALLS]get_forecast[ARGS]{city: Oslo}", "stop", "bad_call"),
        ("[TOOL_CALLS]get_forecast", "stop", "bad_call"),
        ("The answer is A, the answer. " * 3, "stop", None),
    ],
)
def test_cut_empty_looping_and_broken_call_replies_are_dropped(text, finish, reason):
    assert drop_reason(text, finish) == reason


def test_a_prompt_holding_a_guard_sentence_overlaps_and_a_fresh_one_does_not():
    guard = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May."
    overlap = GuardOverlap([guard])
    assert overlap.overlaps(Chat([{"role": "user", "content": f"Please solve: {guard.lower()}"}]))
    assert not overlap.overlaps(Chat([{"role": "user", "content": "Natalia sold clips to 48 friends in April."}]))


def test_tool_prompts_are_seeded_and_offer_only_library_tools():
    first, again = _tool_chats(200, random.Random(1)), _tool_chats(200, random.Random(1))
    assert first == again
    assert first != _tool_chats(200, random.Random(2))
    library = [spec for spec, _ in TOOLS.values()]
    assert all(chat.tools and all(tool in library for tool in chat.tools) for chat in first)


@pytest.mark.parametrize("ask", [*LETTER_ASKS, *MATH_ASKS, *CONSTRAINTS])
def test_no_anchor_instruction_copies_the_guards_wording(ask):
    for guard in GUARD_ASKS:
        assert _ngrams(ask, 5).isdisjoint(_ngrams(guard, 5))
