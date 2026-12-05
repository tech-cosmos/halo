"""An anchor row renders back to the exact reply the base model wrote, cut and looping replies are dropped, a prompt
sharing a word run with the guard is caught, and no anchor instruction copies the guard's wording."""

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
    reply_message,
)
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
    row = anchor_row(CHAT, reply_message(text))
    prompt = _render(CHAT.messages, CHAT.tools, generation_prompt=True)
    assert _render(row["messages"], CHAT.tools) == prompt + text + "</s>"


def test_a_tool_call_keeps_the_models_own_argument_text():
    message = reply_message('[TOOL_CALLS]get_forecast[ARGS]{"days_ahead":1, "city":"Oslo"}')
    assert message["content"] == ""
    assert message["tool_calls"] == [
        {"type": "function", "function": {"name": "get_forecast", "arguments": '{"days_ahead":1, "city":"Oslo"}'}}
    ]


@pytest.mark.parametrize(
    "text", ["[TOOL_CALLS]get_forecast[ARGS]{city: Oslo}", "[TOOL_CALLS]get_forecast", "[TOOL_CALLS][ARGS]{}"]
)
def test_a_call_that_does_not_parse_gives_no_message(text):
    assert reply_message(text) is None


def test_cut_and_looping_replies_are_dropped():
    assert drop_reason("Fine answer.", "length") == "cut"
    assert drop_reason("Intro. " + "The answer is A, the answer. " * 4, "stop") == "loop"
    assert drop_reason("The answer is A, the answer. " * 3, "stop") is None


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
