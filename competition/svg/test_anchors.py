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
    renders_back,
)
from rounds import anchor_text
from sample import MODEL, REVISION
from textgen import Chat
from transformers import AutoTokenizer

GUARD_ASKS = [
    "Solve the problem step by step. End with a final line of the form '#### <number>' holding only the numeric answer.",
    "Answer with the letter of the correct option only.",
]
CHAT = Chat([{"role": "user", "content": "Will it rain in Oslo tomorrow?"}], [TOOLS["get_forecast"][0]])
CALL = '<tool_call>\n{"name": "get_forecast", "arguments": {"city": "Oslo", "days_ahead": 1}}\n</tool_call>'


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


@pytest.mark.parametrize("text", ["It looks dry.", CALL, f"Checking both.\n{CALL}\n{CALL}"])
def test_a_row_renders_back_to_the_reply_the_model_wrote(tokenizer, text):
    assert drop_reason(text, "stop") is None
    row = anchor_row(CHAT, text, "tools")
    prompt = tokenizer.apply_chat_template(CHAT.messages, tools=CHAT.tools, add_generation_prompt=True, tokenize=False)
    rendered = tokenizer.apply_chat_template(row["messages"], tools=json.loads(row["tools"]), tokenize=False)
    assert renders_back(rendered, prompt, text, tokenizer.eos_token)
    assert not renders_back(rendered, prompt, text + " ", tokenizer.eos_token)


def test_a_tool_call_survives_decoding_with_special_tokens_skipped(tokenizer):
    ids = tokenizer(CALL, add_special_tokens=False)["input_ids"]
    assert tokenizer.decode(ids, skip_special_tokens=True) == CALL


def test_rows_with_and_without_tools_pass_the_warm_ups_anchor_check(tmp_path):
    plain = Chat([{"role": "user", "content": "Name a prime."}])
    rows = [anchor_row(CHAT, CALL, "tools"), anchor_row(plain, "7", "short")]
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
        ("<tool_call>\n{city: Oslo}\n</tool_call>", "stop", "bad_call"),
        ('<tool_call>\n{"arguments": {}}\n</tool_call>', "stop", "bad_call"),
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
