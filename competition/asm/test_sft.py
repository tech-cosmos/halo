"""SFT-row tests: the rows carry the eval prompt and a passing gold answer, and keep apart from scored items.

Runs in the Halo image (torch, gcc and binutils).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from base import EXAMPLE_TRAIN_SEED, extract_assembly, gold_record, prompt_text, worked_example  # noqa: E402
from checker import check  # noqa: E402
from generator import reserved_keys, train_items  # noqa: E402
from sft import train_rows  # noqa: E402


@pytest.fixture(scope="module")
def example():
    return worked_example()


def test_rows_are_the_eval_prompt_answered_by_passing_gold(example):
    rows = train_rows(0, 14, example)
    items = train_items(0, 14, reserved_keys() | {example["key"], example["stdin_key"]})
    for row, item in zip(rows, items, strict=True):
        user, assistant = row["messages"]
        assert (user["role"], assistant["role"]) == ("user", "assistant")
        assert user["content"] == prompt_text(item, example)
        assert check(item, extract_assembly(assistant["content"]), gold_record(item)["expected"])["passed"], item["id"]


def test_the_worked_examples_seed_is_refused(example):
    with pytest.raises(ValueError, match="worked example"):
        train_rows(EXAMPLE_TRAIN_SEED, 1, example)
