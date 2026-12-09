"""SFT-row tests: the rows carry the eval prompt and a passing gold answer, and keep apart from scored items.

Runs in the Halo image (torch, gcc and binutils).
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from base import EXAMPLE_TRAIN_SEED, extract_assembly, gold_record, prompt_text, worked_example  # noqa: E402
from checker import check, compile_reference  # noqa: E402
from generator import reserved_keys, train_items  # noqa: E402
from sft import hex_immediates, train_rows  # noqa: E402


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


def test_o1_rows_keep_the_prompt_and_answer_with_passing_o1_gold(example):
    o2, o1 = train_rows(0, 14, example), train_rows(0, 14, example, opt="-O1")
    items = train_items(0, 14, reserved_keys() | {example["key"], example["stdin_key"]})
    assert [row["messages"][0] for row in o1] == [row["messages"][0] for row in o2]
    assert any(a["messages"][1] != b["messages"][1] for a, b in zip(o1, o2, strict=True))
    for row, item in zip(o1, items, strict=True):
        answer = extract_assembly(row["messages"][1]["content"])
        assert answer == compile_reference(item, "-O1")[0]
        assert check(item, answer, gold_record(item)["expected"])["passed"], item["id"]


def _text_section(assembly, tmp_path):
    (tmp_path / "a.s").write_text(assembly)
    subprocess.run(["gcc", "-c", "-x", "assembler", "a.s", "-o", "a.o"], cwd=tmp_path, check=True)
    subprocess.run(["objcopy", "-O", "binary", "-j", ".text", "a.o", "a.bin"], cwd=tmp_path, check=True)
    return (tmp_path / "a.bin").read_bytes()


def test_hex_immediates_keep_the_machine_code_and_show_the_c_constants(tmp_path):
    items = [item for item in train_items(0, 60) if item["family"] == "bits"]
    shown = 0
    for item in items:
        gold = compile_reference(item, "-O1")[0]
        written = hex_immediates(gold)
        assert _text_section(written, tmp_path) == _text_section(gold, tmp_path), item["id"]
        assert check(item, written, gold_record(item)["expected"])["passed"], item["id"]
        assert not any(f"${n}" in written for n in range(10, 100)), item["id"]  # no decimal immediate left
        shown += any(f"${c}" in written for c in re.findall(r"0x[0-9a-f]+", item["source"]))
    assert shown  # some C constant now appears verbatim in an answer


def test_hex_bits_rewrites_bits_answers_only(example):
    plain, hexed = train_rows(0, 21, example, opt="-O1"), train_rows(0, 21, example, opt="-O1", hex_bits=True)
    items = train_items(0, 21, reserved_keys() | {example["key"], example["stdin_key"]})
    for item, a, b in zip(items, plain, hexed, strict=True):
        answer = a["messages"][1]["content"]
        assert b["messages"][1]["content"] == (hex_immediates(answer) if item["family"] == "bits" else answer)
    assert any(a != b for a, b in zip(plain, hexed, strict=True))
