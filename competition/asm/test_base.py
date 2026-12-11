"""Base-scoring tests: answer extraction, the summary's arithmetic, and gold and wrong answers through the checker.

Runs in the Halo image (torch, gcc and binutils).
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import checker  # noqa: E402
from base import (  # noqa: E402
    extract_assembly,
    gold_record,
    paired,
    pass_at_k,
    prompt_text,
    saved_completions,
    score_row,
    summarize,
    worked_example,
    worked_examples,
)
from generator import FAMILIES, HELD_OUT_FAMILIES, eval_set, reserved_keys  # noqa: E402
from textgen import Completion  # noqa: E402


@pytest.mark.parametrize(
    ("text", "block"),
    [
        ("Here:\n```asm\nret\n```\nand ```c\nx\n```", "ret\n"),
        ("```\n\tret\n```", "\tret\n"),
        ("```x86asm\nmovl $1, %eax\nret\n```", "movl $1, %eax\nret\n"),
        ("no fence at all", None),
        ("```asm\nret\n", None),
    ],
)
def test_extract_assembly_takes_the_first_closed_block(text, block):
    assert extract_assembly(text) == block


def _row(family, held_out, passed, stage, instructions=None, o0=40, o2=10, finish="stop", tokens=100):
    return {
        "family": family, "held_out": held_out, "passed": passed, "stage": stage, "instructions": instructions,
        "gcc_o0": o0, "gcc_o2": o2, "finish": finish, "tokens": tokens,
    }  # fmt: skip


def test_summary_counts_pass_per_group_and_sizes_of_passing_answers_only():
    rows = [
        _row("arith", False, True, "ok", instructions=20),
        _row("arith", False, False, "assemble"),
        _row("loop", False, True, "ok", instructions=30, o2=10),
        _row("string", True, False, "format", finish="length", tokens=1024),
        _row("string", True, False, "compare", instructions=5),
    ]
    summary = summarize(rows)
    assert summary["pass"]["all"] == 0.4
    assert summary["pass"]["seen"] == round(2 / 3, 3)
    assert summary["pass"]["held"] == 0.0
    assert summary["pass"]["arith"] == 0.5
    assert summary["pass"]["struct"] is None
    assert summary["assemble_error_rate"] == 0.2
    assert summary["no_block_rate"] == 0.2
    assert summary["length_cut_rate"] == 0.2
    assert summary["passing_size_vs_o2"] == 2.5
    assert summary["passing_size_vs_o0"] == 0.625


@pytest.fixture(scope="module")
def items_and_golds():
    items = eval_set(3, 1, "dev")
    return items, [gold_record(item) for item in items]


def test_gcc_gold_passes_for_every_family(items_and_golds):
    items, golds = items_and_golds
    assert [item["family"] for item in items] == list(FAMILIES)
    for gold in golds:
        assert gold["o2"] > 0
        assert gold["o0"] > 0


def test_score_row_passes_gold_and_fails_another_items_gold(items_and_golds):
    items, golds = items_and_golds
    own = score_row(items[0], Completion(f"```asm\n{golds[0]['gold']}```", "stop", 50), golds[0])
    assert own["passed"]
    assert own["instructions"] == golds[0]["o2"]
    other = score_row(items[0], Completion(f"```asm\n{golds[1]['gold']}```", "stop", 50), golds[0])
    assert not other["passed"]
    assert other["stage"] in {"compare", "run", "abi"}
    unfenced = score_row(items[0], Completion(golds[0]["gold"], "stop", 50), golds[0])
    assert (unfenced["passed"], unfenced["stage"]) == (False, "format")


def test_worked_example_is_a_seen_train_item_kept_apart_from_dev_and_final_sets(items_and_golds):
    example = worked_example()
    assert example["split"] == "train"
    assert example["family"] not in HELD_OUT_FAMILIES
    assert reserved_keys().isdisjoint((example["key"], example["stdin_key"]))
    assert score_row(example, Completion(f"```asm\n{example['gold']}```", "stop", 50), gold_record(example))["passed"]
    items, _ = items_and_golds
    text = prompt_text(items[0], example)
    assert text.endswith(items[0]["prompt"])
    assert text.count(example["source"]) == 1
    assert example["gold"] in text


def test_one_shot_prompt_is_the_eval_setting_text_and_more_shots_add_distinct_seen_families(items_and_golds):
    items, _ = items_and_golds
    one = worked_example()
    assert prompt_text(items[0], one) == (
        f"Example of a C function and a correct answer:\n\n```c\n{one['source']}```\n\n"
        f"```asm\n{one['gold']}```\n\n{items[0]['prompt']}"
    )
    three = worked_examples(3)
    assert three[0] == one
    assert len({e["family"] for e in three}) == 3
    assert not {e["family"] for e in three} & set(HELD_OUT_FAMILIES)
    assert reserved_keys().isdisjoint(k for e in three for k in (e["key"], e["stdin_key"]))
    text = prompt_text(items[0], *three)
    assert text.startswith("Examples of C functions and correct answers:")
    assert all(text.count(e["source"]) == 1 and e["gold"] in text for e in three)
    assert text.endswith(items[0]["prompt"])
    with pytest.raises(ValueError, match="shots must be"):
        worked_examples(len(FAMILIES))


def test_paired_change_counts_each_item_once_and_refuses_other_items():
    before = [{"id": i, "held_out": i >= 6, "passed": False} for i in range(10)]
    after = [{**row, "passed": row["id"] in {0, 1, 2, 6}} for row in reversed(before)]
    change = paired(before, after)
    assert (change["all"]["n"], change["all"]["mean"]) == (10, 0.4)
    assert (change["seen"]["mean"], change["held"]["mean"]) == (0.5, 0.25)
    assert 0 < change["seen"]["lo"] <= 0.5 <= change["seen"]["hi"] <= 1
    with pytest.raises(ValueError, match="different items"):
        paired(before, after[1:])


def test_paired_and_summary_split_held_and_trained_templates_and_skip_empty_groups():
    row = {"family": "map", "held_out": False, "passed": False}
    before = [{**row, "id": i, "held_template": i < 4} for i in range(10)]
    after = [{**row, "passed": row["id"] in {0, 5, 6, 7}} for row in before]
    change = paired(before, after)
    assert (change["held_template"]["n"], change["held_template"]["mean"]) == (4, 0.25)
    assert (change["trained_template"]["n"], change["trained_template"]["mean"]) == (6, 0.5)
    assert "held" not in change
    sizes = {"stage": "ok", "finish": "stop", "tokens": 1, "instructions": 1, "gcc_o0": 2, "gcc_o2": 1}
    rows = [{**row, **sizes} for row in after]
    assert (summarize(rows)["pass"]["held_template"], summarize(rows)["pass"]["trained_template"]) == (0.25, 0.5)
    plain = [{key: value for key, value in row.items() if key != "held_template"} for row in rows]
    assert "held_template" not in summarize(plain)["pass"] and "held_template" not in paired(plain, plain)


def test_pass_at_k_counts_an_item_once_if_any_sample_passes_and_refuses_uneven_k():
    rows = [
        {**_row("arith", False, passed, "ok", instructions=20), "id": item, "sample": n}
        for item, outcomes in (("a", (False, True, False)), ("b", (False, False, False)))
        for n, passed in enumerate(outcomes)
    ] + [
        {**_row("string", True, passed, "ok", instructions=20), "id": "c", "sample": n}
        for n, passed in enumerate((True, True, False))
    ]
    best = pass_at_k(rows)
    assert (best["all"], best["seen"], best["held"]) == (round(2 / 3, 3), 0.5, 1.0)
    assert (best["arith"], best["string"], best["loop"]) == (0.5, 1.0, None)
    assert summarize(rows)["pass"]["all"] == round(3 / 9, 3)
    with pytest.raises(ValueError, match="same k"):
        pass_at_k(rows[1:])


def test_rescore_reads_saved_answers_in_item_order_and_refuses_another_set(tmp_path):
    items = eval_set(3, 1, "dev")
    rows = [
        {"id": item["id"], "text": f"answer {item['id']}", "finish": "stop", "tokens": i}
        for i, item in enumerate(items)
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    assert saved_completions(items, path) == [Completion(row["text"], "stop", row["tokens"]) for row in rows]
    with pytest.raises(ValueError, match="other items"):
        saved_completions(items[1:], path)


def test_unsafe_no_sandbox_scores_as_the_sandbox_does_and_is_never_implied(items_and_golds, monkeypatch):
    items, golds = items_and_golds
    answer = Completion(f"```asm\n{golds[0]['gold']}```", "stop", 50)
    isolated = score_row(items[0], answer, golds[0])
    example = worked_example()
    monkeypatch.setattr(checker, "has_bubblewrap", lambda: False)
    with pytest.raises(RuntimeError, match="bubblewrap cannot isolate"):
        gold_record(items[0])
    with pytest.raises(RuntimeError, match="bubblewrap cannot isolate"):
        score_row(items[0], answer, golds[0])
    assert gold_record(items[0], isolate=False) == golds[0]
    assert score_row(items[0], answer, golds[0], isolate=False) == isolated
    assert worked_example(isolate=False) == example
