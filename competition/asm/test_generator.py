"""Generator tests: seeded items, the held-out split, and the C reference agreeing with its Python model.

The compile test needs a C compiler: `CC` (default gcc) builds each reference with its harness under UBSan, so a
case that overflows a signed type, or a Python model that disagrees with C, fails it.
"""

import os
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from generator import (  # noqa: E402
    DEV_SETS,
    FAMILIES,
    FINAL_SETS,
    FIRST_POST_HOC_SET,
    HELD_OUT_FAMILIES,
    HOLDOUT_FAMILIES,
    INSTRUCTIONS,
    SEEN_FAMILIES,
    TESTS_PER_ITEM,
    build_item,
    eval_set,
    family_set,
    is_held_template,
    item_key,
    reserved_keys,
    template_holdout_set,
    template_key,
    train_items,
)

CC = shlex.split(os.environ.get("CC", "gcc"))
ITEMS_PER_FAMILY = int(os.environ.get("ASM_TEST_ITEMS", "12"))


def test_items_are_seeded():
    assert build_item("eval", 7) == build_item("eval", 7)
    assert build_item("eval", 7)["reference"] != build_item("eval", 8)["reference"]
    assert build_item("train", 7)["reference"] != build_item("eval", 7)["reference"]


def test_train_never_draws_a_held_out_family():
    assert {item["family"] for item in train_items(0, 70)} == set(SEEN_FAMILIES)
    for family in HELD_OUT_FAMILIES:
        with pytest.raises(ValueError, match="held out"):
            build_item("train", 0, family)


def test_eval_set_covers_every_family_and_sets_differ():
    items = eval_set(3, 2)
    assert [item["family"] for item in items[: len(FAMILIES)]] == list(FAMILIES)
    assert {item["id"] for item in items}.isdisjoint(item["id"] for item in eval_set(4, 2))
    assert sum(item["held_out"] for item in items) == 2 * len(HELD_OUT_FAMILIES)


@pytest.mark.parametrize("key", ["key", "stdin_key"])
def test_train_items_skip_excluded_keys(key):
    first = train_items(1, 3)
    again = train_items(1, 3, exclude_keys={first[0][key]})
    assert first[0][key] not in {item[key] for item in again}
    assert again[0] == first[1]


def test_sets_repeat_no_reference_and_final_sets_skip_dev():
    dev = eval_set(DEV_SETS[0], 25, "dev")
    assert dev[:30] == eval_set(DEV_SETS[0], 3, "dev")
    dev_keys = {item["key"] for item in dev}
    assert len(dev_keys) == len(dev)
    for final in FINAL_SETS:
        keys = [item["key"] for item in eval_set(final, 25)]
        assert len(set(keys)) == len(keys) and dev_keys.isdisjoint(keys)


def test_train_shares_no_reference_or_stdin_with_dev_and_final_sets():
    reserved = reserved_keys()
    unfiltered = train_items(0, 400)
    assert any(item["key"] in reserved for item in unfiltered)  # the filter has work to do at this size
    for item in train_items(0, 400, reserved):
        assert reserved.isdisjoint((item["key"], item["stdin_key"])), item["id"]


def test_train_items_repeat_no_reference():
    items = train_items(0, 400)
    assert len({item["key"] for item in items}) == len(items)
    assert items[-1]["seed"] > len(items) - 1  # repeats were drawn and skipped


def test_key_ignores_whitespace_only():
    assert item_key("long target(long a)\n{\n    return a;\n}\n") == item_key("long target(long a) { return a; }")
    assert item_key("long target(long a) { return a; }") != item_key("long target(long a) { return -a; }")


def test_template_key_masks_constants_and_whitespace_only():
    assert template_key("long target(long a)\n{\n    return a * 3 + 0x1f;\n}\n") == template_key(
        "long target(long a) { return a * -12 + 7u; }"
    )
    times, xor = "long target(long a) { return a * 3; }", "long target(long a) { return a ^ 3; }"
    assert template_key(times) != template_key(xor)


def test_held_template_draw_is_the_full_draw_without_held_templates():
    full = train_items(1, 200)
    held = train_items(1, 50, hold_templates=True)
    assert any(map(is_held_template, full))  # the filter has work to do at this size
    assert held == [item for item in full if not is_held_template(item)][:50]


def test_template_holdout_set_splits_held_and_trained_templates_apart_from_train():
    train = train_items(0, 400, hold_templates=True)
    exclude = frozenset(item["key"] for item in eval_set(11, 3))
    items = template_holdout_set(11, 3, train, exclude)
    assert Counter((item["family"], item["held_template"]) for item in items) == {
        (family, held): 3 for family in HOLDOUT_FAMILIES for held in (True, False)
    }
    trained = {template_key(item["source"]) for item in train}
    for item in items:
        assert item["held_template"] == is_held_template(item) == (template_key(item["source"]) not in trained)
    keys = [key for item in items for key in (item["key"], item["stdin_key"])]
    assert len(set(keys)) == len(keys)
    assert set(keys).isdisjoint(exclude | {key for item in train for key in (item["key"], item["stdin_key"])})
    with pytest.raises(ValueError, match="above the final sets"):
        template_holdout_set(max(FINAL_SETS), 1, train)


def test_family_set_draws_only_its_families_apart_from_excluded_keys():
    exclude = frozenset(key for item in train_items(0, 400) for key in (item["key"], item["stdin_key"]))
    items = family_set(FIRST_POST_HOC_SET, 5, ("arith", "bits"), exclude)
    assert [item["family"] for item in items] == ["arith", "bits"] * 5
    keys = [key for item in items for key in (item["key"], item["stdin_key"])]
    assert len(set(keys)) == len(keys)
    assert set(keys).isdisjoint(exclude)
    assert family_set(FIRST_POST_HOC_SET, 2, ("arith", "bits"), exclude) == items[:4]  # a smaller set is a prefix
    with pytest.raises(ValueError, match="post-hoc sets start"):
        family_set(FIRST_POST_HOC_SET - 1, 1, ("arith",))
    with pytest.raises(ValueError, match="families must be among"):
        family_set(FIRST_POST_HOC_SET, 1, ("arith", "float"))


@pytest.mark.parametrize("family", FAMILIES)
def test_item_shape(family):
    item = build_item("eval", 11, family)
    assert item["expected"].count("\n") == TESTS_PER_ITEM == int(item["stdin"].split()[0])
    types = item["header"].removesuffix(item["reference"].split("\n", 1)[0] + ";\n")
    assert item["source"] == f"{types}{item['reference']}"
    assert item["prompt"] == f"{INSTRUCTIONS}\n\n```c\n{item['source']}```"  # no case shown
    assert types != item["header"]


def _run_reference(item, tmp_path, flags):
    """Build the reference with its harness as the checker does and return the harness's stdout on the cases."""
    (tmp_path / "task.h").write_text(item["header"])
    (tmp_path / "reference.c").write_text('#include "task.h"\n' + item["reference"])
    (tmp_path / "harness.c").write_text('#include "task.h"\n' + item["harness"])
    binary = tmp_path / "reference"
    sources = [str(tmp_path / "reference.c"), str(tmp_path / "harness.c")]
    compiled = subprocess.run([*CC, "-std=c11", *flags, "-o", str(binary), *sources], capture_output=True, text=True)
    assert compiled.returncode == 0, compiled.stderr
    ran = subprocess.run([str(binary)], input=item["stdin"], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, (item["id"], ran.stderr)
    return ran.stdout


@pytest.mark.skipif(shutil.which(CC[0]) is None, reason="needs a C compiler (set CC)")
@pytest.mark.parametrize("family", FAMILIES)
def test_c_reference_matches_its_model(family, tmp_path):
    ubsan = ["-O0", "-fsanitize=undefined", "-fsanitize-trap=all"]
    for k in range(ITEMS_PER_FAMILY):
        item = build_item("eval", 1000 + k * len(FAMILIES), family)
        assert _run_reference(item, tmp_path, ubsan) == item["expected"], item["reference"]
        assert _run_reference(item, tmp_path, ["-O2"]) == item["expected"], item["reference"]
