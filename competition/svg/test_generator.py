"""Specs are deterministic per (split, seed), keep held-out families and canvases out of train, and serialize."""

import hashlib
import json
import re

import pytest
from generator import (
    DRAWS,
    FAMILIES,
    HELD_OUT_CANVASES,
    HELD_OUT_FAMILIES,
    SEEN_FAMILIES,
    TRAIN_CANVASES,
    TRAIN_FAMILIES,
    TRAIN_ONLY_FAMILIES,
    TRAIN_SPLITS,
    WORDINGS,
    build_spec,
    build_specs,
    canonical_task,
    dev_specs,
    eval_specs,
)
from verifier import score


def test_same_seed_same_spec_and_splits_differ():
    assert build_spec("train", 11) == build_spec("train", 11)
    assert build_spec("train", 11)["prompt"] != build_spec("eval", 11)["prompt"]


def test_train_never_holds_a_held_out_family_or_canvas():
    for split in TRAIN_SPLITS:
        for seed in range(400):
            spec = build_spec(split, seed)
            assert spec["family"] in DRAWS[split].families and not spec["held_out"]
            assert tuple(spec["canvas"]) not in HELD_OUT_CANVASES


def test_eval_covers_every_family_and_the_held_out_canvas():
    specs = [build_spec("eval", seed) for seed in range(400)]
    assert {s["family"] for s in specs} == set(FAMILIES)
    assert any(tuple(s["canvas"]) in HELD_OUT_CANVASES for s in specs)
    assert all(s["held_out"] for s in specs if s["family"] in HELD_OUT_FAMILIES)


def test_no_train_canvas_is_a_held_canvas_turned_either_way():
    """A held canvas on its side is not unseen: training on 400x250 would void the 250x400 cell."""
    held = {c for w, h in HELD_OUT_CANVASES for c in ((w, h), (h, w))}
    assert not held & {canvas for split in TRAIN_SPLITS for canvas in DRAWS[split].canvases}
    assert not held & {tuple(build_spec(split, seed)["canvas"]) for split in TRAIN_SPLITS for seed in range(400)}


def test_reported_and_dev_eval_sets_are_the_ones_scored_so_far():
    """Sets 0-3 and 7-9 hash to their digest at 6fe5c8ad: a generator change that moves one voids stored answers."""
    digest = hashlib.sha256()
    for n in (0, 1, 2, 3, 7, 8, 9):
        for spec in eval_specs(n, 25):
            digest.update(json.dumps([spec["id"], spec["prompt"], spec["constraints"], spec["gold_svg"]]).encode())
    assert digest.hexdigest() == "c14245a2ddaa793592347ab168555442641979d68ef56f76b5e813a808a85b30"


def test_a_held_out_family_is_refused_in_train():
    for split in TRAIN_SPLITS:
        with pytest.raises(ValueError, match=f"not in the {split} split"):
            build_spec(split, 0, HELD_OUT_FAMILIES[0])


def test_train_only_families_are_never_evaluated_and_hold_no_held_relation():
    """Eval sets build no train-only family; train specs state no mirror and each takes a seed of its own."""
    for family in TRAIN_ONLY_FAMILIES:
        with pytest.raises(ValueError, match="not in the eval split"):
            build_spec("eval", 0, family)
    assert {s["family"] for s in eval_specs(0, 2)} == set(FAMILIES)
    specs = build_specs("train-families", TRAIN_FAMILIES, 4, 0)
    assert len({s["seed"] for s in specs}) == len(specs)
    assert {s["family"] for s in specs} == set(TRAIN_FAMILIES) and set(TRAIN_ONLY_FAMILIES) <= set(TRAIN_FAMILIES)
    for split in TRAIN_SPLITS:
        for seed in range(300):
            assert all(c["type"] != "symmetric" for c in build_spec(split, seed)["constraints"])
    for split in ("train", "train-wide"):
        with pytest.raises(ValueError, match=f"not in the {split} split"):
            build_spec(split, 0, TRAIN_ONLY_FAMILIES[0])


def test_dev_sets_hold_only_train_only_families_drawn_as_eval_specs():
    """A dev set scores the train-only families in eval wording on eval canvases, apart from every eval set."""
    specs = dev_specs(10, 25)
    assert [s["family"] for s in specs] == [f for f in TRAIN_ONLY_FAMILIES for _ in range(25)]
    assert all(canonical_task(s["prompt"]) == s["prompt"] and s["split"] == "dev" for s in specs)
    assert {tuple(s["canvas"]) for s in specs} <= set(TRAIN_CANVASES + HELD_OUT_CANVASES)
    assert not {s["id"] for s in specs} & {s["id"] for s in dev_specs(11, 25)}
    with pytest.raises(ValueError, match="not in the dev split"):
        build_spec("dev", 0, FAMILIES[0])


def test_spec_round_trips_through_json_and_states_plain_lattice_numbers():
    for seed in range(100):
        spec = build_spec("eval", seed)
        assert json.loads(json.dumps(spec)) == spec
        sentence = spec["prompt"].split("\n")[0]
        numbers = [int(n) for n in re.findall(r"\d+", sentence)]
        assert all(n % 5 == 0 for n in numbers), sentence


def test_every_family_and_canvas_has_a_gold_meeting_every_constraint():
    """The eval's ceiling and the SFT warm-up data: each gold passes all constraints with no stray."""
    built = set()
    for split, (families, _, canvases, _) in DRAWS.items():
        for family in families:
            for seed in range(60):
                spec = build_spec(split, seed, family)
                reward, details = score(spec, spec["gold_svg"])
                assert reward == 1.0 and details["all_passed"] and details["strays"] == 0, spec["id"]
                built.add((split, family, tuple(spec["canvas"])))
        assert built >= {(split, f, c) for f in families for c in canvases}


def test_the_prompt_states_every_convention_the_verifier_grades():
    """A triangle is graded upright, a centre as its bounding box's, a count spec on a minimum side: each is said."""
    for seed in range(200):
        spec = build_spec("eval", seed)
        _, details = score(spec, spec["gold_svg"])
        types = {c["type"] for c in details["constraints"]}
        if "upright" in types:
            assert "a triangle points up: one corner above the middle of a horizontal base" in spec["prompt"]
        if "at" in types or "symmetric" in types:
            assert "A shape's centre is the centre of its bounding box" in spec["prompt"]
        for c in details["constraints"]:
            if c["type"] == "min_size":
                assert f"every shape is at least {c['value']} wide and {c['value']} tall" in spec["prompt"]
        assert ("min_size" in types) == (spec["family"] == "count")


def _row_steps(split, seeds):
    """(step between centres minus the shape's size along the row) of every row spec built from `seeds`."""
    steps = []
    for seed in seeds:
        spec = build_spec(split, seed, "row")
        at = next(c for c in spec["constraints"] if c["type"] == "at")
        size = next(c for c in spec["constraints"] if c["type"] == "size")
        along = 0 if at["points"][0][1] == at["points"][1][1] else 1
        count = spec["groups"][0]["count"]
        steps.append((at["points"][1][along] - at["points"][0][along]) / (count - 1) - (size["w"], size["h"])[along])
    return steps


def test_wide_train_rows_space_wider_than_eval_rows():
    """The eval's rows step by size + 10 to 30, as the recipe's train rows do; wide train rows step further."""
    assert all(10 <= gap <= 30 for split in ("eval", "train") for gap in _row_steps(split, range(200)))
    wide = _row_steps("train-wide", range(200))
    assert any(gap < 10 for gap in wide) and sum(gap > 30 for gap in wide) > len(wide) / 3


def test_eval_says_first_wordings_and_wide_train_maps_back_to_them():
    """Eval and recipe train prompts are their own canonical text; a wide train draw says every other wording, and
    its canonical text keeps its numbers and holds none of them."""
    for spec in eval_specs(0, 25) + build_specs("train", SEEN_FAMILIES, 25, 0):
        assert canonical_task(spec["prompt"]) == spec["prompt"]
    marks = {max(re.split(r"\{\w+\}", w), key=len) for wordings in WORDINGS.values() for w in wordings[1:]}
    drawn = set()
    for seed in range(600):
        task = build_spec("train-wide", seed)["prompt"].split("\n")[0]
        canonical = canonical_task(task)
        assert sorted(re.findall(r"\d+", canonical)) == sorted(re.findall(r"\d+", task)), task
        assert not [mark for mark in marks if mark in canonical], canonical
        drawn |= {mark for mark in marks if mark in task}
    assert drawn == marks
