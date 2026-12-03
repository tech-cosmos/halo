"""Specs are deterministic per (split, seed), keep held-out families and canvases out of train, and serialize."""

import json
import re

from generator import (
    FAMILIES,
    HELD_OUT_CANVASES,
    HELD_OUT_FAMILIES,
    TRAIN_CANVASES,
    TRAIN_FAMILIES,
    build_spec,
)
from verifier import score


def test_same_seed_same_spec_and_splits_differ():
    assert build_spec("train", 11) == build_spec("train", 11)
    assert build_spec("train", 11)["prompt"] != build_spec("eval", 11)["prompt"]


def test_train_never_holds_a_held_out_family_or_canvas():
    for seed in range(400):
        spec = build_spec("train", seed)
        assert spec["family"] in TRAIN_FAMILIES and not spec["held_out"]
        assert tuple(spec["canvas"]) not in HELD_OUT_CANVASES


def test_eval_covers_every_family_and_the_held_out_canvas():
    specs = [build_spec("eval", seed) for seed in range(400)]
    assert {s["family"] for s in specs} == set(FAMILIES)
    assert any(tuple(s["canvas"]) in HELD_OUT_CANVASES for s in specs)
    assert all(s["held_out"] for s in specs if s["family"] in HELD_OUT_FAMILIES)


def test_a_held_out_family_is_refused_in_train():
    try:
        build_spec("train", 0, HELD_OUT_FAMILIES[0])
    except ValueError:
        return
    raise AssertionError("train built a held-out family")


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
    for split, families, canvases in (
        ("train", TRAIN_FAMILIES, TRAIN_CANVASES),
        ("eval", FAMILIES, TRAIN_CANVASES + HELD_OUT_CANVASES),
    ):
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
