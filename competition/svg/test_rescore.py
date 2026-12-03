"""Rescoring rebuilds each spec as build_specs does (family pinned) and counts earlier passes that hold a stray."""

import pytest
from generator import FAMILIES, build_spec
from rescore import rescore_rows

JUNK = '<ellipse cx="3" cy="3" rx="2" ry="1" fill="gray"/>'


def _stored(spec, texts, passed):
    keep = ("id", "split", "seed", "family", "held_out", "canvas", "prompt")
    answers = [{"text": t, "finish": "stop", "tokens": 1, "all_passed": p} for t, p in zip(texts, passed, strict=True)]
    return {**{k: spec[k] for k in keep}, "completions": answers}


def test_a_stored_pass_with_a_stray_is_counted_and_no_longer_passes():
    spec = build_spec("eval", 7, FAMILIES[0])
    gold = spec["gold_svg"]
    junked = gold.replace("</svg>", JUNK + "</svg>")
    rows, counts = rescore_rows([_stored(spec, [gold, junked, "<svg/>"], [True, True, False])])
    assert counts == {"answers": 3, "passed_before": 2, "passed_after": 1, "passes_with_strays": 1}
    gold_answer, junk_answer, empty_answer = rows[0]["completions"]
    assert gold_answer["all_passed"] and gold_answer["reward"] == 1.0 and gold_answer["strays"] == 0
    assert not junk_answer["all_passed"] and junk_answer["strays"] == 1
    assert empty_answer["reward"] == 0.0 and empty_answer["gate"]


def test_answers_to_another_prompt_are_refused():
    row = _stored(build_spec("eval", 7, FAMILIES[0]), ["<svg/>"], [False])
    row["prompt"] += " Make it blue."
    with pytest.raises(ValueError, match="another prompt"):
        rescore_rows([row])
