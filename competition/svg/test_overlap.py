"""The overlap index finds a spec again verbatim, with nudged numbers, or with the same structure only."""

import re

from generator import build_spec, eval_specs
from overlap import OverlapIndex


def _shifted(spec, by):
    """`spec` with every number of its task sentence but the canvas moved by `by`."""
    task, rest = spec["prompt"].split("\n", 1)
    head, body = task.split(", ", 1)
    body = re.sub(r"\d+", lambda m: str(int(m.group()) + by), body)
    return {**spec, "prompt": f"{head}, {body}\n{rest}"}


def test_match_grades_exact_near_and_structure():
    spec = build_spec("train", 3, "absolute")
    index = OverlapIndex([spec])
    assert index.match(spec) == "exact"
    assert index.match(_shifted(spec, 5)) == "near"
    assert index.match(_shifted(spec, 50)) == "structure"
    assert index.match(build_spec("train", 4, "row")) is None


def test_eval_sets_share_no_spec():
    first, second = eval_specs(0, 5), eval_specs(1, 5)
    assert not {s["prompt"] for s in first} & {s["prompt"] for s in second}
