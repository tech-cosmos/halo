"""Exact and near-duplicate overlap between training specs and eval specs.

Two specs are near duplicates when their task sentences, in the eval's wording (`canonical_task`), match once every
number is masked (same canvas, shapes, colours, counts and relations) and each stated number differs by at most
NEAR_TOLERANCES verifier tolerances.
`OverlapIndex` lets a training-data builder drop such specs; run this file to report the overlap.
Run: python competition/svg/overlap.py --train-seeds 20000 --eval-sets 0 1 2 --fresh-sets 7 8 9
"""

import argparse
import re
import sys
from collections import Counter

from generator import FAMILIES, build_spec, canonical_task, eval_specs
from verifier import tolerance

NEAR_TOLERANCES = 2
_NUMBER = re.compile(r"\d+")


def _task(spec):
    return canonical_task(spec["prompt"].split("\n", 1)[0])


def _signature(spec):
    """(canvas and number-masked task sentence, the sentence's numbers)."""
    task = _task(spec)
    return (tuple(spec["canvas"]), _NUMBER.sub("#", task)), tuple(int(n) for n in _NUMBER.findall(task))


class OverlapIndex:
    """The specs one side holds, queried for exact, structural and near matches of another spec."""

    def __init__(self, specs):
        self._tasks = {_task(s) for s in specs}
        self._numbers = {}
        for spec in specs:
            key, numbers = _signature(spec)
            self._numbers.setdefault(key, []).append(numbers)

    def match(self, spec):
        """Return "exact", "near", "structure" (same masked sentence, numbers further apart) or None."""
        if _task(spec) in self._tasks:
            return "exact"
        key, numbers = _signature(spec)
        if key not in self._numbers:
            return None
        limit = NEAR_TOLERANCES * tolerance(spec["canvas"])
        for other in self._numbers[key]:
            if max((abs(a - b) for a, b in zip(numbers, other, strict=True)), default=0) <= limit:
                return "near"
        return "structure"


def report(index, specs, name):
    """Print overlap counts per family of `specs` against `index`; return how many are exact or near."""
    counts = {family: Counter() for family in FAMILIES}
    for spec in specs:
        counts[spec["family"]][index.match(spec)] += 1
    print(f"{name}: {len(specs)} specs; family n exact near structure")  # noqa: T201
    for family, c in counts.items():
        print(f"  {family:12s} {c.total():4d} {c['exact']:4d} {c['near']:4d} {c['structure']:4d}")  # noqa: T201
    return sum(c["exact"] + c["near"] for c in counts.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-seeds", type=int, default=20_000, help="train specs with seeds 0 .. N - 1")
    parser.add_argument("--eval-sets", type=int, nargs="+", default=[0, 1, 2], help="eval.py --seed values")
    parser.add_argument("--fresh-sets", type=int, nargs="+", default=[7, 8, 9], help="sets no one tuned on")
    parser.add_argument("--per-family", type=int, default=25)
    args = parser.parse_args()

    index = OverlapIndex([build_spec("train", seed) for seed in range(args.train_seeds)])
    hits = 0
    for name, sets in (("eval", args.eval_sets), ("fresh", args.fresh_sets)):
        specs = [spec for n in sets for spec in eval_specs(n, args.per_family)]
        hits += report(index, specs, f"{name} sets {sets} vs {args.train_seeds} train specs")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
