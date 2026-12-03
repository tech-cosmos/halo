"""Rescore stored answers (sample.py or eval.py rows) with the current verifier, so runs scored under different
verifier commits compare under one. Writes `<name>.rescored.jsonl` beside each input and prints, per file, the pass
rate before and after and how many earlier passes held a stray shape.
Run: python competition/svg/rescore.py <rows.jsonl> [...]
"""

import argparse
import json
from pathlib import Path

from generator import build_spec
from sample import score_answer


def rescore_rows(rows):
    """Return (rescored rows, counts): each answer scored again against its spec, rebuilt from (split, seed, family)."""
    counts = {"answers": 0, "passed_before": 0, "passed_after": 0, "passes_with_strays": 0}
    out = []
    for row in rows:
        spec = build_spec(row["split"], row["seed"], row["family"])
        if spec["prompt"] != row["prompt"]:
            raise ValueError(
                f"{row['id']}: the generator now builds another prompt; these answers are not its answers"
            )
        answers = [score_answer(spec, a["text"], a["finish"], a["tokens"]) for a in row["completions"]]
        for old, new in zip(row["completions"], answers, strict=True):
            counts["answers"] += 1
            counts["passed_before"] += old["all_passed"]
            counts["passed_after"] += new["all_passed"]
            counts["passes_with_strays"] += old["all_passed"] and bool(new["strays"])
        out.append({**row, "completions": answers})
    return out, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for path in args.rows:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rescored, counts = rescore_rows(rows)
        path.with_suffix(".rescored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rescored))
        print(f"{path}: {json.dumps(counts)}", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
