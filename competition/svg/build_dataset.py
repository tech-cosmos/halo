"""Write the SVG entry's training dataset, as published on Hugging Face, from the training command's own arguments.

Warm-up rows (specs answered by gold SVGs) are rebuilt from rounds.py's seeds; a run directory's rounds (scored samples,
trained rows) are copied beside them, and its warm-up file must equal the rebuild. Every row is matched against each
eval set the run scores or keeps out of training: an exact or near match among trained rows fails the build.
Run: python competition/svg/build_dataset.py --publish <empty dir> <rounds.py arguments, --out <run dir> included>
"""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from fnmatch import fnmatch
from pathlib import Path

from rounds import HERE, build_parser, read_jsonl, reported_eval_index, warmup_rows, warmup_specs

SOURCES = ("generator.py", "svg_subset.py", "verifier.py")  # what fixes a spec, its gold SVG and its reward
SPEC_FIELDS = ("id", "seed", "family", "canvas", "prompt", "constraints", "gold_svg")
TRAINED = ("exact", "near")


def _user_prompt(row):
    """The spec text a trained row answers: an offline GRPO row's prompt or an SFT row's first message."""
    return (row["prompt"] if "prompt" in row else row["messages"])[0]["content"]


def _overlap(index, specs):
    return dict(Counter(index.match(spec) or "none" for spec in specs))


def _git_commit():
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=False)
    return done.stdout.strip() or None


def _warmup(args, index, run):
    """Return (published rows, record); a run's own warm-up file must hold exactly the rebuilt training rows."""
    first_seed, specs = warmup_specs(args.seed, args.warmup_steps, args.train_split)
    kept = [spec for spec in specs if index.match(spec) not in TRAINED]
    trained = warmup_rows(kept, index)
    stored = run / "warmup" / "train.jsonl"
    if stored.is_file() and read_jsonl(stored) != trained:
        raise ValueError(f"{stored} differs from the rows seed {args.seed} rebuilds: the run used other arguments")
    rows = [{**{k: spec[k] for k in SPEC_FIELDS}, **row} for spec, row in zip(kept, trained, strict=True)]
    record = {"split": args.train_split, "first_seed": first_seed, "specs": len(specs)}
    record["eval_overlap_dropped"] = len(specs) - len(kept)
    return rows, record


def _rounds(run):
    """Yield (round number, sampled rows, trained rows or None) of every round directory under `run`, in order."""
    for here in sorted(run.glob("round-*"), key=lambda p: int(p.name.split("-")[1])):
        sampled = read_jsonl(here / "samples" / "samples.jsonl")
        train = here / "train.jsonl"
        yield int(here.name.split("-")[1]), sampled, read_jsonl(train) if train.is_file() else None


def build(args, publish):
    """Write every data file, build.json and the dataset card into `publish`; return the build record."""
    index = reported_eval_index(args)
    files = {}
    if args.warmup_steps:
        rows, warmup = _warmup(args, index, args.out)
        files["warmup"] = (rows, rows, True)
    for r, sampled, trained in _rounds(args.out):
        files[f"round-{r}-samples"] = (sampled, sampled, False)
        if trained is not None:
            specs = {row["prompt"]: row for row in sampled}
            missing = [row for row in trained if _user_prompt(row) not in specs]
            if missing:
                raise ValueError(f"round {r}: {len(missing)} trained rows answer a prompt the round never sampled")
            files[f"round-{r}-train"] = (trained, [specs[_user_prompt(row)] for row in trained], True)
    record = {
        "command": sys.argv,
        "rounds_args": vars(args),
        "git_commit": _git_commit(),
        "sources_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in SOURCES},
        "warmup": warmup if args.warmup_steps else None,
        "files": {},
    }
    for name, (rows, specs, is_trained) in files.items():
        overlap = _overlap(index, specs)
        if is_trained and any(overlap.get(kind) for kind in TRAINED):
            raise ValueError(f"{name}: trained rows match an eval set {overlap}: they must never be trained on")
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (publish / "data").mkdir(parents=True, exist_ok=True)
        (publish / "data" / f"{name}.jsonl").write_text(text)
        sha = hashlib.sha256(text.encode()).hexdigest()
        record["files"][name] = {"rows": len(rows), "trained": is_trained, "eval_overlap": overlap, "sha256": sha}
    (publish / "build.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    (publish / "README.md").write_text(_card(record))
    return record


def _card(record):
    configs = {"warmup": "warmup", "round_samples": "round-*-samples", "round_train": "round-*-train"}
    present = {name: glob for name, glob in configs.items() if any(fnmatch(f, glob) for f in record["files"])}
    yaml = "\n".join(f"- config_name: {name}\n  data_files: data/{glob}.jsonl" for name, glob in present.items())
    table = "\n".join(f"| {name} | {f['rows']} | {f['trained']} |" for name, f in record["files"].items())
    rounds = "; round files hold the model's own sampled answers with the verifier's reward"
    rounds = rounds if set(present) - {"warmup"} else ""
    return f"""---
configs:
{yaml}
---
Training data for a LoRA post-training of Qwen/Qwen3-4B-Instruct-2507 that writes SVG from a plain-language layout
spec, built for the White Circle Halo Competition (track ft-hf). Specs and gold SVGs come from a seeded procedural
generator{rounds}. `build.json` records the command, the seeds, the generator's commit and source hashes, and each
file's overlap with the eval sets.

| file | rows | trained on |
|---|---|---|
{table}
"""


def main(argv=None):
    parser = build_parser()
    parser.add_argument("--publish", type=Path, required=True, help="empty directory the dataset is written to")
    args = parser.parse_args(argv)
    if args.publish.exists() and any(args.publish.iterdir()):
        raise SystemExit(f"{args.publish} is not empty: build into a fresh one so no stale round file is published")
    record = build(args, args.publish)
    for name, f in record["files"].items():
        print(f"{name}: {f['rows']} rows, eval overlap {f['eval_overlap']}")  # noqa: T201


if __name__ == "__main__":
    main()
