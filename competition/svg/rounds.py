"""Offline GRPO in rounds on the SVG task: sample, score, train, evaluate, repeat, as one seeded run.

An optional SFT warm-up trains a LoRA on gold SVGs, scores chosen checkpoints on a dev eval set (a learning curve)
and is merged, so the rounds and their KL anchor start from it. Each round samples K answers per fresh train-split
spec (sample.py), trains offline GRPO on groups whose rewards differ (--round-kind imitation: SFT on the specs' own
passing answers, imitation.py), and scores the adapter on the dev set (eval.py), which only stops a collapse: the run
reports its last model, the round count being fixed in advance. The reported eval sets are scored once, at the end,
on the base and that model; a probe lists none and reads dev alone. Prints wall time per stage.
Run: python competition/svg/rounds.py --out <dir> --seed 0; after an interruption, the same command with --resume.
"""

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml
from generator import DRAWS, TRAIN_SPLITS, build_specs, dev_specs, eval_specs
from imitation import imitation_rows
from overlap import OverlapIndex
from sample import MODEL, REVISION
from svg_subset import parse_answer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONFIG = REPO / "examples/grpo/offline/qwen3/offline-grpo-qwen3-4b-svg-lora.yaml"
WARMUP_CONFIG = REPO / "examples/sft/ministral3/ministral3-8b-svg-warmup-lora.yaml"
GROUPS_PER_STEP = 16  # groups' worth of rows per optimizer step: the config's batch x accumulation = this x --samples
RUN_SEED_STRIDE = 1_000_000  # train-spec seeds of runs --seed N and N + 1 never meet
WARMUP_SEED_OFFSET = 500_000  # warm-up specs start here within a run's stride; round specs stay below it
HARD_MIX_FLOOR = 0.25  # under --hard-mix a family keeps this share of an even split at least, so it stays measured
DOT_SIDE = 10  # px, the golds' smallest side: an answer's area shape below it is a dot


def run_stage(name, cmd, log):
    """Run one stage in its own process (the GPU is free when it returns); return its wall seconds."""
    env = {**os.environ, "PYTHONPATH": str(REPO)}  # the checkout's halo, not the image's copy
    start = time.time()
    with open(log, "w") as f:
        code = subprocess.run(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
    seconds = time.time() - start
    print(f"  stage {name}: {seconds:.0f} s, log {log}", flush=True)  # noqa: T201
    if code:
        tail = Path(log).read_text().splitlines()[-20:]
        raise RuntimeError(f"stage {name} exited {code}; last lines of {log}:\n" + "\n".join(tail))
    return seconds


def cached_stage(resume, name, cmd, log):
    """Run a stage and mark it done beside its log; under `resume` a stage marked done is not run again.

    Return its wall seconds (the stored ones when skipped)."""
    done = Path(f"{log}.done")
    if resume and done.is_file():
        seconds = float(done.read_text())
        print(f"  stage {name}: done before ({seconds:.0f} s), log {log}", flush=True)  # noqa: T201
        return seconds
    seconds = run_stage(name, cmd, log)
    done.write_text(f"{seconds}\n")
    return seconds


def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def is_varied(row):
    """True when a sampled group's rewards are not all equal: the only groups GRPO can learn from."""
    return len({a["reward"] for a in row["completions"]}) > 1


def training_groups(rows, steps, rng, eval_index=None):
    """Pick `steps` x GROUPS_PER_STEP groups whose rewards are not all equal, as few full steps as there are.

    A spec that `eval_index` (an OverlapIndex of eval specs) matches exactly or nearly is never trained on.
    """
    varied = [r for r in rows if is_varied(r)]
    if eval_index is not None:
        varied = [r for r in varied if eval_index.match(r) not in ("exact", "near")]
    rng.shuffle(varied)
    return varied[: min(steps, len(varied) // GROUPS_PER_STEP) * GROUPS_PER_STEP]


def warmup_rows(specs, eval_index):
    """SFT rows answering each spec with its gold SVG; specs `eval_index` matches exactly or nearly are dropped."""
    return [
        {"messages": [{"role": "user", "content": s["prompt"]}, {"role": "assistant", "content": s["gold_svg"]}]}
        for s in specs
        if eval_index.match(s) not in ("exact", "near")
    ]


def hard_mix_counts(sampled, total, families):
    """Split `total` specs over `families` in proportion to each family's share of varied groups among its specs
    in `sampled` (the previous round): a family the model passes 8 of 8 or fails alike yields no GRPO signal."""
    yields = {}
    for family in families:
        mine = [r for r in sampled if r["family"] == family]
        yields[family] = sum(map(is_varied, mine)) / len(mine) if mine else 1.0
    weight = sum(yields.values())
    if not weight:
        return dict.fromkeys(families, total // len(families))
    floor = math.ceil(HARD_MIX_FLOOR * total / len(families))
    return {family: max(floor, round(total * y / weight)) for family, y in yields.items()}


def offline_row(row):
    return {
        "prompt": [{"role": "user", "content": row["prompt"]}],
        "completions": [[{"role": "assistant", "content": a["text"]}] for a in row["completions"]],
        "rewards": [a["reward"] for a in row["completions"]],
    }


def distinct_share(rows):
    """Mean share of distinct answer texts per prompt: 1.0 when no two samples of a prompt are equal."""
    return statistics.fmean(len({a["text"] for a in r["completions"]}) / len(r["completions"]) for r in rows)


def answer_sizes(rows):
    """Median answer tokens, share cut at the token cap, and the shorter side of every drawn area shape: its median
    and the share of dots below DOT_SIDE (not rewarded: shrinking shapes makes "no overlap" free)."""
    answers = [(r, a) for r in rows for a in r["completions"]]
    sides = [
        min(shape.width, shape.height)
        for r, a in answers
        for shape in parse_answer(a["text"], tuple(r["canvas"])).shapes
        if shape.kind in ("rect", "circle", "triangle", "polygon") and not shape.hidden
    ]
    return {
        "median_tokens": statistics.median(a["tokens"] for _, a in answers),
        "cap_share": statistics.fmean(a["finish"] == "length" for _, a in answers),
        "median_side": statistics.median(sides) if sides else None,
        "dot_share": statistics.fmean(side < DOT_SIDE for side in sides) if sides else None,
    }


def paired(before, after, held_out, rng, resamples=2000):
    """Change per eval spec (after - before) on one side of the split in reward and in pass (every constraint met, nothing stray),
    each a mean with a 95% bootstrap interval over the same resampled specs."""
    old = {r["id"]: r["completions"][0] for r in before if r["held_out"] == held_out}
    pairs = [(r["completions"][0], old[r["id"]]) for r in after if r["held_out"] == held_out]
    diffs = {
        "reward": [a["reward"] - b["reward"] for a, b in pairs],
        "pass": [int(a["all_passed"]) - int(b["all_passed"]) for a, b in pairs],
    }
    picks = [rng.choices(range(len(pairs)), k=len(pairs)) for _ in range(resamples)]
    result = {"n": len(pairs)}
    for key, d in diffs.items():
        means = sorted(statistics.fmean(d[i] for i in pick) for pick in picks)
        result[key] = {"mean": statistics.fmean(d), "lo": means[resamples // 40], "hi": means[-resamples // 40]}
    return result


def both_sides(before, after, rng):
    return {side: paired(before, after, side == "held_out", rng) for side in ("seen", "held_out")}


def eval_report(rows):
    def side(flag):
        mine = [r["completions"][0] for r in rows if r["held_out"] == flag]
        ious = [a["gold_iou"] for a in mine if a["gold_iou"] is not None]
        return {
            "reward": statistics.fmean(a["reward"] for a in mine),
            "pass": statistics.fmean(a["all_passed"] for a in mine),
            "gold_iou": statistics.fmean(ious) if ious else None,  # not rewarded: the gaming check
        }

    return {"seen": side(False), "held_out": side(True)}


def pin_model(config, model):
    """Train from `model`; the config's hub revision pins only the hub base, not a local warmed model."""
    if model != MODEL:
        config.update(model_name_or_path=str(model))
        config.pop("model_revision", None)


def rows_per_step(config):
    return config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]


def round_data(kind, sampled, args, rng, eval_index):
    """Return (training rows, steps, record fields) of one round over its samples; specs matching eval never train.

    GRPO trains groups whose rewards differ; imitation trains one pass over the passing answers (gold for specs
    with none unless --no-gold-for-misses), family-balanced, in full steps of the warm-up config's batch."""
    if kind == "grpo":
        groups = training_groups(sampled, args.steps_per_round, rng, eval_index)
        return (
            [offline_row(g) for g in groups],
            len(groups) // GROUPS_PER_STEP,
            {"spec_seeds": [g["seed"] for g in groups], "train_rows": len(groups)},
        )
    kept = [r for r in sampled if eval_index.match(r) not in ("exact", "near")]
    rows, counts = imitation_rows(kept, gold_for_misses=args.gold_for_misses)
    rng.shuffle(rows)
    steps = len(rows) // rows_per_step(yaml.safe_load(WARMUP_CONFIG.read_text()))
    golds = sum(c["golds"] for c in counts.values())
    fields = {"spec_seeds": [r["seed"] for r in kept], "imitation": counts, "train_rows": len(rows), "golds": golds}
    return rows, steps, fields


def write_round_config(path, args, data, train_dir, max_steps, resume, model=MODEL, kind="grpo"):
    config = yaml.safe_load((CONFIG if kind == "grpo" else WARMUP_CONFIG).read_text())
    pin_model(config, model)
    rows = rows_per_step(config)
    if kind == "grpo" and rows != GROUPS_PER_STEP * args.samples:
        raise ValueError(f"{CONFIG.name} trains {rows} rows a step, not {GROUPS_PER_STEP} groups x {args.samples}")
    if kind == "imitation":
        config.update(lr_scheduler_type="constant_with_warmup")  # a resumed round keeps the schedule, as GRPO's does
    config.update(
        dataset=[str(data)],
        output_dir=str(train_dir),
        max_steps=max_steps,
        save_steps=max_steps,  # the only multiple of itself this round reaches: one checkpoint, at its end
        seed=args.seed,
        data_seed=args.seed,
    )
    if resume:
        config.update(resume_from_checkpoint=True, ignore_data_skip=True)  # new rows: skip none of them
    path.write_text(yaml.safe_dump(config, sort_keys=False))


def evaluate(args, model, eval_seed, out):
    cmd = [sys.executable, str(HERE / "eval.py"), "--model", str(model), "--seed", str(eval_seed)]
    cmd += ["--per-family", str(args.eval_per_family), "--max-new-tokens", str(args.max_new_tokens), "--out", str(out)]
    seconds = cached_stage(args.resume, "eval", cmd, out.with_suffix(".log"))
    return read_jsonl(out / "eval_rows.jsonl"), seconds


def warmup_specs(seed, steps, split):
    """Return (first spec seed, specs of train split `split`) the warm-up of run `seed` draws for `steps` steps."""
    rows = steps * rows_per_step(yaml.safe_load(WARMUP_CONFIG.read_text()))
    first_seed = seed * RUN_SEED_STRIDE + WARMUP_SEED_OFFSET
    families = DRAWS[split].families
    return first_seed, build_specs(split, families, -(-rows // len(families)), first_seed)


def anchor_text(path):
    """Return the text of anchor file `path`, refusing a row the warm-up would render other than as written.

    An anchor row is {"messages": [user or system turns, then the base model's own reply as one assistant string,
    special markers such as [TOOL_CALLS] kept], "tools": the tool schemas as a JSON list text, "[]" for none}; text, so
    the column has one type across rows. Other keys (provenance) may be present; the warm-up drops them."""
    lines = Path(path).read_text().splitlines()
    for n, line in enumerate(lines, 1):
        row = json.loads(line)
        turns, tools = row.get("messages"), row.get("tools")
        roles = [t.get("role") for t in turns] if isinstance(turns, list) else []
        if (
            len(roles) < 2
            or roles[-1] != "assistant"
            or not set(roles[:-1]) <= {"system", "user"}
            or not all(isinstance(t.get("content"), str) and t["content"] for t in turns)
        ):
            raise ValueError(f"{path}:{n}: messages must be user or system turns, then one assistant reply, as text")
        if not isinstance(tools, str) or not isinstance(json.loads(tools), list):
            raise ValueError(f"{path}:{n}: tools must be a JSON list as text ('[]' when the prompt declares none)")
    if not lines:
        raise ValueError(f"{path} holds no anchor rows")
    return "".join(line + "\n" for line in lines)


def write_or_match(path, text):
    """Write `text` to `path`, or raise if the file already holds other text: a shared or resumed warm-up directory
    must belong to this run's warm-up."""
    if path.is_file() and path.read_text() != text:
        raise ValueError(f"{path} holds another warm-up than this run's: give a new --warmup-dir")
    path.write_text(text)


def warm_up(args, eval_index, out):
    """Train the SFT warm-up LoRA on gold SVGs (and --anchors rows, which the trainer shuffles in), saving every step
    in --warmup-evals; return (train dir, record)."""
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(WARMUP_CONFIG.read_text())
    first_seed, specs = warmup_specs(args.seed, args.warmup_steps, args.train_split)
    rows = warmup_rows(specs, eval_index)
    data = out / "train.jsonl"
    write_or_match(data, "".join(json.dumps(r) + "\n" for r in rows))
    record = {"split": args.train_split, "first_seed": first_seed, "specs": len(specs)}
    datasets = [str(data)]
    if args.anchors:
        anchors = anchor_text(args.anchors)
        write_or_match(out / "anchors.jsonl", anchors)
        datasets.append(str(out / "anchors.jsonl"))
        config.update(tools_field="tools")
        count = anchors.count("\n")
        digest = hashlib.sha256(anchors.encode()).hexdigest()
        record["anchors"] = {"rows": count, "share": count / (count + len(rows)), "sha256": digest}
    config.update(
        dataset=datasets,
        output_dir=str(out / "train"),
        max_steps=args.warmup_steps,
        save_steps=math.gcd(args.warmup_steps, *args.warmup_evals),
        seed=args.seed,
        data_seed=args.seed,
    )
    write_or_match(out / "config.yaml", yaml.safe_dump(config, sort_keys=False))
    cmd = [sys.executable, str(REPO / "scripts/training/sft.py"), str(out / "config.yaml")]
    seconds = cached_stage(args.resume, "warmup", cmd, out / "train.log")
    record["eval_overlap_dropped"] = len(specs) - len(rows)
    return out / "train", {**record, "steps": args.warmup_steps, "seconds": {"train": seconds}}


def warmup_curve(args, train, base_rows, rng, out):
    """Score each --warmup-evals checkpoint and the last on the dev set; return a record per step, the last one's rows.

    Each record pairs its step against the base and against the curve's first step."""
    records, first_rows = [], None
    for step in [*args.warmup_evals, args.warmup_steps]:
        rows, seconds = evaluate(args, train / f"checkpoint-{step}", args.dev_seed, out / f"eval-{step}")
        first_rows = first_rows or rows
        record = {
            "round": "warmup",
            "step": step,
            "eval": eval_report(rows),
            "vs_base": both_sides(base_rows, rows, rng),
        }
        records.append({**record, "vs_first_step": both_sides(first_rows, rows, rng), "seconds": {"eval": seconds}})
    return records, rows


def final_eval(args, chosen, out, rng):
    """Score the base and the chosen model once on every reported eval set; return the paired record."""
    out.mkdir(exist_ok=True)
    base_rows, chosen_rows, seconds = [], [], 0.0
    for n in args.eval_sets:
        for rows, model, name in ((base_rows, MODEL, "base"), (chosen_rows, chosen[1], "chosen")):
            got, took = evaluate(args, model, n, out / f"{name}-set{n}")
            rows.extend(got)
            seconds += took
    return {
        "round": "final",
        "chosen": chosen[0],
        "model": str(chosen[1]),
        "eval_sets": args.eval_sets,
        "base": eval_report(base_rows),
        "eval": eval_report(chosen_rows),
        "vs_base": both_sides(base_rows, chosen_rows, rng),
        "seconds": {"eval": seconds},
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="fixes train specs, sampling and training")
    parser.add_argument(
        "--train-split", choices=TRAIN_SPLITS, default="train", help="the generator's draw of warm-up and round specs"
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--round-kind", choices=("grpo", "imitation"), default="grpo")
    parser.add_argument("--steps-per-round", type=int, default=20, help="GRPO steps; sizes every round's sampling")
    parser.add_argument("--samples", type=int, default=8, help="answers per spec, the GRPO group size")
    parser.add_argument("--oversample", type=float, default=1.5, help="specs sampled per group trained")
    parser.add_argument(
        "--hard-mix",
        action="store_true",
        help="from round 1, draw each family's specs in proportion to its share of varied groups the round before",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--sample-batch-size", type=int, default=16)
    parser.add_argument("--dev-seed", type=int, default=3, help="eval.py seed that decides stopping and the model")
    parser.add_argument("--eval-per-family", type=int, default=25)
    parser.add_argument(
        "--eval-sets", type=int, nargs="*", default=[0, 1, 2], help="eval.py seeds reported at the end; none: a probe"
    )
    parser.add_argument(
        "--never-train-sets",
        type=int,
        nargs="*",
        default=[0, 1, 2, 7, 8, 9],
        help="eval.py seeds ever reported, kept out of training beside --eval-sets and --dev-seed",
    )
    parser.add_argument(
        "--never-train-dev-sets",
        type=int,
        nargs="*",
        default=[10, 11],
        help="eval.py --split dev seeds (the train-only families' own sets), kept out of training too",
    )
    parser.add_argument(
        "--gold-for-misses",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="imitation rounds answer a spec with no passing sample by its gold SVG",
    )
    parser.add_argument("--min-distinct", type=float, default=0.5, help="stop below this share of round 0's")
    parser.add_argument(
        "--resume", action="store_true", help="rerun the same command after an interruption: finished stages are kept"
    )
    parser.add_argument("--warmup-steps", type=int, default=0, help="SFT steps on gold SVGs before round 0; 0 = none")
    parser.add_argument(
        "--warmup-dir",
        type=Path,
        help="warm-up directory (default <out>/warmup); runs sharing one train it once when they pass --resume",
    )
    parser.add_argument(
        "--warmup-evals", type=int, nargs="*", default=[], help="earlier warm-up steps also saved and scored on dev"
    )
    parser.add_argument(
        "--anchors",
        type=Path,
        help="rows of the base model's own replies to general prompts, mixed into the warm-up beside the gold SVGs",
    )
    return parser


def reported_eval_index(args):
    """OverlapIndex of every set the run scores or keeps out of training: eval and never-train sets, dev seed, dev sets."""
    sets = sorted({*args.eval_sets, *args.never_train_sets, args.dev_seed})
    specs = [spec for n in sets for spec in eval_specs(n, args.eval_per_family)]
    return OverlapIndex(
        specs + [spec for n in args.never_train_dev_sets for spec in dev_specs(n, args.eval_per_family)]
    )


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.warmup_evals != sorted(set(args.warmup_evals)) or not all(
        0 < s < args.warmup_steps for s in args.warmup_evals
    ):
        raise ValueError(f"--warmup-evals {args.warmup_evals}: increasing steps below --warmup-steps are expected")
    if args.dev_seed in {*args.eval_sets, *args.never_train_sets}:
        raise ValueError(f"--dev-seed {args.dev_seed} is a reported eval set: choosing on it tunes on the test items")
    if not args.resume and (args.out / "rounds.jsonl").exists():
        raise ValueError(f"{args.out} holds a run: pass --resume to continue it, or give a new --out")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    families, roster = DRAWS[args.train_split].families, DRAWS[args.train_split].roster
    per_family = -(-round(args.steps_per_round * GROUPS_PER_STEP * args.oversample) // len(families))
    total = per_family * len(families)
    round_stride = (total if args.hard_mix else per_family) * len(roster)  # a hard-mixed family may take every spec
    if args.rounds * round_stride > WARMUP_SEED_OFFSET:
        raise ValueError(f"{args.rounds} rounds of {total} specs reach the warm-up seeds")
    train_dir = args.out / "train"
    log = args.out / "rounds.jsonl"
    log.write_text("")  # rebuilt in full: a resumed run recomputes every record from its stages' outputs
    eval_index = reported_eval_index(args)

    base_rows, seconds = evaluate(args, MODEL, args.dev_seed, args.out / "eval-base")
    print(f"base (dev): {json.dumps(eval_report(base_rows))}  eval {seconds:.0f} s", flush=True)  # noqa: T201
    policy, previous_rows, chosen = MODEL, base_rows, None
    if args.warmup_steps:
        warm = args.warmup_dir or args.out / "warmup"
        train, record = warm_up(args, eval_index, warm)
        curve, previous_rows = warmup_curve(args, train, base_rows, rng, warm)
        curve[-1].update(record, seconds={**record["seconds"], **curve[-1]["seconds"]})
        for point in curve:
            append_jsonl(log, point)
            print(f"warmup step {point['step']} (dev): {json.dumps(point)}", flush=True)  # noqa: T201
        chosen = ("warmup", train / f"checkpoint-{args.warmup_steps}")
        if args.rounds:
            policy = warm / "merged"
            cmd = [sys.executable, str(REPO / "scripts/after_training/merge_peft_adapters.py")]
            cmd += ["--adapter_dir", str(chosen[1]), "--output_dir", str(policy), "--base_revision", REVISION]
            cached_stage(args.resume, "merge", cmd, warm / "merge.log")
    adapter, steps_done, first_distinct, sampled = None, 0, None, None
    for r in range(args.rounds):
        start = time.time()
        here = args.out / f"round-{r}"
        here.mkdir(exist_ok=True)
        first_seed = args.seed * RUN_SEED_STRIDE + r * round_stride
        cmd = [sys.executable, str(HERE / "sample.py"), "--model", str(policy), "--split", args.train_split]
        cmd += ["--per-family", str(per_family), "--first-seed", str(first_seed), "--samples", str(args.samples)]
        counts = hard_mix_counts(sampled, total, families) if args.hard_mix and sampled else None
        if counts:
            cmd += ["--counts", ",".join(f"{family}={n}" for family, n in counts.items())]
        cmd += ["--batch-size", str(args.sample_batch_size), "--max-new-tokens", str(args.max_new_tokens)]
        cmd += ["--seed", str(args.seed * 1000 + r), "--out", str(here / "samples")]
        if adapter is not None:
            cmd += ["--adapter", str(adapter)]
        times = {"sample": cached_stage(args.resume, "sample", cmd, here / "sample.log")}
        sampled = read_jsonl(here / "samples" / "samples.jsonl")
        distinct = distinct_share(sampled)
        first_distinct = first_distinct or distinct
        train_rows, steps, fields = round_data(args.round_kind, sampled, args, rng, eval_index)
        record = {
            "round": r,
            "kind": args.round_kind,
            "family_counts": counts,
            **fields,
            "sampled_prompts": len(sampled),
            "eval_overlap_dropped": sum(eval_index.match(s) in ("exact", "near") for s in sampled),
            "varied_groups": sum(map(is_varied, sampled)),
            "varied_by_family": {f: sum(is_varied(s) for s in sampled if s["family"] == f) for f in families},
            "sample_reward": statistics.fmean(a["reward"] for s in sampled for a in s["completions"]),
            "distinct_share": distinct,
            **answer_sizes(sampled),
            "steps": steps,
        }
        if distinct < args.min_distinct * first_distinct or steps == 0:
            record["stopped"] = "diversity collapsed" if steps else "nothing to train"
            append_jsonl(log, record)
            print(f"round {r}: STOP, {record['stopped']}", flush=True)  # noqa: T201
            break
        data = here / "train.jsonl"
        data.write_text("".join(json.dumps(row) + "\n" for row in train_rows))
        config = here / "config.yaml"
        resume = adapter is not None
        write_round_config(config, args, data, train_dir, steps_done + steps, resume, policy, args.round_kind)
        script = "scripts/training/grpo/offline.py" if args.round_kind == "grpo" else "scripts/training/sft.py"
        cmd = [sys.executable, str(REPO / script), str(config)]
        times["train"] = cached_stage(args.resume, "train", cmd, here / "train.log")
        steps_done += steps
        adapter = train_dir / f"checkpoint-{steps_done}"
        if not (adapter / "adapter_config.json").is_file():
            raise RuntimeError(f"round {r} trained to step {steps_done} but {adapter} holds no adapter_config.json")
        rows, times["eval"] = evaluate(args, adapter, args.dev_seed, here / "eval")
        record.update(
            adapter=str(adapter),
            eval=eval_report(rows),
            vs_base=both_sides(base_rows, rows, rng),
            vs_previous=both_sides(previous_rows, rows, rng),
            seconds={**times, "round": time.time() - start},
        )
        append_jsonl(log, record)
        held = record["vs_previous"]["held_out"]
        keys = ("steps", "train_rows", "golds", "distinct_share", "median_tokens", "median_side", "eval", "vs_base")
        brief = {k: record[k] for k in keys if k in record}
        print(f"round {r} (dev): {json.dumps(brief)}", flush=True)  # noqa: T201
        print(f"round {r}: seconds {json.dumps(record['seconds'])}", flush=True)  # noqa: T201
        if held["reward"]["hi"] < 0 or held["pass"]["hi"] < 0:
            print(f"round {r}: STOP, dev held-out score fell, the previous model is reported: {held}", flush=True)  # noqa: T201
            break
        chosen, previous_rows = (f"round-{r}", adapter), rows
    if chosen is None or not args.eval_sets:
        print(f"no final eval: model {chosen}, eval sets {args.eval_sets}", flush=True)  # noqa: T201
        return
    record = final_eval(args, chosen, args.out / "final", rng)
    append_jsonl(log, record)
    print(f"final on eval sets {args.eval_sets}: {json.dumps(record)}", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
