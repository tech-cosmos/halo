"""Score a model on an assembly dev or eval set: greedy or k sampled answers, checked against the C reference.

One command gives base and trained numbers alike: pass rate per family (seen and held out), the share of answers
that do not assemble, answer size against gcc -O0 and -O2, seconds and peak GPU memory per item. Every prompt carries
one worked example; every item's gcc -O2 gold is checked first, so a broken task or checker fails before scoring.
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from checker import check, compile_reference, expected_output, verify_toolchain  # noqa: E402
from generator import (  # noqa: E402
    EVAL_SEED_STRIDE,
    FAMILIES,
    HELD_OUT_FAMILIES,
    SEEN_FAMILIES,
    build_item,
    eval_set,
    family_set,
    reserved_keys,
    template_holdout_set,
    train_items,
)
from textgen import Chat, ChatGenerator, Completion  # noqa: E402

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
CHAT_TEMPLATE = (
    Path(__file__).resolve().parents[2] / "jinja-templates/nemotron-h/nemotron-3.5-lightning-no-thinking.jinja"
)
FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
EXAMPLE_TRAIN_SEED = 99  # train seed of the prompt's worked example; no training run draws it
EXAMPLE_FAMILY = "reduce"
NAMED_TRAIN_SEED, NAMED_TRAIN_ROWS = 0, 9600  # the named run's draw (V2 seed 0); its ablations draw the same items
POST_HOC_FAMILIES = ("arith", "bits")  # the -O1 gold ablation's read


def extract_assembly(text):
    """Return the first closed fenced block of `text`, or None when the answer holds none."""
    match = FENCE.search(text)
    return match.group(1) if match else None


def gold_record(item, isolate=True):
    """Check the item's harness output against its Python model and its gcc -O2 gold against the checker.

    Raises when either disagrees: the item or the checker is broken, and no model number over it means anything.
    `isolate=False` runs the checker without bubblewrap (see `checker.check`).
    """
    expected = expected_output(item, isolate)
    if expected != item["expected"].encode():
        raise RuntimeError(f"{item['id']}: the C reference prints other lines than the generator's Python model")
    gold, o2 = compile_reference(item, "-O2")
    _, o0 = compile_reference(item, "-O0")
    verdict = check(item, gold, expected, isolate)
    if not verdict["passed"]:
        raise RuntimeError(f"{item['id']}: gcc -O2 gold fails the checker at {verdict['stage']}: {verdict['reason']}")
    return {"expected": expected, "gold": gold, "o2": o2, "o0": o0}


def worked_example(family=EXAMPLE_FAMILY, isolate=True):
    """Return a worked example: the first `family` train item of EXAMPLE_TRAIN_SEED and its checked gcc -O2 gold.

    Raises when the item shares a reference or stdin key with a dev or final item.
    """
    item = build_item("train", EXAMPLE_TRAIN_SEED * EVAL_SEED_STRIDE, family)
    if not reserved_keys().isdisjoint((item["key"], item["stdin_key"])):
        raise RuntimeError(f"worked example {item['id']} repeats a dev or final item: pick another EXAMPLE_TRAIN_SEED")
    return {**item, "gold": gold_record(item, isolate)["gold"]}


def worked_examples(shots, isolate=True):
    """Return `shots` worked examples of distinct seen families, EXAMPLE_FAMILY's first (the one-example prompt's)."""
    families = (EXAMPLE_FAMILY, *(f for f in SEEN_FAMILIES if f != EXAMPLE_FAMILY))
    if not 1 <= shots <= len(families):
        raise ValueError(f"shots must be 1 to {len(families)} (one worked example per seen family), got {shots}")
    return [worked_example(family, isolate) for family in families[:shots]]


def holdout_items(set_seed, per_family, isolate=True):
    """Template-holdout eval set `set_seed`: trained templates are the ablation draw's, held ones it never trained.

    No item repeats a key of that draw, of the full draw of its seed, of a dev or final set or of the worked example.
    """
    example = worked_example(isolate=isolate)
    reserved = reserved_keys() | {example["key"], example["stdin_key"]}
    full = train_items(NAMED_TRAIN_SEED, NAMED_TRAIN_ROWS, reserved)
    held = train_items(NAMED_TRAIN_SEED, NAMED_TRAIN_ROWS, reserved, hold_templates=True)
    trained = {key for item in full for key in (item["key"], item["stdin_key"])}
    return template_holdout_set(set_seed, per_family, held, reserved | trained)


def fresh_items(set_seed, per_family, families, isolate=True):
    """Post-hoc eval set `set_seed` of `families`: no key of the named draw, a dev or final set or the example."""
    example = worked_example(isolate=isolate)
    reserved = reserved_keys() | {example["key"], example["stdin_key"]}
    named = train_items(NAMED_TRAIN_SEED, NAMED_TRAIN_ROWS, reserved)
    trained = {key for item in named for key in (item["key"], item["stdin_key"])}
    return family_set(set_seed, per_family, families, reserved | trained)


def prompt_text(item, *examples):
    """The user turn for `item`: each worked example's C function and gold answer, then the item's own prompt."""
    head = "Example of a C function and a correct answer"
    if len(examples) > 1:
        head = "Examples of C functions and correct answers"
    shown = "".join(f"```c\n{e['source']}```\n\n```asm\n{e['gold']}```\n\n" for e in examples)
    return f"{head}:\n\n{shown}{item['prompt']}"


def score_row(item, completion, gold, isolate=True):
    """One scored answer: how generation ended, the checker's verdict and the answer's size against gcc."""
    answer = extract_assembly(completion.text)
    verdict = (
        check(item, answer, gold["expected"], isolate)
        if answer is not None
        else {"passed": False, "stage": "format", "reason": "no closed code block", "instructions": None}
    )
    return {
        "id": item["id"],
        "family": item["family"],
        "held_out": item["held_out"],
        **({"held_template": item["held_template"]} if "held_template" in item else {}),
        "finish": completion.finish,
        "tokens": completion.tokens,
        **verdict,
        "gcc_o0": gold["o0"],
        "gcc_o2": gold["o2"],
        "text": completion.text,
    }


def saved_completions(items, path):
    """The answers a scored-rows file holds for `items`, in their order; raises unless it holds exactly these items."""
    rows = {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}
    if sorted(rows) != sorted(item["id"] for item in items):
        raise ValueError(f"{path} scored other items than this set: rescore rows of the same set and size only")
    saved = [rows[item["id"]] for item in items]
    return [Completion(row["text"], row["finish"], row["tokens"]) for row in saved]


def _rate(rows, predicate):
    return round(sum(map(predicate, rows)) / len(rows), 3) if rows else None


def _template_groups(rows):
    if not any("held_template" in row for row in rows):
        return {}
    return {
        "held_template": [row for row in rows if row["held_template"]],
        "trained_template": [row for row in rows if not row["held_template"]],
    }


def _groups(rows):
    return {
        "all": rows,
        "seen": [row for row in rows if not row["held_out"]],
        "held": [row for row in rows if row["held_out"]],
        **_template_groups(rows),
        **{family: [row for row in rows if row["family"] == family] for family in FAMILIES},
    }


def summarize(rows):
    """Pass rate per family, seen and held out; stage shares; median size of passing answers against gcc."""
    passing = [row for row in rows if row["passed"]]
    return {
        "items": len(rows),
        "pass": {name: _rate(group, lambda row: row["passed"]) for name, group in _groups(rows).items()},
        "stages": dict(Counter(row["stage"] for row in rows).most_common()),
        "assemble_error_rate": _rate(rows, lambda row: row["stage"] == "assemble"),
        "no_block_rate": _rate(rows, lambda row: row["stage"] == "format"),
        "length_cut_rate": _rate(rows, lambda row: row["finish"] == "length"),
        "median_tokens": statistics.median(row["tokens"] for row in rows) if rows else None,
        "passing_size_vs_o0": _median_ratio(passing, "gcc_o0"),
        "passing_size_vs_o2": _median_ratio(passing, "gcc_o2"),
    }


def _median_ratio(rows, key):
    ratios = [row["instructions"] / row[key] for row in rows if row[key]]
    return round(statistics.median(ratios), 3) if ratios else None


def pass_at_k(rows):
    """Share of items with at least one passing answer among their sampled rows, per group as in `summarize`.

    Raises unless every item holds the same number of rows, since pass@k over uneven k means nothing.
    """
    items = {}
    for row in rows:
        items.setdefault(row["id"], []).append(row)
    if len({len(samples) for samples in items.values()}) > 1:
        raise ValueError("items hold different numbers of samples: pass@k needs the same k for every item")
    best = [{**samples[0], "passed": any(row["passed"] for row in samples)} for samples in items.values()]
    return {name: _rate(group, lambda row: row["passed"]) for name, group in _groups(best).items()}


def paired(before, after, resamples=2000, seed=0):
    """Pass change per item (after - before) over the items both hold, for all, seen, held out and template groups.

    Each group that holds a row gives its count, mean and 95% bootstrap interval over resampled items; raises when the
    sides' item ids differ, since a paired number over different items means nothing.
    """
    old = {row["id"]: row for row in before}
    if old.keys() != {row["id"] for row in after}:
        raise ValueError("the two sides scored different items: pair rows of the same set and size only")
    rng = random.Random(seed)
    result = {}
    groups = {
        "all": after,
        "seen": [row for row in after if not row["held_out"]],
        "held": [row for row in after if row["held_out"]],
        **_template_groups(after),
    }
    for name, rows in groups.items():
        if not rows:
            continue
        diffs = [int(row["passed"]) - int(old[row["id"]]["passed"]) for row in rows]
        means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
        result[name] = {
            "n": len(diffs),
            "mean": round(statistics.fmean(diffs), 3),
            "lo": round(means[resamples // 40], 3),
            "hi": round(means[-resamples // 40 - 1], 3),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", default=None)
    parser.add_argument(
        "--split",
        default="dev",
        choices=("dev", "eval", "holdout", "fresh"),
        help="holdout: template sets; fresh: post-hoc sets of --families",
    )
    parser.add_argument("--families", default=",".join(POST_HOC_FAMILIES), help="--split fresh: comma-separated")
    parser.add_argument("--set", type=int, default=3, help="dev set 3 decides; eval sets are read once, at the end")
    parser.add_argument("--per-family", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--examples", type=int, default=3, help="gold answers to print")
    parser.add_argument("--shots", type=int, default=1, help="worked examples in every prompt (the eval setting: 1)")
    parser.add_argument("--out", type=Path, required=True, help="JSON lines of scored answers")
    parser.add_argument("--gold-only", action="store_true", help="check the gold and stop, with no model")
    parser.add_argument("--against", type=Path, help="scored rows of another model on the same items: paired change")
    parser.add_argument("--rescore", type=Path, help="scored rows of these items: check their answers again, no model")
    parser.add_argument("--samples", type=int, default=1, help="answers per item; above 1 also reports pass@k")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 decodes greedily; --samples > 1 needs > 0")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument(
        "--unsafe-no-sandbox",
        action="store_true",
        help="check answers without bubblewrap: model output then runs with network and host files reachable",
    )
    args = parser.parse_args()
    if args.samples > 1 and (args.against or args.rescore):
        parser.error("--against and --rescore pair one answer per item: use them with --samples 1 only")

    isolate = not args.unsafe_no_sandbox
    print("toolchain", json.dumps({**verify_toolchain(), "isolate": isolate}), flush=True)  # noqa: T201
    if args.split == "holdout":
        items = holdout_items(args.set, args.per_family, isolate)
    elif args.split == "fresh":
        items = fresh_items(args.set, args.per_family, tuple(args.families.split(",")), isolate)
    else:
        items = eval_set(args.set, args.per_family, args.split)
    workers = os.cpu_count() or 1
    started = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        golds = list(pool.map(partial(gold_record, isolate=isolate), items))
    print(f"gold: {len(items)} items pass at gcc -O2 in {time.perf_counter() - started:.1f} s", flush=True)  # noqa: T201
    examples = worked_examples(args.shots, isolate)
    for example in examples:
        print(  # noqa: T201
            f"--- worked example {example['id']} ({example['family']}), in every prompt:\n{example['gold']}",
            flush=True,
        )
    for item, gold in list(zip(items, golds, strict=True))[: args.examples]:
        print(f"--- gold {item['id']} ({item['family']}, {gold['o2']} instructions at -O2, {gold['o0']} at -O0)")  # noqa: T201
        print(item["prompt"], "\n", gold["gold"], sep="", flush=True)  # noqa: T201
    if args.gold_only:
        return

    revision = REVISION if args.model == MODEL else None
    template = CHAT_TEMPLATE if args.model == MODEL else None
    started = time.perf_counter()
    if args.rescore:
        completions = saved_completions(items, args.rescore)
        loaded = generated = time.perf_counter()
    else:
        generator = ChatGenerator(args.model, args.adapter, revision=revision, chat_template=template)
        loaded = time.perf_counter()
        chats = [Chat([{"role": "user", "content": prompt_text(item, *examples)}]) for item in items]
        per_item = generator.generate(
            chats,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            temperature=args.temperature,
            top_p=args.top_p,
            num_samples=args.samples,
            seed=args.sample_seed,
        )
        completions = [c for samples in per_item for c in samples]
        generated = time.perf_counter()
    k = args.samples
    answered = [item for item in items for _ in range(k)]
    answered_golds = [gold for gold in golds for _ in range(k)]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(partial(score_row, isolate=isolate), answered, completions, answered_golds))
    if k > 1:
        rows = [{**row, "sample": n % k} for n, row in enumerate(rows)]
    scored = time.perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = summarize(rows)
    tokens = sum(row["tokens"] for row in rows)
    summary["speed"] = {"check_cpu_s_per_item": round((scored - generated) / len(rows) * workers, 2)}
    if not args.rescore:
        summary["speed"] |= {
            "load_s": round(loaded - started, 1),
            "generate_s_per_item": round((generated - loaded) / len(rows), 2),
            "generate_tok_per_s": round(tokens / (generated - loaded), 1),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        }
    summary["run"] = {
        "model": f"{args.model}@{revision}", "adapter": args.adapter, "split": args.split, "set": args.set,
        "per_family": args.per_family, "held_out": list(HELD_OUT_FAMILIES), "max_new_tokens": args.max_new_tokens,
        "example": examples[0]["id"], "shots": args.shots, "rescored": str(args.rescore) if args.rescore else None,
        "samples": k, "temperature": args.temperature, "top_p": args.top_p, "sample_seed": args.sample_seed,
    }  # fmt: skip
    if k > 1:
        summary[f"pass_at_{k}"] = pass_at_k(rows)
    print("SUMMARY", json.dumps(summary), flush=True)  # noqa: T201
    if args.against:
        before = [json.loads(line) for line in args.against.read_text().splitlines()]
        print("PAIRED", json.dumps({"against": str(args.against), **paired(before, rows)}), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
