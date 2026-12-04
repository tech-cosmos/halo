"""General-capability guard for an SVG adapter: math, knowledge, instruction following and tool use, base vs adapter.

    python competition/svg/general_check.py run --adapter <dir> --out <dir>
    python competition/svg/general_check.py compare <base.json> <adapter.json>

`run` scores the base and, given an adapter, the adapter on the same fixed items in one process (greedy decoding),
writes one JSON per side and prints the paired comparison. An area whose 95% bootstrap interval of the paired
difference lies wholly below zero is a DROP, and the command then exits 1. "worst" is the interval's low end, the
largest drop the run cannot exclude; an area where it passes -RESOLUTION without a DROP is "unresolved".
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from general_tasks import AREA_SIZES, MAX_NEW_TOKENS, SOURCES, build_items, score
from sample import CHAT_TEMPLATE, MODEL, REVISION
from textgen import ChatGenerator

BOOTSTRAP_RESAMPLES = 4000
# The drop (in score share) the guard is sized to rule out.
RESOLUTION = 0.03


def _score_side(generator: ChatGenerator, items: list, batch_size: int, label: str) -> dict:
    started = time.monotonic()
    records = []
    for area in dict.fromkeys(item.area for item in items):
        area_started = time.monotonic()
        area_items = [item for item in items if item.area == area]
        # Tool-call markers can be special tokens (Mistral's), so the tools area reads its replies with them kept.
        completions = generator.generate(
            [item.chat for item in area_items],
            max_new_tokens=MAX_NEW_TOKENS[area],
            batch_size=batch_size,
            skip_special_tokens=area != "tools",
        )
        for item, (completion,) in zip(area_items, completions, strict=True):
            records.append(
                {
                    "id": item.item_id,
                    "area": area,
                    "score": score(item, completion.text, completion.finish == "stop"),
                    "finish": completion.finish,
                    "tokens": completion.tokens,
                    "text": completion.text,
                }
            )
        now = time.monotonic()
        sys.stdout.write(
            f"[{label}] {area}: {len(area_items)} items, {now - area_started:.0f} s (side total {now - started:.0f} s)\n"
        )
        sys.stdout.flush()
    return {"seconds": round(time.monotonic() - started, 1), "items": records}


def _interval(diffs: list[float]) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(BOOTSTRAP_RESAMPLES))
    return means[int(0.025 * BOOTSTRAP_RESAMPLES)], means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]


def compare(base: dict, ours: dict) -> bool:
    """Print the paired per-area table; return True when some area drops outside its interval.

    flips counts the items whose score differs between the two sides: they alone set the interval's width.
    """
    base_scores = {r["id"]: r for r in base["items"]}
    ours_scores = {r["id"]: r for r in ours["items"]}
    if base_scores.keys() != ours_scores.keys():
        raise ValueError("the two results hold different items: score both sides on the same set")
    sys.stdout.write(
        f"{'area':<13}{'n':>5}{'flips':>7}{'base':>8}{'ours':>8}{'diff':>8}{'95% CI':>18}{'worst':>8}  "
        f"{'verdict':<14}{'cut base/ours':>14}\n"
    )
    dropped = False
    for area in dict.fromkeys(r["area"] for r in base["items"]):
        ids = [i for i, r in base_scores.items() if r["area"] == area]
        b = [base_scores[i]["score"] for i in ids]
        o = [ours_scores[i]["score"] for i in ids]
        diffs = [y - x for x, y in zip(b, o, strict=True)]
        low, high = _interval(diffs)
        verdict = "DROP" if high < 0 else "gain" if low > 0 else "unresolved" if low < -RESOLUTION else "within noise"
        dropped |= high < 0
        cut = [sum(s[i]["finish"] == "length" for i in ids) for s in (base_scores, ours_scores)]
        sys.stdout.write(
            f"{area:<13}{len(ids):>5}{sum(d != 0 for d in diffs):>7}{sum(b) / len(b):>8.3f}{sum(o) / len(o):>8.3f}"
            f"{sum(diffs) / len(diffs):>+8.3f}{f'[{low:+.3f}, {high:+.3f}]':>18}{min(low, 0.0):>+8.3f}  "
            f"{verdict:<14}{cut[0]:>7}/{cut[1]}\n"
        )
    return dropped


def _run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = build_items(args.areas, args.limit)
    revision = args.revision or (REVISION if args.model == MODEL else None)
    chat_template = CHAT_TEMPLATE if args.model == MODEL else None
    generator = ChatGenerator(args.model, args.adapter, revision=revision, chat_template=chat_template)
    template_sha = hashlib.sha256(chat_template.read_bytes()).hexdigest() if chat_template is not None else None
    header = {
        "model": args.model,
        "revision": revision,
        "chat_template_sha256": template_sha,
        "sources": SOURCES,
        "limit": args.limit,
    }
    sys.stdout.write(f"model {args.model} revision {revision} chat template sha256 {template_sha}\n")
    with generator.base_only():
        base = header | {"adapter": None} | _score_side(generator, items, args.batch_size, "base")
    (out / "base.json").write_text(json.dumps(base, indent=1))
    if args.adapter is None:
        compare(base, base)
        return 0
    ours = header | {"adapter": args.adapter} | _score_side(generator, items, args.batch_size, "adapter")
    (out / "adapter.json").write_text(json.dumps(ours, indent=1))
    return int(compare(base, ours))


def _compare_files(args: argparse.Namespace) -> int:
    return int(compare(json.loads(Path(args.base).read_text()), json.loads(Path(args.ours).read_text())))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="score the base (and an adapter) on the fixed set")
    run.add_argument("--model", default=MODEL)
    run.add_argument("--revision", help="hub revision of --model; defaults to the pin of the training config")
    run.add_argument("--adapter", help="PEFT adapter directory; without it only the base is scored")
    run.add_argument("--out", required=True, help="directory for base.json and adapter.json")
    run.add_argument("--areas", nargs="+", default=list(AREA_SIZES), choices=list(AREA_SIZES))
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--limit", type=int, help="first N items per area, for a smoke run")
    run.set_defaults(handler=_run)
    paired = commands.add_parser("compare", help="paired table of two result files")
    paired.add_argument("base")
    paired.add_argument("ours")
    paired.set_defaults(handler=_compare_files)
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
