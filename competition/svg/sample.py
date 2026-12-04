"""Sample K answers per generated spec from a model (optionally with a LoRA adapter), score each, write them.

One JSON line per spec (its seed, family, prompt and every scored completion), plus a per-family summary:
one-sample reward and pass rate, best-of-K, gate failures, within-prompt reward spread and answer length.
Run: python competition/svg/sample.py --split eval --per-family 25 --samples 8 --out <dir>
"""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from generator import DRAWS, SPLITS, build_specs
from textgen import Chat, ChatGenerator
from verifier import score

MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
# The hub template with no render date, so a prompt reads the same on any day; training forces the same file.
CHAT_TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/ministral3/ministral3-fixed-date.jinja"


def score_answer(spec, text, finish, tokens):
    """One scored answer record: the text, how generation ended, and the verifier's reward, pass, gate and strays."""
    reward, details = score(spec, text, finish == "stop")
    return {
        "text": text,
        "finish": finish,
        "tokens": tokens,
        "reward": reward,
        "all_passed": bool(details.get("all_passed", False)),
        "gate": details["gate"],
        "strays": details.get("strays"),
        "gold_iou": details.get("gold_iou"),
    }


def scored_rows(specs, groups):
    keep = ("id", "split", "seed", "family", "held_out", "canvas", "prompt")
    return [
        {**{k: spec[k] for k in keep}, "completions": [score_answer(spec, c.text, c.finish, c.tokens) for c in group]}
        for spec, group in zip(specs, groups, strict=True)
    ]


def summarize(rows):
    """Per-family and overall statistics of scored rows."""
    by_family = {}
    for name in [*sorted({r["family"] for r in rows}), "ALL"]:
        mine = [r for r in rows if name in ("ALL", r["family"])]
        answers = [a for r in mine for a in r["completions"]]
        rewards = [[a["reward"] for a in r["completions"]] for r in mine]
        gates = Counter(a["gate"] for a in answers if a["gate"])
        ious = [a["gold_iou"] for a in answers if a["gold_iou"] is not None]
        by_family[name] = {
            "prompts": len(mine),
            "answers": len(answers),
            "reward_1": statistics.fmean(a["reward"] for a in answers),
            "pass_1": statistics.fmean(a["all_passed"] for a in answers),
            "reward_best": statistics.fmean(max(rs) for rs in rewards),
            "pass_best": statistics.fmean(any(a["all_passed"] for a in r["completions"]) for r in mine),
            "gate_share": sum(gates.values()) / len(answers),
            "top_gates": gates.most_common(3),
            "spread": statistics.fmean(statistics.pstdev(rs) for rs in rewards),
            "tied_groups": sum(len(set(rs)) == 1 for rs in rewards) / len(mine),
            "median_tokens": statistics.median(a["tokens"] for a in answers),
            "cap_share": statistics.fmean(a["finish"] == "length" for a in answers),
            "gold_iou": statistics.fmean(ious) if ious else None,
        }
    return by_family


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=None, help="hub revision of --model; the pinned one for the default")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory; off by default")
    parser.add_argument("--split", choices=SPLITS, default="eval")
    parser.add_argument("--families", default=None, help="comma list; default every family of the split")
    parser.add_argument("--per-family", type=int, default=25)
    parser.add_argument("--counts", default=None, help="family=n,... specs per family; replaces the two options above")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16, help="prompts per generate call; rows = this x samples")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    families = args.families.split(",") if args.families else DRAWS[args.split].families
    counts = dict.fromkeys(families, args.per_family)
    if args.counts:
        counts = {family: int(n) for family, n in (item.split("=") for item in args.counts.split(","))}
    specs = [spec for family, n in counts.items() for spec in build_specs(args.split, [family], n, args.first_seed)]
    start = time.time()
    generator = ChatGenerator(
        args.model,
        args.adapter,
        revision=args.revision or (REVISION if args.model == MODEL else None),
        chat_template=CHAT_TEMPLATE if args.model == MODEL else None,
    )
    loaded = time.time()
    chats = [Chat([{"role": "user", "content": spec["prompt"]}]) for spec in specs]
    groups = generator.generate(
        chats,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        temperature=args.temperature,
        num_samples=args.samples,
        seed=args.seed,
    )
    generated = time.time()
    rows = scored_rows(specs, groups)
    summary = summarize(rows)
    tokens = sum(a["tokens"] for r in rows for a in r["completions"])
    timing = {
        "load_s": loaded - start,
        "generate_s": generated - loaded,
        "score_s": time.time() - generated,
        "generated_tok_per_s": tokens / (generated - loaded),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "samples.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.out / "summary.json").write_text(
        json.dumps({"args": config, "timing": timing, "families": summary}, indent=1)
    )
    lines = [json.dumps(timing), "family        n   r@1   pass@1  r@best pass@best gate   spread tied  med_tok cap"]
    lines += [
        f"{name:12s} {s['prompts']:3d} {s['reward_1']:.3f} {s['pass_1']:.3f}  {s['reward_best']:.3f} "
        f"{s['pass_best']:.3f}    {s['gate_share']:.3f} {s['spread']:.3f}  {s['tied_groups']:.2f} "
        f"{s['median_tokens']:6.0f}  {s['cap_share']:.3f}"
        for name, s in summary.items()
    ]
    lines += [f"GATES {name} {s['top_gates']}" for name, s in summary.items()]
    print("\n".join(lines))  # noqa: T201


if __name__ == "__main__":
    main()
