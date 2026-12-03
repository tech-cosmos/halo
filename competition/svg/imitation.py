"""Self-imitation on the SVG task: read a model's own scored samples (sample.py's samples.jsonl) back.

`report` says whether the reward already ranks a passing answer on top of its group, and whether a pass
bonus would. `build` writes SFT rows of the train specs' own passing answers (gold SVGs for specs with none),
family-balanced. Both read every answer as the current verifier scores it (rescore.py).
Run: python competition/svg/imitation.py report <samples.jsonl> | build <samples.jsonl> --out <train.jsonl>
"""

import argparse
import json
from collections import Counter

from generator import TRAIN_SPLITS, build_spec, eval_specs
from overlap import OverlapIndex
from rescore import rescore_rows


def load_rows(path):
    """Return (rows, rescore counts): sample.py rows with every answer scored again by the current verifier.

    An answer passes (`all_passed`) only when it stopped on its own and meets every constraint with no stray shape.
    """
    with open(path) as f:
        return rescore_rows([json.loads(line) for line in f if line.strip()])


def pass_on_top(answers, bonus):
    """Whether every answer holding the group's top reward passes; the reward is `bonus * pass + (1 - bonus) * r`."""
    rewards = [bonus * a["all_passed"] + (1 - bonus) * a["reward"] for a in answers]
    top = max(rewards)
    return all(a["all_passed"] for a, r in zip(answers, rewards, strict=True) if r == top)


def family_report(rows, bonuses=(0.0, 0.5)):
    """Per family and ALL: group counts, and per bonus the share of ranked groups whose top answer is a pass.

    A ranked group holds a pass and a failure, so its rewards differ and its top answer is not a pass by default.
    """
    report = {}
    for name in [*sorted({row["family"] for row in rows}), "ALL"]:
        mine = [row["completions"] for row in rows if name in ("ALL", row["family"])]
        ranked = [a for a in mine if any(x["all_passed"] for x in a) and not all(x["all_passed"] for x in a)]
        report[name] = {
            "groups": len(mine),
            "with_pass": sum(any(x["all_passed"] for x in a) for a in mine),
            "all_pass": sum(all(x["all_passed"] for x in a) for a in mine),
            "tied": sum(len({x["reward"] for x in a}) == 1 for a in mine),
            "ranked": len(ranked),
            "top_is_pass": {
                b: sum(pass_on_top(a, b) for a in ranked) / len(ranked) if ranked else None for b in bonuses
            },
        }
    return report


def imitation_rows(rows, per_spec=2, gold_for_misses=True, family_cap=None):
    """Return (SFT rows, per-family counts): up to `per_spec` distinct passing answers per spec, shortest first, else
    the gold SVG; each family keeps at most `family_cap` rows (default: the smallest family's count).

    Every spec's first row comes before any second row, so a cap drops second answers before it drops a spec.
    """
    ranked = {}
    counts = {}
    for row in rows:
        family = row["family"]
        seen = counts.setdefault(family, Counter(specs=0, passing_specs=0, answers=0, golds=0))
        seen["specs"] += 1
        passing = sorted(
            {a["text"]: a for a in row["completions"] if a["all_passed"]}.values(),
            key=lambda a: (a["tokens"], a["text"]),
        )
        texts = [a["text"] for a in passing[:per_spec]]
        seen["passing_specs"] += bool(texts)
        seen["answers"] += len(texts)
        if not texts and gold_for_misses:
            texts = [build_spec(row["split"], row["seed"], family)["gold_svg"]]
            seen["golds"] += 1
        for rank, text in enumerate(texts):
            ranked.setdefault(family, []).append((rank, row["prompt"], text))
    sizes = {family: len(rows) for family, rows in ranked.items()}
    cap = min(sizes.values(), default=0) if family_cap is None else family_cap
    out = []
    for family, items in ranked.items():
        kept = sorted(items, key=lambda item: item[0])[:cap]  # stable: spec order within a rank
        counts[family].update(rows=len(kept), capped=len(items) - len(kept))
        out += [
            {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]}
            for _, prompt, text in kept
        ]
    return out, counts


def _report(args):
    rows, rescored = load_rows(args.samples)
    report = family_report(rows)
    print(f"rescored: {json.dumps(rescored)}")  # noqa: T201
    print("family        groups with_pass all_pass tied ranked top=pass(r) top=pass(.5p+.5r)")  # noqa: T201
    for name, r in report.items():
        tops = " ".join(f"{v:.3f}" if v is not None else "  -  " for v in r["top_is_pass"].values())
        print(  # noqa: T201
            f"{name:12s} {r['groups']:6d} {r['with_pass']:9d} {r['all_pass']:8d} {r['tied']:4d} {r['ranked']:6d} {tops}"
        )
    share = report["ALL"]["top_is_pass"][0.0]
    if share is not None:
        verdict = "dead: the reward already" if share >= args.mark else "a candidate: the reward does not"
        print(f"pass bonus {verdict} put a pass on top in >= {args.mark} of ranked groups ({share:.3f})")  # noqa: T201


def _build(args):
    rows, _ = load_rows(args.samples)
    splits = {row["split"] for row in rows}
    if not splits <= set(TRAIN_SPLITS):
        raise ValueError(
            f"{args.samples} holds {sorted(splits)} specs: self-imitation rows come from train specs only"
        )
    eval_index = OverlapIndex([s for n in args.eval_sets for s in eval_specs(n, args.eval_per_family)])
    kept = [row for row in rows if eval_index.match(row) not in ("exact", "near")]
    out, counts = imitation_rows(kept, args.per_spec, args.gold_for_misses, args.family_cap)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in out)
    print(f"{len(rows) - len(kept)} specs dropped as eval overlap; {len(out)} rows -> {args.out}")  # noqa: T201
    print("family        specs passing answers golds capped rows")  # noqa: T201
    for family, c in sorted(counts.items()):
        print(  # noqa: T201
            f"{family:12s} {c['specs']:6d} {c['passing_specs']:7d} {c['answers']:7d} {c['golds']:5d} "
            f"{c['capped']:6d} {c['rows']:4d}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="rank check of the reward and of a pass bonus")
    report.add_argument("samples")
    report.add_argument("--mark", type=float, default=0.9, help="top-is-pass share at which a pass bonus is dead")
    build = commands.add_parser("build", help="write the SFT rows of a self-imitation round")
    build.add_argument("samples")
    build.add_argument("--out", required=True)
    build.add_argument("--per-spec", type=int, default=2, help="distinct passing answers kept per spec")
    build.add_argument("--gold-for-misses", action=argparse.BooleanOptionalAction, default=True)
    build.add_argument("--family-cap", type=int, default=None, help="rows per family; default the smallest family's")
    build.add_argument("--eval-sets", type=int, nargs="+", default=[0, 1, 2, 3], help="eval.py seeds never trained on")
    build.add_argument("--eval-per-family", type=int, default=25)
    args = parser.parse_args(argv)
    {"report": _report, "build": _build}[args.command](args)


if __name__ == "__main__":
    main()
