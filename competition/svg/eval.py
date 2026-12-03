"""Score a model on the SVG layout task: one greedy answer per eval spec, verified, summarized per family.

Run: python competition/svg/eval.py --model <hub id, or a LoRA adapter directory> --seed N
Each seed fixes a different set of eval-split specs (every family, held-out ones included). Writes nothing
unless --out is given; prints mean reward, pass rate (every constraint met), the count of answers the
verifier itself failed on (must be 0) and the per-family table.
"""

import argparse
import json
import statistics
from pathlib import Path

from generator import eval_specs
from sample import MODEL, REVISION, scored_rows, summarize
from textgen import Chat, ChatGenerator
from verifier import is_fault

def resolve_model(model):
    """Return (base model id, adapter directory or None) for a hub id or a local PEFT adapter directory."""
    config = Path(model) / "adapter_config.json"
    if not config.is_file():
        return model, None
    base = json.loads(config.read_text()).get("base_model_name_or_path")
    if not base:
        raise ValueError(f"{config} names no base_model_name_or_path: pass the base model and adapter explicitly")
    return base, model


def _line(name, s):
    iou = "n/a" if s["gold_iou"] is None else f"{s['gold_iou']:.3f}"
    return f"{name:12s} {s['prompts']:4d}  {s['reward_1']:.3f}  {s['pass_1']:.3f}  {s['gate_share']:.3f}  {iou}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL, help="hub id, or a LoRA adapter directory (its base is read)")
    parser.add_argument("--revision", default=None, help=f"hub revision of the base; {MODEL} defaults to the pinned one")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-family", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=None, help="directory for per-answer rows and the summary")
    args = parser.parse_args()
    base, adapter = resolve_model(args.model)
    specs = eval_specs(args.seed, args.per_family)
    revision = args.revision or (REVISION if base == MODEL else None)
    generator = ChatGenerator(base, adapter, revision=revision)
    chats = [Chat([{"role": "user", "content": spec["prompt"]}]) for spec in specs]
    groups = generator.generate(chats, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    rows = scored_rows(specs, groups)
    families = summarize(rows)
    splits = {
        name: summarize([r for r in rows if r["held_out"] == flag])["ALL"]
        for name, flag in (("seen", False), ("held_out", True))
    }
    rewards = [r["completions"][0]["reward"] for r in rows]
    faults = sum(is_fault(r["completions"][0]) for r in rows)

    report = [
        f"model {base}@{revision} adapter {adapter} seed {args.seed} specs {len(rows)}",
        f"mean_reward {statistics.fmean(rewards):.4f} pass_rate {families['ALL']['pass_1']:.4f} "
        f"verifier_faults {faults}",
        "family       n     reward pass   gate   gold_iou(not rewarded)",
        *(_line(name, s) for name, s in families.items()),
        *(_line(name, s) for name, s in splits.items()),
    ]
    print("\n".join(report))  # noqa: T201
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "eval_rows.jsonl", "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        summary = {
            "args": {k: str(v) for k, v in vars(args).items()},
            "verifier_faults": faults,
            "families": families,
            "splits": splits,
        }
        (args.out / "eval_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
