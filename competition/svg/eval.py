"""Score a model on the SVG layout task: one greedy answer per eval spec, verified, summarized per family.

Run: python competition/svg/eval.py --model <hub id, or a LoRA adapter directory> --seed N
Each seed fixes a different set of eval-split specs (every family, held-out ones included); `--split dev` scores the
train-only families' own dev sets instead, which no reported number includes. Writes nothing
unless --out is given; prints the pass rate (every constraint met and no stray shape: the headline, since a right
inventory with no layout still earns about 0.6 mean reward), mean reward, the share of answers with text outside the
SVG (allowed, not rewarded), the count of answers the verifier itself failed on (must be 0) and the per-family table.
With VLLM_SERVER_URL set, the answers come from that vLLM server (`--served-name`, default `--model`) instead of a
model loaded here; the reported numbers were generated here.
"""

import argparse
import json
import os
import statistics
from pathlib import Path

from endpoint import ServerGenerator
from generator import dev_specs, eval_specs
from sample import CHAT_TEMPLATE, MODEL, REVISION, scored_rows, summarize
from svg_subset import parse_answer
from textgen import Chat, ChatGenerator
from transformers import AutoTokenizer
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
    parser.add_argument("--revision", default=None, help="hub revision; the pinned one for the default model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("eval", "dev"), default="eval", help="dev: the train-only families")
    parser.add_argument("--per-family", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--served-name", default=None, help="with VLLM_SERVER_URL: the served model (default --model)")
    parser.add_argument("--out", type=Path, default=None, help="directory for per-answer rows and the summary")
    args = parser.parse_args()
    base, adapter = resolve_model(args.model)
    specs = (eval_specs if args.split == "eval" else dev_specs)(args.seed, args.per_family)
    revision = args.revision or (REVISION if base == MODEL else None)
    template = CHAT_TEMPLATE if base == MODEL else None
    server = os.environ.get("VLLM_SERVER_URL")
    if server:
        tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
        if template is not None:
            tokenizer.chat_template = template.read_text()
        generator = ServerGenerator(server, args.served_name or args.model, tokenizer)
    else:
        generator = ChatGenerator(base, adapter, revision=revision, chat_template=template)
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
    chatty = statistics.fmean(
        parse_answer(r["completions"][0]["text"], r["canvas"]).extra_text_chars > 0 for r in rows
    )

    report = [
        f"model {base}@{revision} adapter {adapter} {args.split} seed {args.seed} specs {len(rows)}"
        + (f" server {server} served {generator.model}" if server else ""),
        f"pass_rate {families['ALL']['pass_1']:.4f} mean_reward {statistics.fmean(rewards):.4f} "
        f"extra_text_share {chatty:.4f} verifier_faults {faults}",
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
            "extra_text_share": chatty,
            "families": families,
            "splits": splits,
        }
        (args.out / "eval_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
