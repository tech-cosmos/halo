"""Write an assembly SFT run: distinct train items of one seed with gcc gold answers (default -O2), and its config.

The rows carry base.py's eval prompt, worked example included, so training and scoring see the same user turn. No row
shares a reference or stdin key with a dev or final item or the worked example. One pass over the rows; the config is
examples/sft/nemotron_h/nemotron-3.5-lightning-asm-lora.yaml with the data, output, steps and seed filled in.
Run: python competition/asm/sft.py --out <dir> --seed 0, then python scripts/training/sft.py <dir>/config.yaml
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))

from base import EXAMPLE_TRAIN_SEED, prompt_text, worked_example  # noqa: E402
from checker import compile_reference  # noqa: E402
from generator import reserved_keys, train_items  # noqa: E402

CONFIG = Path(__file__).resolve().parents[2] / "examples/sft/nemotron_h/nemotron-3.5-lightning-asm-lora.yaml"


def answer(gold):
    """The assistant turn: the gold assembly in the one code block the eval prompt asks for."""
    return f"```asm\n{gold}```"


def train_rows(seed, count, example, hold_templates=False, opt="-O2"):
    """Return `count` chat rows of distinct train items of `seed`, kept apart from dev and final sets and `example`.

    `hold_templates` draws the template-holdout ablation: no item of a held template (generator.is_held_template).
    `opt` is the gcc level of the answers only; the items and the prompt, worked example included, stay the same.
    """
    if seed == EXAMPLE_TRAIN_SEED:
        raise ValueError(f"train seed {seed} holds the prompt's worked example; train on another seed")
    items = train_items(seed, count, reserved_keys() | {example["key"], example["stdin_key"]}, hold_templates)
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        golds = list(pool.map(lambda item: compile_reference(item, opt)[0], items))
    return [
        {
            "messages": [
                {"role": "user", "content": prompt_text(item, example)},
                {"role": "assistant", "content": answer(gold)},
            ]
        }
        for item, gold in zip(items, golds, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", type=int, default=9600, help="distinct train items, one optimizer step per 16")
    parser.add_argument("--hold-templates", action="store_true", help="draw no item of a held template")
    parser.add_argument("--gold-opt", default="O2", choices=("O1", "O2"), help="gcc level of the gold answers")
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG.read_text())
    rows_per_step = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    if args.rows % rows_per_step:
        raise ValueError(f"--rows {args.rows} is not a multiple of the {rows_per_step} rows of one optimizer step")
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.out / "train.jsonl"
    rows = train_rows(args.seed, args.rows, worked_example(), args.hold_templates, f"-{args.gold_opt}")
    text = "".join(json.dumps(row) + "\n" for row in rows)
    data.write_text(text)
    config.update(
        dataset=[str(data)],
        output_dir=str(args.out / "train"),
        max_steps=args.rows // rows_per_step,
        seed=args.seed,
        data_seed=args.seed,
    )
    (args.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    digest = hashlib.sha256(text.encode()).hexdigest()
    held = ", templates held" if args.hold_templates else ""
    held += f", gold -{args.gold_opt}" if args.gold_opt != "O2" else ""
    steps = config["max_steps"]
    print(f"train.jsonl: {args.rows} rows, seed {args.seed}{held}, sha256 {digest}; {steps} steps")  # noqa: T201


if __name__ == "__main__":
    main()
