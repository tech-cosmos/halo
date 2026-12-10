"""Score a model on the training draw's validation slice: the pictures `train_draw.py rows` rendered, read in the
training form as eval.py reads the test split. Writes <out>/predictions.jsonl and <out>/summary.json.
    python competition/tornado/val_score.py <draw dir> --out <dir> [--adapter <LoRA dir>]
"""

import argparse
import json
import logging
from pathlib import Path

from eval import MODEL, REVISION, Scorer
from metrics import summarize
from PIL import Image

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Score a model on the tornado training draw's validation slice.")
    parser.add_argument("draw", type=Path, help="the directory train_draw.py rows wrote")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", default=None, help="a LoRA adapter directory on top of the base model")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    index = [json.loads(line) for line in (args.draw / "val-index.jsonl").open()]
    paths = [json.loads(line)["messages"][0]["content"][0]["path"] for line in (args.draw / "val.jsonl").open()]
    scorer = Scorer(MODEL, REVISION, args.adapter, "training")
    rows = []
    for i in range(0, len(index), args.batch_size):
        pictures = [Image.open(p).convert("RGB") for p in paths[i : i + args.batch_size]]
        for meta, (p, mass) in zip(index[i : i + args.batch_size], scorer.score(pictures), strict=True):
            rows.append({**meta, "p_tornado": p, "answer_mass": mass})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {
        "adapter": args.adapter,
        "mean_answer_mass": sum(r["answer_mass"] for r in rows) / len(rows),
        **summarize(rows),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    logger.info("summary: %s", json.dumps({k: summary[k] for k in ("n", "counts", "all", "mean_answer_mass")}))


if __name__ == "__main__":
    main()
