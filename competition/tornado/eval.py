"""Score a model on TorNet: the probability it puts on `true` after `{"tornado":` for each sample's radar picture.

Run (Halo image, one GPU): python competition/tornado/eval.py --out <dir> [--adapter <LoRA dir>] [--limit N --seed S]
Scores the official test split (31,467 samples) unless --limit draws a seeded subset. The readout prompt is cut
before the answer token from the SFT row (--prompt-form training, where a tuned model was trained) or from the served
prompt (generation, a base model's own format). Writes
<out>/predictions.jsonl, which a rerun extends instead of redoing, and <out>/summary.json (metrics.summarize). Each
prediction also records `answer_mass`, the probability on `true` and `false` together: a low mass means the model
wanted to say something else, and its two-way probability says little.
"""

import argparse
import json
import logging
import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from metrics import summarize
from peft import PeftModel
from render import render_sample
from tornet import download, read_catalog, read_shard, shard_paths
from transformers import AutoModelForImageTextToText, AutoProcessor

from halo.model_loading.finalization import finalize_loaded_model

logger = logging.getLogger(__name__)

DEVICE = "cuda"
PROMPT_FORMS = ("training", "generation")
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
PROMPT = (
    "This picture shows a storm on weather radar at the lowest elevation scan, centred on the storm. Left: "
    "reflectivity in dBZ. Right: radial velocity in m/s, green toward the radar and red away; purple marks "
    "range-folded data. Grey is outside the scanned sector. Is a tornado on the ground in this storm at the time "
    'of the scan? Answer with JSON only: {"tornado": true} or {"tornado": false}.'
)


def readout_prefix(tokenizer, form: str) -> tuple[str, int, int]:
    """The prompt up to the answer token, and the ids of ` true` and ` false` that follow it. Form `training` is the
    whole row as Halo's SFT renders it (no generation prompt); `generation` is the template's generation prompt (for
    Gemma 4, an empty thought channel) followed by the answer, as the model is served.

    Raises when the two answers render differently before that token, or when the cut does not fall on a token
    boundary, since the prefix would then not be the row the model reads."""
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    answers = {flag: json.dumps({"tornado": flag}) for flag in (True, False)}
    if form == "training":
        rows = {
            flag: tokenizer.apply_chat_template([*user, {"role": "assistant", "content": answer}], tokenize=False)
            for flag, answer in answers.items()
        }
    else:
        prompt = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
        rows = {flag: prompt + answer for flag, answer in answers.items()}
    cut = rows[True].rindex(" true}")
    prefix = rows[True][:cut]
    if rows[False][:cut] != prefix:
        raise ValueError("the chat template renders the two answers differently before the answer token")
    ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    answer_ids = []
    for flag in (True, False):
        full = tokenizer(rows[flag], add_special_tokens=False)["input_ids"]
        if full[: len(ids)] != ids:
            raise ValueError("the answer token does not start at the prefix's end: the readout would be off-row")
        answer_ids.append(full[len(ids)])
    if answer_ids[0] == answer_ids[1]:
        raise ValueError("` true` and ` false` start with the same token")
    return prefix, answer_ids[0], answer_ids[1]


def select(catalog: dict[str, list], split: str, limit: int | None, seed: int) -> dict[tuple[int, int], set[str]]:
    """Filenames to score, grouped by data shard: the whole split, or `limit` of them drawn with `seed`."""
    names = sorted(f for f, p in zip(catalog["filename"], catalog["partition"], strict=True) if p == split)
    if limit is not None:
        names = sorted(random.Random(seed).sample(names, min(limit, len(names))))
    shard_of = {f: (y, s) for f, y, s in zip(catalog["filename"], catalog["year"], catalog["shard"], strict=True)}
    groups: dict[tuple[int, int], set[str]] = {}
    for name in names:
        groups.setdefault(shard_of[name], set()).add(name)
    return groups


class Scorer:
    """The model in bf16 on one GPU, optionally with a LoRA adapter, read at the answer token."""

    def __init__(self, model_id: str, revision: str | None, adapter: str | None, prompt_form: str):
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.processor.tokenizer.padding_side = "left"
        self.prefix, self.id_true, self.id_false = readout_prefix(self.processor.tokenizer, prompt_form)
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map=DEVICE
        )
        finalize_loaded_model(model)
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.eval()

    @torch.inference_mode()
    def score(self, pictures: list) -> list[tuple[float, float]]:
        """(p_tornado, answer_mass) per picture."""
        batch = self.processor(
            text=[self.prefix] * len(pictures),
            images=[[p] for p in pictures],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(DEVICE)
        logits = self.model(**batch, logits_to_keep=1).logits[:, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        p_true, p_false = logp[:, self.id_true].exp(), logp[:, self.id_false].exp()
        return list(zip((p_true / (p_true + p_false)).tolist(), (p_true + p_false).tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description="Score a model on TorNet tornado detection.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=None, help=f"default: {REVISION[:8]} for {MODEL}")
    parser.add_argument("--adapter", default=None, help="a LoRA adapter directory on top of --model")
    parser.add_argument(
        "--prompt-form",
        default="training",
        choices=PROMPT_FORMS,
        help="training: the SFT row's render; generation: the served prompt (a base model's own format)",
    )
    parser.add_argument("--split", default="test", choices=("test", "train"))
    parser.add_argument("--limit", type=int, default=None, help="score a seeded draw of this many samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8, help="processes drawing pictures")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    revision = args.revision or (REVISION if args.model == MODEL else None)

    args.out.mkdir(parents=True, exist_ok=True)
    pred_path = args.out / "predictions.jsonl"
    done = {json.loads(line)["filename"] for line in pred_path.open()} if pred_path.exists() else set()
    root = download(args.split)
    groups = select(read_catalog(root), args.split, args.limit, args.seed)
    total = sum(len(g) for g in groups.values())
    logger.info("%d samples to score, %d already scored", total, len(done))

    scorer = Scorer(args.model, revision, args.adapter, args.prompt_form)
    paths = shard_paths(root, args.split)
    start, scored = time.time(), 0
    # spawn: a forked child of a process holding a CUDA context can hang
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=spawn) as pool, pred_path.open("a") as out:
        for key in sorted(groups):
            wanted = groups[key] - done
            if not wanted:
                continue
            samples = list(read_shard(paths[key], wanted))
            if {s.filename for s in samples} != wanted:
                raise RuntimeError(f"shard {paths[key]} lacks {len(wanted - {s.filename for s in samples})} samples")
            pictures = list(pool.map(render_sample, samples, chunksize=8))
            for i in range(0, len(samples), args.batch_size):
                chunk = samples[i : i + args.batch_size]
                for s, (p, mass) in zip(chunk, scorer.score(pictures[i : i + args.batch_size]), strict=True):
                    out.write(
                        json.dumps(
                            {
                                "filename": s.filename,
                                "category": s.category,
                                "label": s.label,
                                "episode_id": s.episode_id,
                                "p_tornado": p,
                                "answer_mass": mass,
                            }
                        )
                        + "\n"
                    )
            out.flush()
            scored += len(samples)
            rate = scored / (time.time() - start)
            logger.info("%d/%d scored, %.1f samples/s", len(done) + scored, total, rate)

    rows = [json.loads(line) for line in pred_path.open()]
    names = set().union(*groups.values())
    rows = [r for r in rows if r["filename"] in names]
    summary = {
        "model": args.model,
        "prompt_form": args.prompt_form,
        "revision": revision,
        "adapter": args.adapter,
        "split": args.split,
        "limit": args.limit,
        "seed": args.seed,
        "mean_answer_mass": sum(r["answer_mass"] for r in rows) / len(rows),
        **summarize(rows, seed=args.seed),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    headline = {k: summary[k] for k in ("n", "counts", "all", "vs_warned", "vs_random", "mean_answer_mass")}
    logger.info("summary: %s", json.dumps(headline, indent=1))


if __name__ == "__main__":
    main()
