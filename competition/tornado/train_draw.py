"""The tornado entry's training draw: TorNet TRAIN samples only, balanced TOR / WRN / NUL, with a validation slice
held out by storm episode, rendered as Halo SFT rows in the training form that eval.py reads.
    python competition/tornado/train_draw.py plan <out> [--per-category N | TOR=N,WRN=N,NUL=N] [--val N] [--seed S]
    python competition/tornado/train_draw.py rows <out> [--workers W]   (renders <out>/plan.json's samples, writes
                                                                        <out>/config.yaml from sft-lora.yaml)
"""

import argparse
import hashlib
import json
import logging
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from eval import PROMPT
from render import render_sample
from tornet import REVISION, download, read_catalog, read_shard, shard_paths

logger = logging.getLogger(__name__)

CATEGORIES = ("TOR", "WRN", "NUL")
RECIPE = Path(__file__).with_name("sft-lora.yaml")
VAL_MODULUS = 20  # an episode whose stable hash is 0 modulo this holds validation samples only


def is_val_episode(episode_id: int) -> bool:
    """Stable across processes and Python versions, unlike hash()."""
    return int(hashlib.sha256(str(episode_id).encode()).hexdigest(), 16) % VAL_MODULUS == 0


def category_sizes(text: str) -> dict[str, int]:
    """`N` for N of every category, or `TOR=N,WRN=N,NUL=N` for a size per category."""
    if "=" not in text:
        return dict.fromkeys(CATEGORIES, int(text))
    sizes = {name: int(n) for name, n in (part.split("=") for part in text.split(","))}
    if sorted(sizes) != sorted(CATEGORIES):
        raise ValueError(f"--per-category names {sorted(sizes)}, it must name each of {list(CATEGORIES)} once")
    return sizes


def plan(catalog: dict[str, list], per_category: int | dict[str, int], val_size: int, seed: int) -> dict:
    """Train and validation filenames: `per_category` train samples of each category (one size for all, or one per
    category) and about `val_size / 3` validation samples of each, drawn from the train partition with every storm
    episode that also appears in the test partition left out."""
    rows = list(
        zip(catalog["filename"], catalog["partition"], catalog["category"], catalog["episode_id"], strict=True)
    )
    test_episodes = {e for _, p, _, e in rows if p == "test"}
    pools: dict[str, dict[str, list[str]]] = {"train": {c: [] for c in CATEGORIES}, "val": {c: [] for c in CATEGORIES}}
    for name, partition, category, episode in rows:
        if partition == "train" and episode not in test_episodes:
            pools["val" if is_val_episode(episode) else "train"][category].append(name)
    train_sizes = per_category if isinstance(per_category, dict) else dict.fromkeys(CATEGORIES, per_category)
    sizes = {"train": train_sizes}
    sizes["val"] = {
        c: val_size // len(CATEGORIES) + (k < val_size % len(CATEGORIES)) for k, c in enumerate(CATEGORIES)
    }
    out: dict = {"mirror_revision": REVISION, "seed": seed, "val_modulus": VAL_MODULUS}
    out["excluded_test_episodes"] = len(test_episodes & {e for _, p, _, e in rows if p == "train"})
    for split, by_category in pools.items():
        drawn = []
        for category, names in by_category.items():
            want = sizes[split][category]
            if want > len(names):
                raise ValueError(f"{split} {category}: {want} wanted, the pool holds {len(names)}")
            order = sorted(names)
            random.Random(f"{seed}-{split}-{category}").shuffle(order)
            drawn += order[:want]  # a smaller draw is a prefix of a larger one
        out[split] = sorted(drawn)
        out[f"{split}_pool"] = {c: len(n) for c, n in by_category.items()}
    return out


def sft_row(image_path: str, label: int) -> dict:
    """The conversation eval.py's training form renders: the picture and PROMPT, then the JSON answer. The answer is a
    text part, not a string, so the JSON reader finds one type in the content column; Halo renders both alike."""
    user = {"role": "user", "content": [{"type": "image", "path": image_path}, {"type": "text", "text": PROMPT}]}
    answer = [{"type": "text", "text": json.dumps({"tornado": bool(label)})}]
    return {"messages": [user, {"role": "assistant", "content": answer}]}


def run_config(recipe: dict, out: Path, rows: int) -> dict:
    """The recipe with this draw's dataset, output directory and steps: one epoch of `rows`."""
    rows_per_step = recipe["per_device_train_batch_size"] * recipe["gradient_accumulation_steps"]
    if rows % rows_per_step:
        raise ValueError(f"{rows} train rows are not a multiple of the {rows_per_step} rows of one optimizer step")
    steps = rows // rows_per_step
    return {**recipe, "dataset": [str(out / "train.jsonl")], "output_dir": str(out / "train"), "max_steps": steps}


def _render_to(job: tuple) -> None:
    sample, path = job
    render_sample(sample).save(path, format="PNG")


def write_rows(out: Path, workers: int) -> None:
    """<out>/<split>.jsonl (SFT rows) and <out>/<split>-index.jsonl (each row's sample), pictures under <out>/images;
    a rerun renders only the pictures still missing."""
    drawn = json.loads((out / "plan.json").read_text())
    root = download("train")
    catalog = read_catalog(root)
    position = {f: i for i, f in enumerate(catalog["filename"])}
    paths = shard_paths(root, "train")
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)

    def picture(name: str) -> Path:
        return images / f"{Path(name).stem}.png"

    groups: dict[tuple[int, int], set[str]] = {}
    for name in drawn["train"] + drawn["val"]:
        i = position[name]
        if not picture(name).exists():
            groups.setdefault((catalog["year"][i], catalog["shard"][i]), set()).add(name)
    with ProcessPoolExecutor(workers) as pool:
        for key in sorted(groups):
            samples = list(read_shard(paths[key], groups[key]))
            if {s.filename for s in samples} != groups[key]:
                raise RuntimeError(f"shard {paths[key]} lacks {len(groups[key]) - len(samples)} drawn samples")
            list(pool.map(_render_to, [(s, picture(s.filename)) for s in samples], chunksize=8))
    for split in ("train", "val"):
        with (out / f"{split}.jsonl").open("w") as rows, (out / f"{split}-index.jsonl").open("w") as index:
            for name in drawn[split]:
                i = position[name]
                rows.write(json.dumps(sft_row(str(picture(name)), catalog["label"][i])) + "\n")
                meta = {k: catalog[k][i] for k in ("filename", "category", "label", "episode_id")}
                index.write(json.dumps(meta) + "\n")
    config = run_config(yaml.safe_load(RECIPE.read_text()), out, len(drawn["train"]))
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    logger.info("config.yaml: %d steps of %s", config["max_steps"], config["dataset"][0])


def main():
    parser = argparse.ArgumentParser(description="Draw and render the tornado entry's SFT rows.")
    parser.add_argument("mode", choices=("plan", "rows"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-category", type=category_sizes, default="8000")
    parser.add_argument("--val", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.mode == "plan":
        args.out.mkdir(parents=True, exist_ok=True)
        drawn = plan(read_catalog(download("train")), args.per_category, args.val, args.seed)
        (args.out / "plan.json").write_text(json.dumps(drawn, indent=1))
        logger.info("plan: %s", json.dumps({k: v for k, v in drawn.items() if k not in ("train", "val")}))
    else:
        write_rows(args.out, args.workers)


if __name__ == "__main__":
    main()
