"""The original general-capability guard on an ASM adapter, base and adapter scored in one process on the same GPU.

Runs from competition/svg of commit GUARD_COMMIT (guard.sh extracts it) on that commit's item lists, plus 1,500 more
MMLU items for the pooled 1,900-item knowledge read. Each (side, area) is a file, so a rerun skips what is done.
    guard.py run <out> <adapter> [batch] [area,...]     guard.py compare <out>     guard.py areas <out>
    guard.py overlap <rows.jsonl>
"""

import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import general_tasks
from anchors import GuardOverlap, guard_texts
from general_check import _interval, compare
from general_tasks import AREA_SIZES, MAX_NEW_TOKENS, build_items, score
from sample import CHAT_TEMPLATE, MODEL, REVISION
from textgen import Chat, ChatGenerator

# The first 8 hex of the sha256 of each area's space-joined item ids, as the seed-0 guard (s373) printed them.
ITEM_IDS = {
    "math": "703401ba",
    "knowledge": "bab65c4f",
    "instructions": "763787b9",
    "tools": "3e4c2f06",
    "ext": "b6b35a55",
}
POOLED = 1900
SIDES = ("base", "adapter")


def _items(area):
    if area != "ext":
        return build_items([area])
    saved, general_tasks.AREA_SIZES = general_tasks.AREA_SIZES, dict(AREA_SIZES, knowledge=POOLED)
    try:
        items = general_tasks._knowledge_items()
    finally:
        general_tasks.AREA_SIZES = saved
    return [general_tasks.Item("ext", i.item_id, i.chat, i.gold) for i in items[AREA_SIZES["knowledge"] :]]


def _load(out, side, area):
    return json.loads((out / f"{side}-{area}.json").read_text())["items"]


def run(out, adapter, batch_size, areas=tuple(ITEM_IDS)):
    todo = [(side, area) for area in areas for side in SIDES if not (out / f"{side}-{area}.json").is_file()]
    template = hashlib.sha256(CHAT_TEMPLATE.read_bytes()).hexdigest()
    print(f"model {MODEL} revision {REVISION} template {template} adapter {adapter} to do {todo}", flush=True)  # noqa: T201
    if not todo:
        return
    generator = ChatGenerator(MODEL, adapter, revision=REVISION, chat_template=CHAT_TEMPLATE)
    for side, area in todo:
        items = _items(area)
        ids = hashlib.sha256(" ".join(i.item_id for i in items).encode()).hexdigest()[:8]
        if ids != ITEM_IDS[area]:
            raise SystemExit(f"{area}: item ids sha256 {ids}, the seed-0 guard read {ITEM_IDS[area]}")
        budget = "knowledge" if area == "ext" else area  # ext items are MMLU items: knowledge's budget and scorer
        started = time.monotonic()
        with generator.base_only() if side == "base" else contextlib.nullcontext():
            done = generator.generate(
                [i.chat for i in items],
                max_new_tokens=MAX_NEW_TOKENS[budget],
                batch_size=batch_size,
                skip_special_tokens=area != "tools",
                batch_dir=out / "batches" / f"{side}-{area}",
            )
        records = []
        for item, (c,) in zip(items, done, strict=True):
            scored = score(general_tasks.Item(budget, item.item_id, item.chat, item.gold), c.text, c.finish == "stop")
            records.append({"id": item.item_id, "area": area, "score": scored, "finish": c.finish, "tokens": c.tokens,
                            "text": c.text})  # fmt: skip
        seconds = round(time.monotonic() - started, 1)
        (out / f"{side}-{area}.json").write_text(json.dumps({"seconds": seconds, "items": records}, indent=1))
        acc = sum(r["score"] for r in records) / len(records)
        print(f"SIDE {side} {area} n {len(records)} ids {ids} acc {acc:.4f} {seconds} s", flush=True)  # noqa: T201


def _paired(base, ours):
    diffs = [ours[k] - base[k] for k in sorted(base)]
    low, high = _interval(diffs)
    return {"n": len(diffs), "flips": sum(d != 0 for d in diffs), "base": sum(base.values()) / len(base),
            "adapter": sum(ours.values()) / len(ours), "diff": sum(diffs) / len(diffs), "low": low, "high": high,
            "wholly_below_0": high < 0}  # fmt: skip


def summarize(out):
    """Print general_check's table and the RULE lines; write guard-summary.json. Exit 1 when the rule fails."""
    scores = {s: {a: {r["id"]: r["score"] for r in _load(out, s, a)} for a in ITEM_IDS} for s in SIDES}
    compare(*({"items": [r for a in AREA_SIZES for r in _load(out, s, a)]} for s in SIDES))
    areas = {a: _paired(scores["base"][a], scores["adapter"][a]) for a in AREA_SIZES}
    pooled = _paired(*({**scores[s]["knowledge"], **scores[s]["ext"]} for s in SIDES))
    if pooled["n"] != POOLED:
        raise SystemExit(f"pooled knowledge holds {pooled['n']} items, not {POOLED}")
    passed = not pooled["wholly_below_0"] and not any(a["wholly_below_0"] for a in areas.values())
    summary = {"rule": "PASS" if passed else "FAIL", "areas": areas, "pooled_knowledge": pooled, "item_ids": ITEM_IDS}
    (out / "guard-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    low, high = pooled["low"], pooled["high"]
    print(f"RULE pooled knowledge n {pooled['n']} diff {pooled['diff']:+.4f} [{low:+.4f},{high:+.4f}]")  # noqa: T201
    rule = "no area interval wholly below 0, pooled knowledge not wholly below 0"
    print(f"RULE original: {summary['rule']} ({rule})")  # noqa: T201
    return 0 if passed else 1


def scored_areas(out):
    """Print the paired change of each area both sides have scored, with no rule: the rule needs every area."""
    for area in ITEM_IDS:
        if all((out / f"{side}-{area}.json").is_file() for side in SIDES):
            pair = _paired(*({r["id"]: r["score"] for r in _load(out, side, area)} for side in SIDES))
            print(f"AREA {area} {json.dumps(pair)}")  # noqa: T201
    return 0


def overlap(rows_path):
    """Exit 1 when a row's prompt or reply shares a 10-word run with any text of the guard's source files."""
    index = GuardOverlap(guard_texts())
    rows = [json.loads(line) for line in Path(rows_path).read_text().splitlines()]
    hits = sum(index.overlaps(Chat(row["messages"])) for row in rows)
    print(f"OVERLAP {rows_path}: {hits} of {len(rows)} rows share a 10-word run with the guard's sources")  # noqa: T201
    return 1 if hits else 0


if __name__ == "__main__":
    mode, target = sys.argv[1], sys.argv[2]
    if mode == "run":
        Path(target).mkdir(parents=True, exist_ok=True)
        areas = sys.argv[5].split(",") if len(sys.argv) > 5 else list(ITEM_IDS)
        if unknown := set(areas) - set(ITEM_IDS):
            raise SystemExit(f"unknown guard areas {sorted(unknown)}: pick from {list(ITEM_IDS)}")
        run(Path(target), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 64, areas)
        sys.exit(0)
    sys.exit({"compare": summarize, "areas": scored_areas, "overlap": overlap}[mode](Path(target)))
