"""The rounds driver trains only groups whose rewards differ, in full steps, and pairs eval rewards by spec."""

import random

from generator import build_spec
from overlap import OverlapIndex
from rounds import GROUPS_PER_STEP, distinct_share, offline_row, paired, pin_model, training_groups, warmup_rows
from sample import MODEL, REVISION


def _row(seed, rewards, texts=None, held_out=False):
    texts = texts or [f"<svg>{seed}-{i}</svg>" for i in range(len(rewards))]
    answers = [{"text": t, "reward": r} for t, r in zip(texts, rewards, strict=True)]
    return {"id": f"s{seed}", "seed": seed, "prompt": f"spec {seed}", "held_out": held_out, "completions": answers}


def test_tied_groups_are_dropped_and_only_full_steps_are_kept():
    rows = [_row(s, [0.0] * 8 if s % 3 == 0 else [0.0] * 7 + [0.5]) for s in range(60)]
    groups = training_groups(rows, steps=5, rng=random.Random(0))
    assert len(groups) == 2 * GROUPS_PER_STEP  # 40 varied groups make two full steps of 16
    assert all(g["seed"] % 3 for g in groups)
    assert training_groups(rows, steps=1, rng=random.Random(0)) == training_groups(rows, 1, random.Random(0))
    assert len(training_groups(rows, steps=1, rng=random.Random(0))) == GROUPS_PER_STEP


def test_specs_matching_eval_are_never_trained():
    specs = [build_spec("train", s) for s in range(2 * GROUPS_PER_STEP)]
    rows = [{**_row(s["seed"], [0.0, 0.5]), "prompt": s["prompt"], "canvas": s["canvas"]} for s in specs]
    eval_index = OverlapIndex(specs[:3])
    groups = training_groups(rows, steps=2, rng=random.Random(0), eval_index=eval_index)
    assert len(groups) == GROUPS_PER_STEP  # 29 unmatched groups make one full step
    assert not {g["seed"] for g in groups} & {s["seed"] for s in specs[:3]}


def test_offline_row_keeps_every_answer_with_its_reward():
    row = offline_row(_row(7, [0.1, 0.9]))
    assert row["prompt"] == [{"role": "user", "content": "spec 7"}]
    answers = [[{"role": "assistant", "content": f"<svg>7-{i}</svg>"}] for i in range(2)]
    assert row["completions"] == answers
    assert row["rewards"] == [0.1, 0.9]


def test_distinct_share_counts_repeated_answers():
    assert distinct_share([_row(1, [0, 0, 0, 0], texts=["a", "a", "b", "c"])]) == 0.75


def test_paired_change_is_per_spec_and_per_split():
    def one(seed, reward, held_out):
        return _row(seed, [reward], held_out=held_out)

    before = [one(s, 0.2, s >= 10) for s in range(20)]
    after = [one(s, 0.5 if s < 10 else 0.1, s >= 10) for s in reversed(range(20))]
    seen = paired(before, after, held_out=False, rng=random.Random(0))
    held = paired(before, after, held_out=True, rng=random.Random(0))
    assert seen["n"] == held["n"] == 10
    assert abs(seen["mean"] - 0.3) < 1e-9 and seen["lo"] > 0
    assert abs(held["mean"] + 0.1) < 1e-9 and held["hi"] < 0


def test_warmup_rows_answer_with_gold_and_skip_eval_matches():
    specs = [build_spec("train", s) for s in range(6)]
    rows = warmup_rows(specs, OverlapIndex(specs[:2]))
    assert [r["messages"][0]["content"] for r in rows] == [s["prompt"] for s in specs[2:]]
    assert [r["messages"][1] for r in rows] == [{"role": "assistant", "content": s["gold_svg"]} for s in specs[2:]]


def test_a_warmed_model_drops_the_hub_revision_pin():
    hub = {"model_name_or_path": MODEL, "model_revision": REVISION}
    pin_model(hub, MODEL)
    assert hub == {"model_name_or_path": MODEL, "model_revision": REVISION}
    local = dict(hub)
    pin_model(local, "/scratch/run/warmup/merged")
    assert local == {"model_name_or_path": "/scratch/run/warmup/merged"}
