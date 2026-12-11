"""The rounds driver trains only groups whose rewards differ, in full steps, and pairs eval rewards by spec."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import pytest
import rounds
import yaml
from generator import DRAWS, SEEN_FAMILIES, TRAIN_FAMILIES, build_spec, build_specs, eval_specs
from overlap import OverlapIndex
from rounds import (
    DOT_SIDE,
    GROUPS_PER_STEP,
    HARD_MIX_FLOOR,
    answer_sizes,
    distinct_share,
    hard_mix_counts,
    offline_row,
    paired,
    pin_model,
    training_groups,
    warmup_rows,
)
from sample import MODEL, REVISION


def _row(seed, rewards, texts=None, held_out=False, passed=None):
    texts = texts or [f"<svg>{seed}-{i}</svg>" for i in range(len(rewards))]
    passed = passed or [False] * len(rewards)
    answers = [{"text": t, "reward": r, "all_passed": p} for t, r, p in zip(texts, rewards, passed, strict=True)]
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


def test_answer_sizes_measure_drawn_area_shapes_and_find_dots():
    head = '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">'
    texts = [
        head + '<rect x="10" y="10" width="40" height="30" fill="red"/><circle cx="100" cy="100" r="3" fill="blue"/>'
        '<line x1="0" y1="0" x2="50" y2="0" stroke="red"/></svg>',
        head + '<polygon points="100,20 120,60 80,60" fill="green"/></svg>',
        "no svg here",
    ]
    row = {**_row(1, [0.5] * 3, texts=texts), "canvas": [200, 200]}
    for answer, tokens, finish in zip(row["completions"], (30, 50, 1024), ("stop", "stop", "length"), strict=True):
        answer.update(tokens=tokens, finish=finish)
    sizes = answer_sizes([row])
    assert 6 < DOT_SIDE < 30  # the 6-px circle is a dot, the 30-px rect side is not
    assert sizes == {"median_tokens": 50, "cap_share": 1 / 3, "median_side": 30.0, "dot_share": 1 / 3}


def test_paired_change_is_per_spec_and_per_split():
    def one(seed, reward, held_out):
        return _row(seed, [reward], held_out=held_out)

    before = [one(s, 0.2, s >= 10) for s in range(20)]
    after = [one(s, 0.5 if s < 10 else 0.1, s >= 10) for s in reversed(range(20))]
    seen = paired(before, after, held_out=False, rng=random.Random(0))
    held = paired(before, after, held_out=True, rng=random.Random(0))
    assert seen["n"] == held["n"] == 10
    assert abs(seen["reward"]["mean"] - 0.3) < 1e-9 and seen["reward"]["lo"] > 0
    assert abs(held["reward"]["mean"] + 0.1) < 1e-9 and held["reward"]["hi"] < 0


def test_paired_reports_the_pass_rate_change():
    before = [_row(s, [0.9], passed=[s < 5]) for s in range(10)]
    after = [_row(s, [0.9], passed=[True]) for s in range(10)]
    change = paired(before, after, held_out=False, rng=random.Random(0))
    assert change["pass"]["mean"] == 0.5 and change["pass"]["lo"] > 0
    assert change["reward"] == {"mean": 0.0, "lo": 0.0, "hi": 0.0}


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


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


class _FakeStages:
    """Stands in for the GPU stages: writes each stage's output and records which eval set scored which model.

    `dev_pass` maps a model directory's name to the eval sides it passes: True (both), "seen", or absent (neither)."""

    def __init__(self, dev_pass):
        self.dev_pass, self.evals, self.sampled_seeds, self.configs, self.merged = dev_pass, [], [], [], []
        self.counts = []

    def __call__(self, name, cmd, log):
        Path(log).write_text("")  # as run_stage opens it: the stage's directory must already exist
        script = Path(cmd[1]).name
        if script == "eval.py":
            model, seed = _flag(cmd, "--model"), int(_flag(cmd, "--seed"))
            self.evals.append((model, seed))
            passes = self.dev_pass.get(Path(model).name, False)
            specs = eval_specs(seed, int(_flag(cmd, "--per-family")))
            rows = [_answered(s, 0.5, passes is True or (passes == "seen" and not s["held_out"])) for s in specs]
            _write(Path(_flag(cmd, "--out")) / "eval_rows.jsonl", rows)
        elif script == "sample.py":
            per, first = int(_flag(cmd, "--per-family")), int(_flag(cmd, "--first-seed"))
            split = _flag(cmd, "--split")
            counts = dict.fromkeys(DRAWS[split].families, per)
            if "--counts" in cmd:
                counts = {f: int(n) for f, n in (item.split("=") for item in _flag(cmd, "--counts").split(","))}
            self.counts.append(counts)
            specs = [s for f, n in counts.items() for s in build_specs(split, [f], n, first)]
            self.sampled_seeds.append({s["seed"] for s in specs})
            self.configs.append(("sample", _flag(cmd, "--model")))
            answers = [{**a, "all_passed": a["reward"] == 1.0} for a in _answers([0.0, 1.0])]
            tied = _answers([1.0, 1.0], passed=True)  # only `count` is tied: 8 of 8 passed, nothing for GRPO
            rows = [
                {**_answered(s, 0.0, False), "completions": tied if s["family"] == "count" else answers} for s in specs
            ]
            _write(Path(_flag(cmd, "--out")) / "samples.jsonl", rows)
        elif script in ("offline.py", "sft.py"):
            config = yaml.safe_load(Path(cmd[2]).read_text())
            self.configs.append((script, config))
            every = config["save_steps"] if script == "sft.py" else config["max_steps"]
            for step in range(every, config["max_steps"] + 1, every):
                checkpoint = Path(config["output_dir"]) / f"checkpoint-{step}"
                checkpoint.mkdir(parents=True, exist_ok=True)
                (checkpoint / "adapter_config.json").write_text("{}")
        elif script == "merge_peft_adapters.py":
            self.merged.append((_flag(cmd, "--adapter_dir"), _flag(cmd, "--output_dir")))
        return 1.0


def _answers(rewards, passed=False):
    answer = {"all_passed": passed, "gold_iou": None, "tokens": 40, "finish": "stop"}
    return [{**answer, "text": f"<svg>{r}</svg>", "reward": r} for r in rewards]


def _answered(spec, reward, passed):
    keep = ("id", "split", "seed", "family", "held_out", "prompt", "canvas")
    return {**{k: spec[k] for k in keep}, "completions": _answers([reward], passed)}


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_the_last_round_is_reported_even_when_an_earlier_one_did_better_on_dev(tmp_path, monkeypatch):
    stages = _FakeStages(dev_pass={"checkpoint-1": "seen"})  # round 1 loses round 0's seen passes, held-out flat
    monkeypatch.setattr(rounds, "run_stage", stages)
    args = ["--out", str(tmp_path), "--rounds", "2", "--steps-per-round", "1", "--eval-per-family", "2"]
    rounds.main(args + ["--dev-seed", "3", "--eval-sets", "0"])
    records = [json.loads(line) for line in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    assert [r["round"] for r in records] == [0, 1, "final"]
    assert records[1]["eval"]["seen"]["pass"] < records[0]["eval"]["seen"]["pass"]
    assert records[-1]["chosen"] == "round-1" and Path(records[-1]["model"]).name == "checkpoint-2"


def test_a_held_out_collapse_stops_the_run_and_reports_the_model_before_it(tmp_path, monkeypatch):
    stages = _FakeStages(dev_pass={"checkpoint-1": True})  # round 0 passes everything on dev, round 1 nothing
    monkeypatch.setattr(rounds, "run_stage", stages)
    args = ["--out", str(tmp_path), "--rounds", "2", "--steps-per-round", "1", "--eval-per-family", "2"]
    rounds.main(args + ["--dev-seed", "3", "--eval-sets", "0", "1"])
    records = [json.loads(line) for line in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    assert [r["round"] for r in records] == [0, 1, "final"]
    assert [r["steps"] for r in records[:2]] == [1, 1]
    assert not stages.sampled_seeds[0] & stages.sampled_seeds[1]
    dev_models = [Path(m).name for m, seed in stages.evals if seed == 3]
    assert dev_models == [MODEL.split("/")[-1], "checkpoint-1", "checkpoint-2"]
    final = records[-1]
    assert final["chosen"] == "round-0" and Path(final["model"]).name == "checkpoint-1"
    reported = [(Path(m).name, seed) for m, seed in stages.evals if seed != 3]
    assert reported == [(MODEL.split("/")[-1], 0), ("checkpoint-1", 0), (MODEL.split("/")[-1], 1), ("checkpoint-1", 1)]
    assert final["vs_base"]["seen"]["pass"]["mean"] == 1.0
    assert records[0]["median_tokens"] == 40 and records[0]["median_side"] is None


def test_a_dev_seed_among_the_reported_sets_is_refused(tmp_path):
    with pytest.raises(ValueError, match="dev-seed"):
        rounds.main(["--out", str(tmp_path), "--dev-seed", "1"])


def test_the_warmup_curve_scores_each_listed_checkpoint_and_merges_only_the_last(tmp_path, monkeypatch):
    stages = _FakeStages(dev_pass={"checkpoint-4": "seen"})
    monkeypatch.setattr(rounds, "run_stage", stages)
    args = ["--out", str(tmp_path), "--rounds", "1", "--steps-per-round", "1", "--eval-per-family", "2"]
    rounds.main(args + ["--warmup-steps", "4", "--warmup-evals", "2", "--eval-sets", "0"])
    sft = [config for script, config in stages.configs if script == "sft.py"]
    assert [(c["max_steps"], c["save_steps"]) for c in sft] == [(4, 2)]
    warm = tmp_path / "warmup" / "train"
    dev = [m for m, seed in stages.evals if seed == 3]
    assert dev[:3] == [MODEL, str(warm / "checkpoint-2"), str(warm / "checkpoint-4")]
    assert stages.merged == [(str(warm / "checkpoint-4"), str(tmp_path / "warmup" / "merged"))]
    assert ("sample", str(tmp_path / "warmup" / "merged")) in stages.configs
    records = [json.loads(line) for line in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    assert [(r["round"], r.get("step")) for r in records] == [("warmup", 2), ("warmup", 4), (0, None), ("final", None)]
    assert records[1]["vs_first_step"]["seen"]["pass"]["mean"] == 1.0
    assert records[1]["steps"] == 4 and set(records[1]["seconds"]) == {"train", "eval"}


def test_a_curve_without_rounds_reports_the_last_warmup_adapter_unmerged(tmp_path, monkeypatch):
    stages = _FakeStages(dev_pass={})
    monkeypatch.setattr(rounds, "run_stage", stages)
    args = ["--out", str(tmp_path), "--rounds", "0", "--eval-per-family", "2", "--eval-sets", "0"]
    rounds.main(args + ["--warmup-steps", "6", "--warmup-evals", "2", "4"])
    final = json.loads((tmp_path / "rounds.jsonl").read_text().splitlines()[-1])
    assert final["chosen"] == "warmup" and final["model"] == str(tmp_path / "warmup" / "train" / "checkpoint-6")
    assert stages.merged == []


@pytest.mark.parametrize("evals", [["4"], ["0"], ["3", "2"]])
def test_warmup_evals_must_be_increasing_steps_below_the_last(tmp_path, evals):
    with pytest.raises(ValueError, match="warmup-evals"):
        rounds.main(["--out", str(tmp_path), "--warmup-steps", "4", "--warmup-evals", *evals])


def test_imitation_rounds_train_sft_on_passing_answers_and_resume_one_adapter(tmp_path, monkeypatch):
    stages = _FakeStages(dev_pass={})
    monkeypatch.setattr(rounds, "run_stage", stages)
    args = ["--out", str(tmp_path), "--rounds", "2", "--steps-per-round", "1", "--eval-per-family", "2"]
    rounds.main(args + ["--round-kind", "imitation", "--eval-sets", "0"])
    scripts = [script for script, _ in stages.configs if script != "sample"]
    assert scripts == ["sft.py", "sft.py"]
    first, second = (config for script, config in stages.configs if script == "sft.py")
    assert first["lr_scheduler_type"] == second["lr_scheduler_type"] == "constant_with_warmup"
    assert "resume_from_checkpoint" not in first and second["resume_from_checkpoint"] is True
    assert first["output_dir"] == second["output_dir"] and second["max_steps"] == 2 * first["max_steps"] > 0
    for config in (first, second):
        rows = [json.loads(line) for line in Path(config["dataset"][0]).read_text().splitlines()]
        assert len(rows) >= first["max_steps"] * 16
        assert {r["messages"][1]["content"] for r in rows} == {"<svg>1.0</svg>"}  # the passing answer, never 0.0
    records = [json.loads(line) for line in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    assert [(r["round"], r.get("kind")) for r in records] == [(0, "imitation"), (1, "imitation"), ("final", None)]
    assert all(c["passing_specs"] == c["specs"] and c["golds"] == 0 for c in records[0]["imitation"].values())


def test_the_no_gold_control_trains_only_passing_answers_and_counts_golds():
    specs = build_specs("train", SEEN_FAMILIES, 6, 0)  # half of each family's specs hold one pass
    sampled = []
    for i, spec in enumerate(specs):
        miss, hit = _answers([0.0, 1.0])
        sampled.append({**_answered(spec, 0.0, False), "completions": [miss, {**hit, "all_passed": i % 2 == 0}]})
    golds = {s["gold_svg"] for s in specs}
    for gold_for_misses, n_golds in ((True, len(specs) // 2), (False, 0)):
        args = argparse.Namespace(gold_for_misses=gold_for_misses)
        rows, steps, fields = rounds.round_data("imitation", sampled, args, random.Random(0), OverlapIndex([]))
        answers = [r["messages"][1]["content"] for r in rows]
        assert fields["golds"] == sum(a in golds for a in answers) == n_golds
        assert answers.count("<svg>1.0</svg>") == len(specs) // 2 and "<svg>0.0</svg>" not in answers
        assert fields["train_rows"] == len(rows) == len(specs) // 2 + n_golds and steps == len(rows) // 16


def test_a_probe_with_no_reported_sets_scores_dev_only(tmp_path, monkeypatch):
    stages = _FakeStages(dev_pass={})
    monkeypatch.setattr(rounds, "run_stage", stages)
    args = ["--out", str(tmp_path), "--rounds", "1", "--steps-per-round", "1", "--eval-per-family", "2"]
    rounds.main(args + ["--eval-sets"])
    assert {seed for _, seed in stages.evals} == {3}
    records = [json.loads(line) for line in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    assert [r["round"] for r in records] == [0]


def test_every_set_ever_reported_is_kept_out_of_training(tmp_path, monkeypatch):
    indexed = []
    monkeypatch.setattr(rounds, "eval_specs", lambda n, per: indexed.append(n) or eval_specs(n, per))
    monkeypatch.setattr(rounds, "run_stage", _FakeStages(dev_pass={}))
    rounds.main(["--out", str(tmp_path), "--rounds", "0", "--eval-per-family", "2", "--eval-sets", "4"])
    assert sorted(indexed) == [0, 1, 2, 3, 4, 7, 8, 9]
    with pytest.raises(ValueError, match="dev-seed"):
        rounds.main(["--out", str(tmp_path), "--dev-seed", "7", "--eval-sets"])


class _Interrupted(_FakeStages):
    """Fake stages that die on the `fail_at`-th call, as a run whose caller is cut off mid-stage."""

    def __init__(self, dev_pass, fail_at):
        super().__init__(dev_pass)
        self.calls, self.fail_at = 0, fail_at

    def __call__(self, name, cmd, log):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError(f"stage {name} cut off")
        return super().__call__(name, cmd, log)


def _records_without_wall_time(out):
    lines = (out / "rounds.jsonl").read_text().replace(str(out), "<out>").splitlines()
    return [{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in lines]


def test_a_resumed_run_reruns_only_unfinished_stages_and_matches_a_whole_run(tmp_path, monkeypatch):
    args = ["--rounds", "2", "--steps-per-round", "1", "--eval-per-family", "2", "--eval-sets", "0"]
    args += ["--warmup-steps", "2"]
    dev_pass = {"checkpoint-1": "seen"}
    whole = _FakeStages(dev_pass)
    monkeypatch.setattr(rounds, "run_stage", whole)
    rounds.main(["--out", str(tmp_path / "whole"), *args])
    # base eval, warm-up, its eval, merge, round 0 sample/train/eval, round 1 sample, then round 1's train dies
    cut = _Interrupted(dev_pass, fail_at=9)
    monkeypatch.setattr(rounds, "run_stage", cut)
    with pytest.raises(RuntimeError, match="train cut off"):
        rounds.main(["--out", str(tmp_path / "cut"), *args])
    resumed = _FakeStages(dev_pass)
    monkeypatch.setattr(rounds, "run_stage", resumed)
    rounds.main(["--out", str(tmp_path / "cut"), *args, "--resume"])
    assert resumed.sampled_seeds == [] and resumed.merged == []
    assert [script for script, _ in resumed.configs] == ["offline.py"]
    assert [(Path(m).name, seed) for m, seed in resumed.evals] == [
        ("checkpoint-2", 3),
        (MODEL.split("/")[-1], 0),
        ("checkpoint-2", 0),
    ]
    assert _records_without_wall_time(tmp_path / "cut") == _records_without_wall_time(tmp_path / "whole")
    for r in (0, 1):
        data = f"round-{r}/train.jsonl"
        assert (tmp_path / "cut" / data).read_text() == (tmp_path / "whole" / data).read_text()
    with pytest.raises(ValueError, match="--resume"):
        rounds.main(["--out", str(tmp_path / "whole"), *args])


def test_runs_sharing_a_warmup_dir_train_and_merge_it_once(tmp_path, monkeypatch):
    shared = tmp_path / "warm"
    args = ["--rounds", "1", "--steps-per-round", "1", "--eval-per-family", "2", "--eval-sets"]
    args += ["--warmup-steps", "2", "--warmup-dir", str(shared), "--resume"]
    first = _FakeStages(dev_pass={})
    monkeypatch.setattr(rounds, "run_stage", first)
    rounds.main(["--out", str(tmp_path / "grpo"), *args])
    second = _FakeStages(dev_pass={})
    monkeypatch.setattr(rounds, "run_stage", second)
    rounds.main(["--out", str(tmp_path / "imitation"), *args, "--round-kind", "imitation"])
    assert [s for s, _ in first.configs] == ["sft.py", "sample", "offline.py"] and len(first.merged) == 1
    assert [s for s, _ in second.configs] == ["sample", "sft.py"] and second.merged == []
    assert ("sample", str(shared / "merged")) in second.configs
    assert str(shared / "train" / "checkpoint-2") not in [m for m, _ in second.evals]
    with pytest.raises(ValueError, match="another warm-up"):
        rounds.main(["--out", str(tmp_path / "other"), *args, "--seed", "1"])


def test_hard_mix_draws_families_by_their_share_of_varied_groups_with_a_floor():
    varied, tied = [0.0, 0.5], [1.0, 1.0]
    rows = [
        {"family": f, "completions": _answers(varied if k < share else tied)}
        for f, share in zip(SEEN_FAMILIES, (4, 2, 2, *[0] * (len(SEEN_FAMILIES) - 3)), strict=True)
        for k in range(4)
    ]
    counts = hard_mix_counts(rows, 120, SEEN_FAMILIES)
    floor = -(-int(HARD_MIX_FLOOR * 120) // len(SEEN_FAMILIES))
    assert counts == {**dict.fromkeys(SEEN_FAMILIES, floor), "count": 60, "absolute": 30, "relative": 30}
    tied_rows = [{"family": f, "completions": _answers(tied)} for f in SEEN_FAMILIES]
    assert hard_mix_counts(tied_rows, 120, SEEN_FAMILIES) == dict.fromkeys(SEEN_FAMILIES, 120 // len(SEEN_FAMILIES))


def test_hard_mix_rounds_resample_where_groups_varied_on_fresh_seeds(tmp_path, monkeypatch):
    stages = _FakeStages(dev_pass={})
    monkeypatch.setattr(rounds, "run_stage", stages)
    args = ["--out", str(tmp_path), "--rounds", "3", "--steps-per-round", "1", "--eval-per-family", "2"]
    rounds.main([*args, "--eval-sets", "--hard-mix"])
    records = [json.loads(line) for line in (tmp_path / "rounds.jsonl").read_text().splitlines()]
    per = stages.counts[0]["row"]
    assert stages.counts[0] == dict.fromkeys(SEEN_FAMILIES, per)  # round 0 has nothing to mix by
    floor = -(-int(HARD_MIX_FLOOR * per * len(SEEN_FAMILIES)) // len(SEEN_FAMILIES))
    mixed = {
        **dict.fromkeys(SEEN_FAMILIES, round(per * len(SEEN_FAMILIES) / (len(SEEN_FAMILIES) - 1))),
        "count": floor,
    }
    assert stages.counts[1] == stages.counts[2] == mixed  # `count` groups were all tied
    assert records[1]["family_counts"] == mixed and records[0]["family_counts"] is None
    assert records[0]["varied_by_family"] == {**dict.fromkeys(SEEN_FAMILIES, per), "count": 0}
    seeds = stages.sampled_seeds
    assert not seeds[0] & seeds[1] and not seeds[1] & seeds[2] and not seeds[0] & seeds[2]


@pytest.mark.parametrize(
    ("split", "sha256"),
    [
        ("train", "897c65ebb5ac43de20ca2442d42b488531ce14b679f9c0dc9f848f2ac9b6d103"),  # 204f67b9: the recipe
        ("train-wide", "76ee12d33f8f2a99faffd7c434d0ff0399a6b3120f7b23c579b5ed8f398d1b00"),  # d86cd79c: WG
        ("train-families", "1ab0aeed079f570ac2bcba0bdc28d2d95a509aca7f9395fb8d18b04b4e9802b2"),  # e074a801: FAM
    ],
)
def test_each_train_split_writes_the_warmup_rows_of_the_commit_that_trained_on_it(split, sha256):
    """Seed 0's 20-step warm-up file hashes as the commit that trained on that draw wrote it: a reported run stays
    reproducible from this tree."""
    args = rounds.build_parser().parse_args(["--out", "unused", "--warmup-steps", "20", "--train-split", split])
    rows = warmup_rows(rounds.warmup_specs(0, 20, split)[1], rounds.reported_eval_index(args))
    assert hashlib.sha256("".join(json.dumps(r) + "\n" for r in rows).encode()).hexdigest() == sha256


def test_rounds_sample_the_chosen_train_split_on_seeds_of_their_own(tmp_path, monkeypatch):
    stages = _FakeStages(dev_pass={})
    monkeypatch.setattr(rounds, "run_stage", stages)
    args = ["--out", str(tmp_path), "--rounds", "2", "--steps-per-round", "1", "--eval-per-family", "2"]
    rounds.main([*args, "--eval-sets", "--train-split", "train-families"])
    assert [set(counts) for counts in stages.counts] == [set(TRAIN_FAMILIES)] * 2
    assert not stages.sampled_seeds[0] & stages.sampled_seeds[1]


_ANCHORS = [
    {
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": '<tool_call>\n{"name": "w", "arguments": {}}\n</tool_call>'},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Answer with one word: sky colour?"},
            {"role": "assistant", "content": "Blue"},
        ]
    },
]


def _anchor_file(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_anchor_rows_join_the_warmup_beside_an_unchanged_svg_draw(tmp_path, monkeypatch):
    rows = [{**_ANCHORS[0], "tools": json.dumps([{"type": "function", "function": {"name": "w"}}])}]
    rows.append({**_ANCHORS[1], "tools": "[]", "source": "chat/7"})
    anchors = _anchor_file(tmp_path / "a.jsonl", rows)
    args = ["--rounds", "0", "--eval-per-family", "2", "--eval-sets", "--warmup-steps", "4"]
    configs = {}
    for name, extra in (("plain", []), ("anchored", ["--anchors", str(anchors)])):
        stages = _FakeStages(dev_pass={})
        monkeypatch.setattr(rounds, "run_stage", stages)
        rounds.main(["--out", str(tmp_path / name), *args, *extra])
        configs[name] = stages.configs[0][1]
    warm = tmp_path / "anchored" / "warmup"
    assert configs["anchored"]["dataset"] == [str(warm / "train.jsonl"), str(warm / "anchors.jsonl")]
    assert configs["anchored"]["tools_field"] == "tools" and "tools_field" not in configs["plain"]
    plain = {k: v for k, v in configs["plain"].items() if k not in ("dataset", "output_dir")}
    assert plain == {k: v for k, v in configs["anchored"].items() if k not in ("dataset", "output_dir", "tools_field")}
    assert (warm / "train.jsonl").read_bytes() == (tmp_path / "plain" / "warmup" / "train.jsonl").read_bytes()
    assert (warm / "anchors.jsonl").read_bytes() == anchors.read_bytes()
    record = json.loads((tmp_path / "anchored" / "rounds.jsonl").read_text().splitlines()[-1])
    svg_rows = (warm / "train.jsonl").read_text().count("\n")
    digest = hashlib.sha256(anchors.read_bytes()).hexdigest()
    assert record["anchors"] == {"rows": 2, "share": 2 / (2 + svg_rows), "sha256": digest}


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ({**_ANCHORS[0]}, "tools must be"),
        ({**_ANCHORS[0], "tools": []}, "tools must be"),
        ({**_ANCHORS[0], "tools": "{}"}, "tools must be"),
        ({"messages": _ANCHORS[0]["messages"][:1], "tools": "[]"}, "messages must be"),
        ({"messages": _ANCHORS[0]["messages"][::-1], "tools": "[]"}, "messages must be"),
        (
            {"messages": [*_ANCHORS[0]["messages"][:1], {"role": "assistant", "content": ""}], "tools": "[]"},
            "messages",
        ),
        ({"messages": [*_ANCHORS[0]["messages"], *_ANCHORS[1]["messages"]], "tools": "[]"}, "messages must be"),
    ],
)
def test_an_anchor_row_the_warmup_would_misrender_is_refused_with_its_line(tmp_path, row, match):
    anchors = _anchor_file(tmp_path / "a.jsonl", [{**_ANCHORS[1], "tools": "[]"}, row])
    with pytest.raises(ValueError, match=f"a.jsonl:2: {match}"):
        rounds.anchor_text(anchors)
