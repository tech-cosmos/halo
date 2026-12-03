"""The dataset build rebuilds the run's warm-up rows from its seeds and never publishes eval specs as trained rows."""

import hashlib
import json
import shutil

import pytest
from build_dataset import main
from generator import SEEN_FAMILIES, build_specs, dev_specs, eval_specs
from rounds import build_parser, offline_row, reported_eval_index, warmup_rows, warmup_specs

RUN_ARGS = ["--seed", "0", "--warmup-steps", "2", "--eval-per-family", "2"]


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _sampled(spec):
    keep = ("id", "split", "seed", "family", "held_out", "canvas", "prompt")
    answers = [{"text": f"<svg>{spec['id']}-{i}</svg>", "reward": 0.25 * i} for i in range(2)]
    return {**{k: spec[k] for k in keep}, "completions": answers}


def _run(tmp_path, warmup_seed=0, extra_specs=(), train_extra=True):
    """A rounds.py run directory: a warm-up file and one round of samples with its offline GRPO rows."""
    run = tmp_path / "run"
    args = build_parser().parse_args(["--out", str(run), *RUN_ARGS])
    index = reported_eval_index(args)
    _write(run / "warmup" / "train.jsonl", warmup_rows(warmup_specs(warmup_seed, 2, "train")[1], index))
    sampled = [_sampled(s) for s in build_specs("train", SEEN_FAMILIES, 2, 0)] + [_sampled(s) for s in extra_specs]
    _write(run / "round-0" / "samples" / "samples.jsonl", sampled)
    trained = sampled if train_extra else sampled[: len(sampled) - len(extra_specs)]
    _write(run / "round-0" / "train.jsonl", [offline_row(r) for r in trained])
    return run


def _build(tmp_path, run):
    publish = tmp_path / "publish"
    main(["--out", str(run), *RUN_ARGS, "--publish", str(publish)])
    return publish, json.loads((publish / "build.json").read_text())


def test_build_publishes_the_warmup_rebuild_and_the_rounds_with_their_record(tmp_path):
    run = _run(tmp_path)
    publish, record = _build(tmp_path, run)
    assert set(record["files"]) == {"warmup", "round-0-samples", "round-0-train"}
    published = [json.loads(line) for line in (publish / "data" / "warmup.jsonl").read_text().splitlines()]
    stored = [json.loads(line) for line in (run / "warmup" / "train.jsonl").read_text().splitlines()]
    assert [{"messages": r["messages"]} for r in published] == stored
    assert all(r["gold_svg"] == r["messages"][1]["content"] for r in published)
    assert record["warmup"]["first_seed"] == warmup_specs(0, 2, "train")[0] and record["warmup"]["split"] == "train"
    assert record["rounds_args"]["seed"] == 0
    for name, entry in record["files"].items():
        data = (publish / "data" / f"{name}.jsonl").read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["rows"] == len(data.splitlines())
    card = (publish / "README.md").read_text()
    assert "White Circle Halo Competition" in card
    assert all(f"config_name: {c}" in card for c in ("warmup", "round_samples", "round_train"))


def test_a_run_warmed_up_from_other_seeds_is_refused(tmp_path):
    with pytest.raises(ValueError, match="differs from the rows seed 0 rebuilds"):
        _build(tmp_path, _run(tmp_path, warmup_seed=1))


@pytest.mark.parametrize("leaked", [eval_specs(0, 2)[:1], dev_specs(10, 2)[:1]], ids=["eval", "dev"])
def test_an_eval_spec_is_counted_when_sampled_and_refused_when_trained(tmp_path, leaked):
    with pytest.raises(ValueError, match="must never be trained on"):
        _build(tmp_path, _run(tmp_path, extra_specs=leaked))
    run = _run(tmp_path / "untrained", extra_specs=leaked, train_extra=False)
    _, record = _build(tmp_path / "untrained", run)
    assert record["files"]["round-0-samples"]["eval_overlap"]["exact"] == 1
    assert "exact" not in record["files"]["round-0-train"]["eval_overlap"]


def test_a_non_empty_publish_directory_is_refused(tmp_path):
    (tmp_path / "publish").mkdir()
    (tmp_path / "publish" / "old.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit):
        _build(tmp_path, _run(tmp_path))


def test_a_warmup_only_build_publishes_no_round_config_or_round_text(tmp_path):
    run = _run(tmp_path)
    shutil.rmtree(run / "round-0")
    publish, record = _build(tmp_path, run)
    assert set(record["files"]) == {"warmup"}
    assert "round" not in (publish / "README.md").read_text()
