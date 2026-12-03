"""Self-imitation rows hold only verified passes of train specs, family-balanced; the report ranks groups right."""

import json

import pytest
from generator import build_spec
from imitation import family_report, imitation_rows, load_rows, main, pass_on_top

_BROKEN = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>'


def _missing_one(svg):
    """The gold without its first shape: it parses and draws, and misses a constraint."""
    lines = svg.splitlines()
    return "\n".join([lines[0], *lines[2:]])


def _answer(text, finish="stop", tokens=None, all_passed=True):
    return {"text": text, "finish": finish, "tokens": tokens or len(text), "reward": 1.0, "all_passed": all_passed}


def _record(spec, answers):
    keep = ("id", "split", "seed", "family", "held_out", "canvas", "prompt")
    return {**{k: spec[k] for k in keep}, "completions": answers}


def _write(tmp_path, records):
    path = tmp_path / "samples.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def _specs(family, n, first=0):
    return [build_spec("train", 10_000 + first + k, family) for k in range(n)]


def test_only_answers_that_stop_and_pass_the_current_verifier_pass(tmp_path):
    spec = _specs("count", 1)[0]
    gold = spec["gold_svg"]
    answers = [_answer(gold), _answer(gold, finish="length"), _answer(_BROKEN), _answer(_missing_one(gold))]
    (row,), counts = load_rows(_write(tmp_path, [_record(spec, answers)]))
    scored = row["completions"]
    assert [a["all_passed"] for a in scored] == [True, False, False, False]  # stored all_passed=True is not trusted
    assert counts["passed_before"] == 4 and counts["passed_after"] == 1
    assert scored[2]["reward"] == 0.0


def test_a_prompt_the_seed_no_longer_builds_raises(tmp_path):
    spec = _specs("count", 1)[0]
    with pytest.raises(ValueError, match="another prompt"):
        load_rows(_write(tmp_path, [_record({**spec, "prompt": "draw a cat"}, [_answer(spec["gold_svg"])])]))


def test_rows_hold_at_most_two_distinct_passes_shortest_first_and_no_failure(tmp_path):
    spec = _specs("count", 1)[0]
    gold = spec["gold_svg"]
    longer, longest = gold.replace("<svg ", "<svg  ", 1), gold.replace("<svg ", "<svg   ", 1)
    answers = [_answer(longest), _answer(_BROKEN, tokens=1), _answer(gold), _answer(gold), _answer(longer)]
    samples, _ = load_rows(_write(tmp_path, [_record(spec, answers)]))
    rows, counts = imitation_rows(samples)
    assert [r["messages"][1]["content"] for r in rows] == [gold, longer]
    assert rows[0]["messages"][0] == {"role": "user", "content": spec["prompt"]}
    assert counts["count"]["answers"] == 2 and counts["count"]["golds"] == 0


def test_a_spec_with_no_pass_gives_its_gold_only_when_asked(tmp_path):
    spec = _specs("row", 1)[0]
    samples, _ = load_rows(_write(tmp_path, [_record(spec, [_answer(_BROKEN), _answer(spec["gold_svg"], "length")])]))
    rows, counts = imitation_rows(samples)
    assert [r["messages"][1]["content"] for r in rows] == [spec["gold_svg"]]
    assert counts["row"]["golds"] == 1
    assert imitation_rows(samples, gold_for_misses=False)[0] == []


def test_the_family_cap_balances_families_and_drops_second_answers_first(tmp_path):
    count, row = _specs("count", 3), _specs("row", 2, first=100)
    records = [
        _record(s, [_answer(s["gold_svg"]), _answer(s["gold_svg"].replace("<svg ", "<svg  ", 1))]) for s in count
    ]
    records += [_record(s, [_answer(_BROKEN)]) for s in row]
    samples, _ = load_rows(_write(tmp_path, records))
    rows, counts = imitation_rows(samples)  # count: 6 rows uncapped, row: 2 golds
    assert counts["count"]["rows"] == counts["row"]["rows"] == 2
    assert counts["count"]["capped"] == 4
    prompts = [r["messages"][0]["content"] for r in rows]
    assert prompts.count(count[0]["prompt"]) == prompts.count(count[1]["prompt"]) == 1  # first answers of two specs
    rows, counts = imitation_rows(samples, family_cap=5)
    assert counts["count"]["rows"] == 5 and counts["row"]["rows"] == 2
    assert {r["messages"][0]["content"] for r in rows} >= {s["prompt"] for s in count}  # every spec before seconds


def test_build_refuses_eval_specs_and_writes_rows(tmp_path, capsys):
    spec = build_spec("eval", 7, "count")
    with pytest.raises(ValueError, match="train specs only"):
        main(
            [
                "build",
                str(_write(tmp_path, [_record(spec, [_answer(spec["gold_svg"])])])),
                "--out",
                str(tmp_path / "x"),
            ]
        )
    spec = _specs("count", 1)[0]
    out = tmp_path / "train.jsonl"
    main(["build", str(_write(tmp_path, [_record(spec, [_answer(spec["gold_svg"])])])), "--out", str(out)])
    assert [json.loads(line)["messages"][1]["content"] for line in out.read_text().splitlines()] == [spec["gold_svg"]]
    assert "1 rows" in capsys.readouterr().out


def test_pass_on_top_needs_every_top_answer_to_pass():
    passing, failing = {"all_passed": True, "reward": 0.8}, {"all_passed": False, "reward": 0.9}
    assert not pass_on_top([passing, failing], 0.0)
    assert pass_on_top([passing, failing], 0.5)
    assert not pass_on_top([passing, {"all_passed": False, "reward": 0.8}], 0.0)  # a tie at the top with a failure


def test_report_counts_ranked_groups_and_their_top():
    def group(family, flags, rewards):
        answers = [{"all_passed": p, "reward": r} for p, r in zip(flags, rewards, strict=True)]
        return {"family": family, "completions": answers}

    groups = [
        group("count", [True, False], [0.8, 0.9]),  # ranked, a failure on top
        group("count", [True, False], [0.9, 0.5]),  # ranked, the pass on top
        group("count", [True, True], [0.9, 0.9]),  # all pass, tied, not ranked
        group("row", [False, False], [0.3, 0.3]),  # tied, no pass
    ]
    report = family_report(groups)
    assert report["ALL"] == {
        "groups": 4,
        "with_pass": 3,
        "all_pass": 1,
        "tied": 2,
        "ranked": 2,
        "top_is_pass": {0.0: 0.5, 0.5: 1.0},
    }
    assert report["row"]["top_is_pass"] == {0.0: None, 0.5: None}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
