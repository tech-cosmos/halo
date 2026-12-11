"""csi.py on hand-counted rows: the max-CSI threshold, its tie rule, the counts and the paired difference."""

from csi import best_threshold, paired_csi


def _row(name: str, p: float, label: int, episode: int, category: str = "") -> dict:
    return {
        "filename": name,
        "p_tornado": p,
        "label": label,
        "episode_id": episode,
        "category": category or ("TOR" if label else "NUL"),
    }


ROWS = [_row("a", 0.9, 1, 1), _row("b", 0.8, 0, 1), _row("c", 0.7, 1, 2), _row("d", 0.2, 0, 3), _row("e", 0.1, 1, 3)]


def test_best_threshold_counts_hits_false_alarms_and_misses():
    # t=.9: 1/(1+0+2); t=.8: 1/(1+1+2); t=.7: 2/(2+1+1); t=.2: 2/(2+2+1); t=.1: 3/(3+2+0) = .6, the best
    threshold, score = best_threshold(ROWS)
    assert threshold == 0.1
    assert abs(score - 3 / 5) < 1e-12


def test_best_threshold_keeps_the_highest_of_tied_thresholds():
    # t=.9 gives 1/(1+0+1) and t=.3 gives 2/(2+2+0): both 1/2; t=.5 and t=.4 are lower
    rows = [_row("a", 0.9, 1, 1), _row("b", 0.5, 0, 2), _row("c", 0.4, 0, 3), _row("d", 0.3, 1, 4)]
    assert best_threshold(rows) == (0.9, 0.5)


def test_best_threshold_weights_rows_by_category():
    weight = {"TOR": 1.0, "NUL": 10.0}  # a false alarm now weighs ten: t=.9 gives 1/3, t=.7 2/13, t=.1 3/23
    assert best_threshold(ROWS, weight)[0] == 0.9


def test_paired_csi_reports_counts_and_paired_difference_at_the_given_thresholds():
    tuned = [dict(r, p_tornado=1.0 - r["p_tornado"]) for r in ROWS]
    out = paired_csi(ROWS, tuned, {"base": 0.7, "tuned": 0.5})
    assert (out["base"]["hits"], out["base"]["false_alarms"], out["base"]["misses"]) == (2, 1, 1)
    assert (out["tuned"]["hits"], out["tuned"]["false_alarms"], out["tuned"]["misses"]) == (1, 1, 2)
    assert abs(out["difference"]["value"] - (1 / 4 - 2 / 4)) < 1e-12
    assert out["difference"]["interval"][0] <= out["difference"]["value"] <= out["difference"]["interval"][1]
