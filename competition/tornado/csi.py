"""Critical success index (CSI = hits / (hits + false alarms + misses)) of tornado against every other sample, the
TorNet paper's threshold score, at a threshold picked on validation rows only, with an interval that resamples whole
storm episodes of the test rows (as metrics.py does). Standard library only.

Usage: python csi.py <val-base> <val-tuned> <test-base> <test-tuned>   (each a predictions.jsonl of eval.py)
"""

import json
import random
import sys
from collections import defaultdict

BOOTSTRAP = 1000
# Class mix of the TRAIN partition pool the rows were drawn from (plan.json), used to re-weight the balanced
# validation rows toward a natural mix without reading anything from the test split.
TRAIN_POOL = {"TOR": 11348, "WRN": 50855, "NUL": 100890}


def _read(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _counts(rows: list[dict], threshold: float, weight: dict[str, float] | None = None) -> tuple[float, float, float]:
    hits = false_alarms = misses = 0.0
    for r in rows:
        w = weight[r["category"]] if weight else 1.0
        flagged = r["p_tornado"] >= threshold
        if flagged and r["label"]:
            hits += w
        elif flagged:
            false_alarms += w
        elif r["label"]:
            misses += w
    return hits, false_alarms, misses


def _csi(counts: tuple[float, float, float]) -> float:
    return counts[0] / sum(counts) if sum(counts) else float("nan")


def _interval(values: list[float]) -> list[float]:
    values = sorted(values)
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]


def best_threshold(rows: list[dict], weight: dict[str, float] | None = None) -> tuple[float, float]:
    """(threshold, CSI) maximizing CSI over the rows' own scores; a tie keeps the highest threshold."""
    best = (float("nan"), -1.0)
    for t in sorted({r["p_tornado"] for r in rows}, reverse=True):
        score = _csi(_counts(rows, t, weight))
        if score > best[1]:
            best = (t, score)
    return best


def paired_csi(base: list[dict], tuned: list[dict], thresholds: dict[str, float], seed: int = 0) -> dict:
    """CSI per side at its threshold and the paired difference, with 95% episode-bootstrap intervals."""
    sides = {"base": base, "tuned": tuned}
    if {r["filename"] for r in base} != {r["filename"] for r in tuned}:
        raise ValueError("the two prediction files hold different samples")
    per_episode = {}
    for name, rows in sides.items():
        table = defaultdict(lambda: [0, 0, 0])
        for r in rows:
            flagged = r["p_tornado"] >= thresholds[name]
            slot = table[r["episode_id"]]
            if flagged or r["label"]:
                slot[0 if flagged and r["label"] else 1 if flagged else 2] += 1
        per_episode[name] = table
    episodes = sorted({r["episode_id"] for r in base})
    rng = random.Random(seed)
    draws = {"base": [], "tuned": [], "difference": []}
    for _ in range(BOOTSTRAP):
        sample = [episodes[rng.randrange(len(episodes))] for _ in episodes]
        score = {}
        for name, table in per_episode.items():
            score[name] = _csi(tuple(sum(table[e][k] for e in sample if e in table) for k in range(3)))
            draws[name].append(score[name])
        draws["difference"].append(score["tuned"] - score["base"])

    out = {}
    for name, rows in sides.items():
        counts = _counts(rows, thresholds[name])
        out[name] = {
            "threshold": thresholds[name],
            "csi": _csi(counts),
            "interval": _interval(draws[name]),
            "hits": int(counts[0]),
            "false_alarms": int(counts[1]),
            "misses": int(counts[2]),
        }
    out["difference"] = {"value": out["tuned"]["csi"] - out["base"]["csi"], "interval": _interval(draws["difference"])}
    return out


def main(val_base: str, val_tuned: str, test_base: str, test_tuned: str) -> None:
    val = {"base": _read(val_base), "tuned": _read(val_tuned)}
    test = {"base": _read(test_base), "tuned": _read(test_tuned)}
    mix = {c: sum(r["category"] == c for r in val["base"]) / len(val["base"]) for c in TRAIN_POOL}
    pool = sum(TRAIN_POOL.values())
    reweight = {c: TRAIN_POOL[c] / pool / mix[c] for c in TRAIN_POOL}
    report = {}
    for rule, weight in (("val", None), ("val_train_mix", reweight)):
        picked = {name: best_threshold(rows, weight) for name, rows in val.items()}
        report[rule] = {
            "val_csi": {name: p[1] for name, p in picked.items()},
            "test": paired_csi(test["base"], test["tuned"], {name: p[0] for name, p in picked.items()}),
        }
    # A ceiling, not a result: the threshold is picked on the test rows themselves.
    report["test_picked_ceiling"] = {name: best_threshold(rows)[1] for name, rows in test.items()}
    print(json.dumps(report, indent=1))  # noqa: T201


if __name__ == "__main__":
    main(*sys.argv[1:5])
