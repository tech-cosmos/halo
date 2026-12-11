"""s521: the ft-hf anchor PREREG rule, fixed before any read. Usage: python s521-rule.py <read dir> <overlap-70-72.jsonl>
<read dir> holds <model>-<set>/eval_rows.jsonl for base, current-s0..2, anchor-s0..2 and sets 70, 71, 72.
Pass (every constraint met, nothing stray) per spec; an arm's value per spec is the mean of its three seeds.
Paired bootstrap over specs as rounds.paired: random.Random(0), 2,000 resamples, 95% (means[50], means[-50]).
Rule 1: all 8 families, clean specs: anchor - current, lo > 0. Rule 2: symmetry + grid: anchor - base, not wholly
below 0 (hi >= 0). Rule 3 (guard) is read from the guard logs, not here. Every cell is printed either way."""

import json
import random
import statistics
import sys
from pathlib import Path

SETS = (70, 71, 72)
HELD_FAMILIES = {"symmetry", "grid"}
MODELS = ["base"] + [f"{arm}-s{s}" for arm in ("current", "anchor") for s in range(3)]

reads, overlap = Path(sys.argv[1]), Path(sys.argv[2])
clean = {x["id"]: x["clean"] for x in map(json.loads, overlap.read_text().splitlines())}
rows = {}  # model -> id -> row
for m in MODELS:
    rows[m] = {}
    for n in SETS:
        for r in map(json.loads, (reads / f"{m}-{n}" / "eval_rows.jsonl").read_text().splitlines()):
            rows[m][r["id"]] = r
ids = sorted(rows["base"])
if set(ids) != set(clean) or any(set(rows[m]) != set(ids) for m in MODELS):
    raise SystemExit("the reads and the overlap list hold different specs")
spec = {i: rows["base"][i] for i in ids}


def passed(m, i):
    return int(rows[m][i]["completions"][0]["all_passed"])


def arm(name, i):
    return passed(name, i) if name == "base" else statistics.fmean(passed(f"{name}-s{s}", i) for s in range(3))


def paired(before, after, keep, resamples=2000):
    d = [arm(after, i) - arm(before, i) for i in ids if keep(i)]
    rng = random.Random(0)
    picks = [rng.choices(range(len(d)), k=len(d)) for _ in range(resamples)]
    means = sorted(statistics.fmean(d[k] for k in pick) for pick in picks)
    return {"n": len(d), "mean": statistics.fmean(d), "lo": means[resamples // 40], "hi": means[-resamples // 40]}


CELLS = {
    "all 8": lambda i: True,
    "trained families, seen canvases": lambda i: spec[i]["family"] not in HELD_FAMILIES and not spec[i]["held_out"],
    "trained families, held canvas": lambda i: spec[i]["family"] not in HELD_FAMILIES and spec[i]["held_out"],
    "held families": lambda i: spec[i]["family"] in HELD_FAMILIES,
}
print("PASS RATE per model and cell (all specs | clean specs)")
for m in MODELS:
    line = []
    for name, keep in CELLS.items():
        full = [passed(m, i) for i in ids if keep(i)]
        cl = [passed(m, i) for i in ids if keep(i) and clean[i]]
        line.append(f"{name} {statistics.fmean(full):.3f}|{statistics.fmean(cl):.3f}")
    print(f"  {m:11s} " + "  ".join(line))
print("PER FAMILY pass, all specs")
for f in dict.fromkeys(spec[i]["family"] for i in ids):
    print(f"  {f:12s} " + " ".join(f"{m} {statistics.fmean(passed(m, i) for i in ids if spec[i]['family'] == f):.3f}" for m in MODELS))
print("PAIRED (mean [lo, hi], n)")
for name, keep in CELLS.items():
    for before, after in (("current", "anchor"), ("base", "anchor"), ("base", "current")):
        for label, k in (("clean", lambda i, keep=keep: keep(i) and clean[i]), ("all", keep)):
            p = paired(before, after, k)
            print(f"  {name:32s} {after}-{before:8s} {label:5s} {p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] n {p['n']}")
r1 = paired("current", "anchor", lambda i: clean[i])
r2 = paired("base", "anchor", lambda i: spec[i]["family"] in HELD_FAMILIES and clean[i])
print("RULE 1", "PASS" if r1["lo"] > 0 else "FAIL", json.dumps(r1))
print("RULE 2", "PASS" if r2["hi"] >= 0 else "FAIL", json.dumps(r2))
print("RULE 3 from the guard logs: PASS only if no area's interval is wholly below 0 on every anchor seed")
