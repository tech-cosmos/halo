"""s521 (PREREG item 2, $0, CPU): mark every spec of final sets 70-72 clean or not against the three seeds' trained
SVG warm-up specs (the entry's draws). Run from competition/svg of the branch tip:
  python s521-overlap70.py <out dir>
Rebuilds each seed's warm-up train.jsonl exactly as rounds.py does (entry flags: --train-split train-wide,
--warmup-steps 2400, --eval-sets empty) and refuses unless its sha256 is the entry's, so the index is the trained specs.
Writes <out>/overlap-70-72.jsonl (one line per spec: set, index, family, match) and prints the counts."""

import hashlib
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from generator import FAMILIES, eval_specs
from overlap import OverlapIndex
from rounds import build_parser, reported_eval_index, warmup_rows, warmup_specs

DRAW_SHA = {0: "4d8c3c0c", 1: "677fb687", 2: "8f400048"}
SETS = (70, 71, 72)



def draw(seed):
    """(seed, train.jsonl sha256, trained specs) of run `seed`'s warm-up, as rounds.py builds it."""
    args = build_parser().parse_args(
        ["--out", "/nonexistent", "--seed", str(seed), "--train-split", "train-wide", "--warmup-steps", "2400",
         "--rounds", "0", "--eval-sets"]
    )
    eval_index = reported_eval_index(args)
    _, specs = warmup_specs(seed, 2400, "train-wide")
    rows = warmup_rows(specs, eval_index)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    trained = [s for s in specs if eval_index.match(s) not in ("exact", "near")]
    assert len(trained) == len(rows)
    return seed, len(specs), hashlib.sha256(text.encode()).hexdigest(), trained


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
trained = []
with Pool(3) as pool:
    for seed, n, sha, specs in pool.map(draw, DRAW_SHA):
        print(f"seed {seed}: specs {n} trained {len(specs)} train.jsonl sha256 {sha}", flush=True)
        if not sha.startswith(DRAW_SHA[seed]):
            raise SystemExit(f"seed {seed}: draw sha {sha[:8]} is not the entry's {DRAW_SHA[seed]}")
        trained += specs

index = OverlapIndex(trained)
lines, counts = [], {n: {f: Counter() for f in FAMILIES} for n in SETS}
for n in SETS:
    for i, spec in enumerate(eval_specs(n, 25)):
        match = index.match(spec)
        counts[n][spec["family"]][match] += 1
        lines.append({"set": n, "index": i, "id": spec["id"], "family": spec["family"], "match": match,
                      "clean": match not in ("exact", "near")})
text = "".join(json.dumps(x) + "\n" for x in lines)
(out / "overlap-70-72.jsonl").write_text(text)
print("index specs", len(trained))
for n in SETS:
    print(f"set {n}: family n exact near structure")
    for f, c in counts[n].items():
        print(f"  {f:12s} {c.total():4d} {c['exact']:4d} {c['near']:4d} {c['structure']:4d}")
bad = [x for x in lines if not x["clean"]]
print("NOT CLEAN", len(bad), "of", len(lines), "by family", dict(Counter(x["family"] for x in bad)))
print("overlap-70-72.jsonl sha256", hashlib.sha256(text.encode()).hexdigest())
