"""Every reported number, recomputed from the raw eval files: rates with 95% intervals, and paired differences against the base.

Math is scored two ways: the last number in the reply (eval.py's own score) and the final answer the reply commits to, as
extracted by extract_math.py. Tool rows whose user prompt also appears in tool_train.jsonl are reported apart."""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rate_ci(xs, n_boot=10000, seed=0):
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    boots = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n_boot))
    return m, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def paired_ci(a, b, n_boot=10000, seed=0):
    """Mean of b - a over shared ids, with a bootstrap interval over ids."""
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    return rate_ci(d, n_boot, seed)


def foreign_letters(text):
    """True when the reply holds a letter from a non-Latin script (stray tokens such as Kannada or CJK in an English reply)."""
    return any(ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in text or "")


def committed(row):
    try:
        return abs(float(re.sub(r"[^\d.\-]", "", row["extracted"])) - float(row["gold"].replace(",", ""))) < 1e-6
    except ValueError:
        return False


def scores(eval_file, extracted, leaked):
    rows = json.load(open(eval_file))["rows"]
    ok = lambda r: str(r["ok"]) == "True"
    out = {"math_last": {r["id"]: ok(r) for r in rows if r["task"] == "math"},
           "tool_all": {r["id"]: ok(r) for r in rows if r["task"] == "tool"},
           "tool_clean": {r["id"]: ok(r) for r in rows if r["task"] == "tool" and r["id"] not in leaked},
           "slang": {r["id"]: ok(r) for r in rows if r["task"] == "slang"},
           "slang_foreign_script": {r["id"]: foreign_letters(r["reply"]) for r in rows if r["task"] == "slang"}}
    if extracted:
        out["math_committed"] = {r["id"]: committed(r) for r in extracted["rows"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="JSON: {label: {model: [[eval_file, extracted_file_or_null], ...one per read], ...}, ...}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    train_users = {json.loads(l)["user"] for l in open(HERE / "tool_train.jsonl")}
    leaked = {json.loads(l)["id"] for l in open(HERE / "tool_eval.jsonl") if json.loads(l)["user"] in train_users}
    report = {"tool_rows_shared_with_train": len(leaked), "runs": {}}
    for label, models in json.load(open(args.runs)).items():
        sc = {}
        for model, reads in models.items():
            per_read = [scores(f, json.load(open(ext))[Path(f).name] if ext else None, leaked) for f, ext in reads]
            # repeats: each item's score is its mean over the reads, so intervals resample items, not reads
            sc[model] = {k: {i: sum(r[k][i] for r in per_read) / len(per_read) for i in per_read[0][k]} for k in per_read[0]}
            sc[model]["_per_read"] = {k: [round(sum(r[k].values()) / len(r[k]), 3) for r in per_read] for k in per_read[0]}
        run = {}
        for model, s in sc.items():
            per_read = s.pop("_per_read")
            run[model] = {k: dict(zip(("mean", "lo", "hi"), (round(x, 3) for x in rate_ci([float(v) for v in d.values()]))), n=len(d), reads=per_read[k]) for k, d in s.items()}
            if model != "base" and "base" in sc:
                run[model]["vs_base"] = {k: dict(zip(("diff", "lo", "hi"), (round(x, 3) for x in paired_ci({i: float(v) for i, v in sc["base"][k].items()}, {i: float(v) for i, v in d.items()}))))
                                         for k, d in s.items() if k in sc["base"]}
        report["runs"][label] = run
    json.dump(report, open(args.out, "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
