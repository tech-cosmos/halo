"""v3's math DPO pairs, by the rule tech-cosmos's fine-tune lane wrote (m80 on #13): code only, from v1's own samples.

Classes per sample final (g = gold, I = the solution's <<..=v>> values except the last and except g):
  C  last number == g and every number after the first g equals g      -> chosen (lowest sample index)
  C-loose  last == g but another number follows the first g             -> never used
  R1 g appears but the last number is not g                             -> never used (mostly commits to g)
  R2 g absent and the last number is in I (stopped short)               -> rejected, first choice
  R3 another wrong last number                                          -> rejected, second choice
  R4 no number                                                          -> rejected, third choice
Within a rejected class: nearest in characters to the chosen final, then lowest index. One pair per question; the 60
dev questions B holds back (Random(0) over the 153 train questions v1's SFT never saw) are excluded.

  python3 math_pairs_v3.py --samples ../v2/replay/v1_math_samples.jsonl --sft ../data/stage/sft.jsonl --out pairs_v3.jsonl"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "replay"
sys.path.insert(0, str(HERE))
from oss import NUMBER, same_number  # noqa: E402

CALC = re.compile(r"<<[^>]*=([^>]*)>>")
DEV_SIZE = 60


def numbers(text):
    return [n.replace(",", "").rstrip(".") for n in NUMBER.findall(text or "")]


def classify(final, gold, inter):
    nums = numbers(final)
    if not nums:
        return "R4"
    hits = [i for i, n in enumerate(nums) if same_number(n, gold)]
    if same_number(nums[-1], gold):
        return "C" if all(same_number(n, gold) for n in nums[hits[0]:]) else "C-loose"
    if hits:
        return "R1"
    return "R2" if any(same_number(nums[-1], v) for v in inter) else "R3"


def intermediates(solution, gold):
    vals = [v.strip().replace(",", "") for v in CALC.findall(solution)][:-1]
    return [v for v in vals if not same_number(v, gold)]


def dev_ids(train, sft_questions):
    unseen = [r["id"] for r in train if r["question"] not in sft_questions]
    return set(random.Random(0).sample(unseen, DEV_SIZE))


def build(samples, train, sft_questions):
    by_id = {}
    for s in samples:
        by_id.setdefault(s["id"], []).append(s)
    dev, pairs, counts = dev_ids(train, sft_questions), [], {}
    for r in train:
        if r["id"] in dev or r["id"] not in by_id:
            continue
        inter = intermediates(r["solution"], r["answer"])
        ss = sorted(by_id[r["id"]], key=lambda s: s["sample"])
        cls = {s["sample"]: classify(s["final"], r["answer"], inter) for s in ss}
        chosen = next((s for s in ss if cls[s["sample"]] == "C"), None)
        if chosen is None:
            counts["no_C"] = counts.get("no_C", 0) + 1
            continue
        pool = next((p for p in ([s for s in ss if cls[s["sample"]] == c] for c in ("R2", "R3", "R4")) if p), None)
        if pool is None:
            counts["no_R"] = counts.get("no_R", 0) + 1
            continue
        width = len(chosen["final"])
        rejected = min(pool, key=lambda s: (abs(len(s["final"]) - width), s["sample"]))
        counts[cls[rejected["sample"]]] = counts.get(cls[rejected["sample"]], 0) + 1
        assert chosen["answer"] == r["answer"] == rejected["answer"]
        assert not any(same_number(n, r["answer"]) for n in numbers(rejected["final"]))
        assert chosen["final"] != rejected["final"]
        user = [{"role": "user", "content": r["question"]}]
        pairs.append({"id": r["id"], "prompt": user,
                      "chosen": [{"role": "assistant", "thinking": chosen["thinking"], "content": chosen["final"]}],
                      "rejected": [{"role": "assistant", "thinking": rejected["thinking"], "content": rejected["final"]}]})
    assert len({p["id"] for p in pairs}) == len(pairs) and not {p["id"] for p in pairs} & dev
    return pairs, counts, dev


def main(a):
    samples = [json.loads(l) for l in open(a.samples)]
    train = [json.loads(l) for l in open(HERE.parent / "v2" / "replay" / "math_train.jsonl")]  # the 420-question pool
    sft_questions = {json.loads(r["messages"])[0]["content"] for r in map(json.loads, open(a.sft))}
    pairs, counts, dev = build(samples, train, sft_questions)
    with open(a.out, "w") as f:
        f.writelines(json.dumps({k: p[k] for k in ("prompt", "chosen", "rejected")}) + "\n" for p in pairs)
    Path(a.out).with_suffix(".ids.json").write_text(json.dumps({"pairs": [p["id"] for p in pairs], "dev": sorted(dev)}, indent=1))
    print(f"pairs {len(pairs)} | {counts}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
