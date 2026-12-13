"""Gen Z / Alpha slang dataset: Sonnet (claude -p, subscription) labels plain answers as slang texts, checks them, exports DPO/SFT rows.

  python3 pipeline.py label  --in questions.jsonl --out labeled.jsonl [--target N] [--threads 6]
  python3 pipeline.py export --labeled labeled.jsonl --outdir DIR

questions.jsonl rows: {"id", "prompt", "plain"?}; a missing plain answer is written by Sonnet first.
"""
import argparse
import json
import os
import random
import time
import urllib.request
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RULES = (Path(__file__).resolve().parent / "rules.md").read_text()
MODEL = "sonnet"
BACKEND = os.environ.get("GENZ_BACKEND", "claude")  # claude: `claude -p` on the subscription; openai: chat completions API
OPENAI_MODEL = os.environ.get("GENZ_OPENAI_MODEL", "gpt-6.3-astra")
OPENAI_EFFORT = os.environ.get("GENZ_OPENAI_EFFORT", "medium")
MAX_WORDS = 70
WORD_SLACK = 10  # the check allows a little over the limit the prompt states
ATTEMPTS = 3
ABBREVS = ["ngl", "fr", "ong", "on god", "no cap", "tbh", "idk", "imo", "istg", "rn", "lowk", "highk", "deadass", "bruh", "lmao", "iykyk", "smh"]
SLANG = ["mogging", "cooked", "mid", "chopped", "washed", "ate", "unc", "twin", "NPC", "locked in", "aura", "glazing", "crash out",
         "rage bait", "clocked", "delulu", "the ick", "brainrot", "W", "L"]
OPENERS = ["no opener, straight into the answer", "a reaction opener", "a stance-word opener", "a verdict on the topic first, then the facts"]
ATTITUDES = ["hyped", "deadpan / unbothered", "chaotic", "roasting the topic"]
CONSTRUCTIONS = ['Use one "___ ahh ___" phrase.', 'Use "type shi" once.', 'Use one "___ ahh ___" phrase and "type shi" once.', ""]

PLAIN = "Answer correctly and concisely, in at most 110 words, plain prose, no lists. Output only the answer.\n\nQuestion: {q}"
LABEL = """{rules}

---
Follow the rules above. For this reply use: {opener}; attitude: {attitude}; {texts}.
Use at least 3 of these abbreviations: {abbrevs}. Use at least 2 of these slang terms, only where the meaning fits: {slang}.
{constructions}
Hard limit: {max_words} words. Keep only the facts that matter most.
{retry}
Question: {q}

Correct answer to rewrite: {plain}

Output only the text message(s), nothing else."""
VERIFY = """You check a slang rewrite of a correct answer. Slang meanings: {glossary}. "type shi" = "that kind of thing"; "X ahh Y" = mock-intensifier roasting Y.

Question: {q}
Correct answer: {plain}
Rewrite: {reply}

facts_ok is false if the rewrite adds any fact, number, name or date not in the correct answer, contradicts it, or drops what the question asked for.
slang_ok is false if any slang term or abbreviation is used with the wrong meaning, or a phrase makes no sense.
Reply with JSON only: {{"facts_ok": true/false, "slang_ok": true/false, "problems": ["short reason", ...]}}"""
GLOSSARY = re.search(r"## 5\. Slang.*?(?=\n## )", RULES, re.S).group(0)
STRUCTURE = re.compile(r"(?m)^\s*([-*•]|\d+[.)])\s|\*\*|^#")


def llm(prompt):
    return openai_chat(prompt) if BACKEND == "openai" else claude(prompt)


def openai_chat(prompt, attempts=4):
    body = json.dumps({"model": OPENAI_MODEL, "messages": [{"role": "user", "content": prompt}],
                       "reasoning_effort": OPENAI_EFFORT, "max_completion_tokens": 8000}).encode()
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body,
                                 headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return (json.load(r)["choices"][0]["message"]["content"] or "").strip() or None
        except Exception:  # noqa: BLE001 - rate limits and transient errors; the row fails as empty after the last try
            time.sleep(5 * 2 ** i)
    return None


def claude(prompt):
    p = subprocess.run(["claude", "-p", "--model", MODEL, "--settings", '{"disableAllHooks": true}'],
                       input=prompt, capture_output=True, text=True, timeout=300, cwd="/private/tmp")
    return p.stdout.strip() or None


def has(term, text):
    return re.search(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])", text) is not None


def code_check(reply):
    """Rule breaks code can see; empty if none."""
    if not reply:
        return ["empty"]
    t, why = reply.lower(), []
    if STRUCTURE.search(reply):
        why.append("structure")
    if len(reply.split()) > MAX_WORDS + WORD_SLACK:
        why.append("length")
    if sum(has(a, t) for a in ABBREVS) < 2:
        why.append("abbreviations")
    if sum(has(w, t) for w in SLANG) < 1:
        why.append("slang")
    return why


def model_check(q, plain, reply):
    text = llm(VERIFY.format(glossary=GLOSSARY, q=q, plain=plain, reply=reply)) or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        v = {}
    if "facts_ok" not in v:
        return ["verify_unparsed"]
    return [f"{k}: {'; '.join(v.get('problems') or [])}" for k in ("facts_ok", "slang_ok") if not v.get(k)]


def label(row):
    rnd = random.Random(row["id"])
    n = rnd.choice([1, 1, 2, 3])
    style = {"opener": rnd.choice(OPENERS), "attitude": rnd.choice(ATTITUDES),
             "texts": "one message" if n == 1 else f"{n} separate texts on their own lines",
             "abbrevs": ", ".join(rnd.sample(ABBREVS, 5)), "slang": ", ".join(rnd.sample(SLANG, 5)),
             "constructions": rnd.choice(CONSTRUCTIONS), "max_words": MAX_WORDS}
    plain = row.get("plain") or llm(PLAIN.format(q=row["prompt"]))
    reply, fails, retry = None, ["no_plain"], ""
    for attempt in range(1, ATTEMPTS + 1) if plain else ():
        reply = llm(LABEL.format(rules=RULES, q=row["prompt"], plain=plain, retry=retry, **style))
        fails = code_check(reply) or model_check(row["prompt"], plain, reply)
        if not fails:
            break
        retry = f"A previous draft was rejected for: {'; '.join(fails)}. Avoid that.\n"
    return {"id": row["id"], "prompt": row["prompt"], "plain": plain, "slang": reply, "fails": fails, "style": style}


def cmd_label(a):
    """Label questions in order, in chunks, until --target rows pass (or the questions run out); resumable."""
    out = Path(a.out)
    res = [json.loads(l) for l in open(out)] if out.exists() else []
    done = {r["id"] for r in res}
    todo = [r for r in map(json.loads, open(a.inp)) if r["id"] not in done]
    passed = sum(not r["fails"] for r in res)
    with open(out, "a") as f, ThreadPoolExecutor(a.threads) as ex:
        while todo and (a.target is None or passed < a.target):
            chunk, todo = todo[:a.threads * 4], todo[a.threads * 4:]
            for r in ex.map(label, chunk):
                f.write(json.dumps(r) + "\n"); f.flush()
                res.append(r); passed += not r["fails"]
            print(f"labeled {len(res)} | passing {passed}", flush=True)
            if sum(r["fails"] == ["empty"] for r in res[-len(chunk):]) == len(chunk):
                raise SystemExit("every reply in the last chunk was empty: claude -p is failing (usage limit?)")
    print(f"rows {len(res)} | pass {sum(not r['fails'] for r in res)} | fail reasons {Counter(x.split(':')[0] for r in res for x in r['fails'])}")


def cmd_export(a):
    rows = [r for r in map(json.loads, open(a.labeled)) if not r["fails"]]
    d = Path(a.outdir); d.mkdir(parents=True, exist_ok=True)
    with open(d / "dpo.jsonl", "w") as dpo, open(d / "sft.jsonl", "w") as sft:
        for r in rows:
            user = [{"role": "user", "content": r["prompt"]}]
            dpo.write(json.dumps({"prompt": user, "chosen": [{"role": "assistant", "content": r["slang"]}],
                                  "rejected": [{"role": "assistant", "content": r["plain"]}]}) + "\n")
            sft.write(json.dumps({"messages": user + [{"role": "assistant", "content": r["slang"]}]}) + "\n")
    print(f"exported {len(rows)} rows to {d}/dpo.jsonl and {d}/sft.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("label"); lb.add_argument("--in", dest="inp", required=True); lb.add_argument("--out", required=True)
    lb.add_argument("--target", type=int); lb.add_argument("--threads", type=int, default=6)
    ex = sub.add_parser("export"); ex.add_argument("--labeled", required=True); ex.add_argument("--outdir", required=True)
    a = ap.parse_args()
    {"label": cmd_label, "export": cmd_export}[a.cmd](a)
