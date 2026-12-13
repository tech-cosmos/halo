"""Ask an LLM which final number each math reply gives, then score against gold (fairer than last-number for slang replies)."""
import asyncio, json, os, re, sys
from openai import AsyncOpenAI
client = AsyncOpenAI()
sem = asyncio.Semaphore(32)
PROMPT = ("Question:\n{q}\n\nReply:\n{r}\n\nWhat final numeric answer to the question does the reply commit to? "
          "Ignore other numbers it mentions. Answer with the number only, or NONE if it gives no answer.")
async def one(row):
    async with sem:
        for _ in range(3):
            try:
                m = await client.chat.completions.create(model="gpt-6.3-astra", reasoning_effort="low", max_completion_tokens=2000,
                                                         messages=[{"role": "user", "content": PROMPT.format(q=row["question"], r=row["reply"])}])
                return (m.choices[0].message.content or "").strip()
            except Exception as e:
                err = e
        return f"ERROR {err}"
def same(a, gold):
    try:
        return abs(float(re.sub(r"[^\d.\-]", "", a)) - float(gold.replace(",", ""))) < 1e-6
    except ValueError:
        return False
async def main():
    out = {}
    for name in sys.argv[1:]:
        rows = [r for r in json.load(open(name))["rows"] if r["task"] == "math"]
        got = await asyncio.gather(*(one(r) for r in rows))
        out[name] = {"judged": sum(same(g, r["answer"]) for g, r in zip(got, rows)), "n": len(rows), "errors": sum(g.startswith("ERROR") for g in got),
                     "rows": [{"id": r["id"], "gold": r["answer"], "extracted": g} for g, r in zip(got, rows)]}
        print(name, out[name]["judged"], "/", out[name]["n"], "errors", out[name]["errors"], flush=True)
    json.dump(out, open(os.environ.get("EXTRACT_OUT", "math_extracted.json"), "w"), indent=1)
asyncio.run(main())
