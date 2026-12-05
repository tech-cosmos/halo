"""Anchor rows for the SVG warm-up: the base model's own greedy replies to general prompts.

Mixed into the SVG draw, they hold the adapter to answering off-task as the base does: tool calls, short formats,
constrained chat and worked arithmetic. Prompts come from this file's seeded builders or from train splits, and a
prompt sharing a GUARD_NGRAM-word run with any item of the guard's sources is dropped (`GuardOverlap`).
Run: python competition/svg/anchors.py --out <dir>
"""

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from general_tasks import MISTRAL_CALL, SOURCES
from huggingface_hub import hf_hub_download
from sample import CHAT_TEMPLATE, MODEL, REVISION
from textgen import Chat, ChatGenerator

ANCHOR_SEED = 20261205
TRAIN_SOURCES = {
    "openai/gsm8k": SOURCES["openai/gsm8k"],
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "databricks/databricks-dolly-15k": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
}
# Prompts built per family; replies cut at the cap or looping are dropped, so a little under these are kept.
FAMILY_SIZES = {"tools": 1300, "short": 1300, "chat": 1300, "math": 500}
MAX_NEW_TOKENS = {"tools": 512, "short": 256, "chat": 1024, "math": 1024}
GUARD_NGRAM = 10
# A run of 20 or more characters repeated four times in a row: the loops seen in the failed seed's replies.
LOOP = re.compile(r"(.{20,}?)\1{3,}", re.DOTALL)
MAX_CONTEXT_CHARS = 2000


def _fetch(repo: str, filename: str, revision: str) -> str:
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def _user(text: str, tools: list[dict] | None = None) -> Chat:
    return Chat([{"role": "user", "content": text}], tools)


# --- tools: a seeded library of functions, asked for directly, withheld, or beside an unrelated request ---


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def _string(description: str) -> dict:
    return {"type": "string", "description": description}


def _number(description: str) -> dict:
    return {"type": "number", "description": description}


CITIES = ["Lisbon", "Osaka", "Nairobi", "Toronto", "Santiago", "Krakow", "Hanoi", "Perth", "Bergen", "Austin"]
NAMES = ["Priya", "Tomasz", "Amara", "Kenji", "Lucia", "Omar", "Ingrid", "Mateo", "Leila", "Sam"]
TOOLS = {
    "get_forecast": (
        _tool(
            "get_forecast",
            "Weather forecast for a city on a number of days ahead.",
            {"city": _string("City name"), "days_ahead": _number("0 for today, 1 for tomorrow, up to 7")},
            ["city", "days_ahead"],
        ),
        ["Will it rain in {city} in {n} days?", "What's the weather going to be like in {city} tomorrow?"],
    ),
    "convert_currency": (
        _tool(
            "convert_currency",
            "Convert an amount between two ISO currency codes at today's rate.",
            {"amount": _number("Amount to convert"), "source": _string("ISO code"), "target": _string("ISO code")},
            ["amount", "source", "target"],
        ),
        ["How much is {n}0 euros in Japanese yen right now?", "Convert {n}00 Canadian dollars to US dollars."],
    ),
    "find_flights": (
        _tool(
            "find_flights",
            "Search direct flights between two cities on a date (YYYY-MM-DD).",
            {"origin": _string("Departure city"), "destination": _string("Arrival city"), "date": _string("Date")},
            ["origin", "destination", "date"],
        ),
        [
            "Find me a flight from {city} to {city2} on 2027-0{n}-1{n}.",
            "Any direct flights {city} to {city2} on 2027-01-2{n}?",
        ],
    ),
    "send_email": (
        _tool(
            "send_email",
            "Send a short email.",
            {"to": _string("Recipient address"), "subject": _string("Subject line"), "body": _string("Message")},
            ["to", "subject", "body"],
        ),
        [
            "Email {name_lower}@example.org that the meeting moves to {n} pm, subject 'Meeting time'.",
            "Send {name_lower}@example.com a note titled 'Thanks' saying thank you for the help.",
        ],
    ),
    "add_calendar_event": (
        _tool(
            "add_calendar_event",
            "Add an event to the user's calendar.",
            {"title": _string("Event title"), "date": _string("YYYY-MM-DD"), "time": _string("HH:MM, 24-hour")},
            ["title", "date", "time"],
        ),
        [
            "Put 'Dentist' in my calendar on 2027-02-0{n} at 09:30.",
            "Schedule lunch with {name} on 2027-03-1{n} at 12:00.",
        ],
    ),
    "stock_quote": (
        _tool(
            "stock_quote",
            "Latest price of a listed company by ticker symbol.",
            {"ticker": _string("Ticker symbol, e.g. AAPL")},
            ["ticker"],
        ),
        ["What's MSFT trading at?", "Give me the current share price of NVDA."],
    ),
    "translate_text": (
        _tool(
            "translate_text",
            "Translate text into a target language.",
            {"text": _string("Text to translate"), "language": _string("Target language name")},
            ["text", "language"],
        ),
        [
            "Translate 'Where is the train station?' into Portuguese.",
            "How do you say 'good night, {name}' in Japanese?",
        ],
    ),
    "unit_convert": (
        _tool(
            "unit_convert",
            "Convert a quantity between units of the same kind.",
            {"value": _number("Quantity"), "from_unit": _string("Unit"), "to_unit": _string("Unit")},
            ["value", "from_unit", "to_unit"],
        ),
        ["Convert {n}2 miles to kilometres using the tool.", "How many ounces are {n}50 grams?"],
    ),
    "search_restaurants": (
        _tool(
            "search_restaurants",
            "Find restaurants in a city, optionally by cuisine.",
            {"city": _string("City"), "cuisine": _string("Cuisine, optional")},
            ["city"],
        ),
        ["Find a Thai restaurant in {city}.", "Where can I eat in {city} tonight?"],
    ),
    "timezone_now": (
        _tool(
            "timezone_now",
            "Current local time in a city.",
            {"city": _string("City")},
            ["city"],
        ),
        ["What time is it in {city} right now?", "Is it night in {city} at the moment?"],
    ),
    "set_timer": (
        _tool(
            "set_timer",
            "Start a countdown timer.",
            {"minutes": _number("Length in minutes"), "label": _string("Label, optional")},
            ["minutes"],
        ),
        ["Set a {n}5 minute timer for the pasta.", "Start a timer for {n} minutes."],
    ),
    "package_status": (
        _tool(
            "package_status",
            "Delivery status of a parcel by tracking number.",
            {"tracking_number": _string("Tracking number")},
            ["tracking_number"],
        ),
        ["Where is my parcel? Tracking number ZX{n}4821{n}.", "Check the status of shipment 99{n}0{n}12."],
    ),
}
OFF_TOOL_REQUESTS = [
    "Write two lines of verse about a lighthouse.",
    "Why is the sky blue? Keep it short.",
    "What is 17 times 23?",
    "Suggest three names for a grey cat.",
    "Explain what a prime number is to a ten-year-old.",
    "Summarize the plot of Romeo and Juliet in one sentence.",
    "Is a tomato a fruit or a vegetable?",
    "Give me a tip for remembering people's names.",
    "What does a compiler do?",
    "Rewrite this more politely: 'Send me the file now.'",
]


def _tool_chats(count: int, rng: random.Random) -> list[Chat]:
    """70% ask for an offered tool, 20% ask for one that is withheld, 10% ask for something no tool does."""
    names = list(TOOLS)
    chats = []
    for _ in range(count):
        wanted = rng.choice(names)
        others = rng.sample([n for n in names if n != wanted], rng.randint(1, 3))
        roll = rng.random()
        offered = [wanted, *others] if roll < 0.7 else others
        rng.shuffle(offered)
        city, city2 = rng.sample(CITIES, 2)
        name = rng.choice(NAMES)
        fill = {"city": city, "city2": city2, "name": name, "name_lower": name.lower(), "n": rng.randint(2, 8)}
        request = rng.choice(TOOLS[wanted][1]).format(**fill) if roll < 0.9 else rng.choice(OFF_TOOL_REQUESTS)
        chats.append(_user(request, [TOOLS[n][0] for n in offered]))
    return chats


# --- short formats: one letter, one word, one number, one JSON object ---

LETTER_ASKS = [
    "Reply with nothing but the letter of your choice.",
    "Give just the option letter.",
    "Which option is right? Respond with a single letter.",
]
COUNTRIES = [
    "Kenya",
    "Peru",
    "Norway",
    "Vietnam",
    "Ghana",
    "Chile",
    "Egypt",
    "Poland",
    "Thailand",
    "Ireland",
    "Cuba",
    "Portugal",
    "Austria",
    "Greece",
    "Iran",
    "Nepal",
]
SYMBOLS = ["Fe", "Na", "K", "Ag", "Au", "Pb", "Sn", "Cu", "Hg", "He", "Ne", "Zn", "Ca", "Mg"]
OPPOSITES = [
    "ancient",
    "generous",
    "fragile",
    "shallow",
    "victory",
    "accept",
    "expand",
    "rigid",
    "scarce",
    "visible",
    "polite",
    "minor",
    "permanent",
    "arrival",
    "inferior",
    "sharp",
]
WORDS = [
    "elephant",
    "harmony",
    "quartz",
    "lantern",
    "bicycle",
    "mountain",
    "syllable",
    "orchestra",
    "jigsaw",
    "pepper",
]


def _letter_chat(row: dict, rng: random.Random) -> Chat:
    letters = "ABCDE"[: len(row["choices"]["text"])]
    style = rng.choice(["{l}) {t}", "({l}) {t}", "{l}: {t}"])
    options = "\n".join(
        style.format(l=letter, t=text) for letter, text in zip(letters, row["choices"]["text"], strict=True)
    )
    return _user(f"{row['question']}\n{options}\n\n{rng.choice(LETTER_ASKS)}")


def _word_chat(rng: random.Random) -> Chat:
    kind = rng.randrange(3)
    if kind == 0:
        return _user(f"What is the capital of {rng.choice(COUNTRIES)}? One word only.")
    if kind == 1:
        return _user(f"Which chemical element has the symbol {rng.choice(SYMBOLS)}? Reply with a single word.")
    return _user(f"Give the opposite of '{rng.choice(OPPOSITES)}' as one word, no explanation.")


def _number_chat(rng: random.Random) -> Chat:
    a, b = rng.randint(12, 99), rng.randint(3, 48)
    asks = [
        f"What is {a} times {b}? Reply with the number only.",
        f"Compute {a * b} minus {a + b}. Just the number.",
        f"How many letters does the word '{rng.choice(WORDS)}' have? Answer with a number and nothing else.",
        f"If a pack holds {b} pencils, how many pencils are in {a} packs? Number only.",
    ]
    return _user(rng.choice(asks))


def _json_chat(rng: random.Random) -> Chat:
    name, city, age = rng.choice(NAMES), rng.choice(CITIES), rng.randint(19, 70)
    sentences = [
        f"{name}, who is {age}, moved to {city} last spring.",
        f"Last year {name} turned {age - 1} and still lives in {city}.",
    ]
    return _user(
        'Return only a JSON object with the keys "name", "age" and "city" taken from this sentence:\n'
        f"{rng.choice(sentences)}"
    )


def _short_chats(count: int, rng: random.Random) -> list[Chat]:
    """Half multiple choice from ARC's train splits, the rest one word, one number or one JSON object."""
    arc = []
    for subset in ("ARC-Easy", "ARC-Challenge"):
        path = _fetch("allenai/ai2_arc", f"{subset}/train-00000-of-00001.parquet", TRAIN_SOURCES["allenai/ai2_arc"])
        arc.extend(pq.read_table(path).to_pylist())
    arc = [row for row in arc if 3 <= len(row["choices"]["text"]) <= 5]
    rng.shuffle(arc)
    letters = count // 2
    chats = [_letter_chat(row, rng) for row in arc[:letters]]
    builders = [_word_chat, _number_chat, _json_chat]
    chats.extend(builders[i % 3](rng) for i in range(count - letters))
    return chats


# --- chat: Dolly's human-written requests, most with a stated format constraint ---

CONSTRAINTS = [
    "Keep the answer under {n}0 words.",
    "Answer in exactly {n} bullet points.",
    "Write everything in lowercase letters.",
    "Do not use any commas in your reply.",
    "Finish with the sentence 'That is all.'",
    "Begin your reply with the word 'Sure'.",
    "Lay the answer out as a numbered list.",
    "Put a short title on the first line inside [[double brackets]].",
    "Use exactly {n} sentences.",
    "Split the reply into {n} paragraphs separated by blank lines.",
    "Write the answer in French.",
    "Reply in a single sentence.",
]


def _chat_chats(count: int, rng: random.Random) -> list[Chat]:
    """Dolly 15k requests (its only split is train), three in four followed by one of CONSTRAINTS."""
    repo = "databricks/databricks-dolly-15k"
    with open(_fetch(repo, "databricks-dolly-15k.jsonl", TRAIN_SOURCES[repo])) as f:
        rows = [json.loads(line) for line in f]
    rows = [row for row in rows if len(row["context"]) <= MAX_CONTEXT_CHARS]
    rng.shuffle(rows)
    chats = []
    for row in rows[:count]:
        text = row["instruction"].strip()
        if row["context"].strip():
            text = f"{text}\n\n{row['context'].strip()}"
        if rng.random() < 0.75:
            text = f"{text}\n\n{rng.choice(CONSTRAINTS).format(n=rng.randint(2, 5))}"
        chats.append(_user(text))
    return chats


# --- math: GSM8K train problems, worked step by step ---

MATH_ASKS = [
    "Work through it one step at a time, then write the final answer on its own last line after '####'.",
    "Show your working, and put the final number alone on the last line, preceded by '####'.",
    "Reason it out step by step before giving the answer.",
]


def _math_chats(count: int, rng: random.Random) -> list[Chat]:
    path = _fetch("openai/gsm8k", "main/train-00000-of-00001.parquet", TRAIN_SOURCES["openai/gsm8k"])
    rows = pq.read_table(path).to_pylist()
    rng.shuffle(rows)
    return [_user(f"{row['question']}\n\n{rng.choice(MATH_ASKS)}") for row in rows[:count]]


BUILDERS = {"tools": _tool_chats, "short": _short_chats, "chat": _chat_chats, "math": _math_chats}


def build_chats(family: str, count: int, seed: int) -> list[Chat]:
    """The family's prompts: the same for the same (family, count, seed) on every machine."""
    return BUILDERS[family](count, random.Random(f"{ANCHOR_SEED}:{seed}:{family}"))


# --- guard overlap ---


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(text: str, n: int = GUARD_NGRAM) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def guard_texts() -> list[str]:
    """Every item text of the guard's sources, the whole files and not only the drawn items."""
    texts = []
    gsm8k = pq.read_table(_fetch("openai/gsm8k", "main/test-00000-of-00001.parquet", SOURCES["openai/gsm8k"]))
    texts.extend(gsm8k.column("question").to_pylist())
    mmlu = pq.read_table(_fetch("cais/mmlu", "all/test-00000-of-00001.parquet", SOURCES["cais/mmlu"])).to_pylist()
    texts.extend(f"{row['question']} {' '.join(row['choices'])}" for row in mmlu)
    with open(_fetch("google/IFEval", "ifeval_input_data.jsonl", SOURCES["google/IFEval"])) as f:
        texts.extend(json.loads(line)["prompt"] for line in f)
    bfcl = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    for part in ("simple", "multiple", "irrelevance"):
        with open(_fetch(bfcl, f"BFCL_v3_{part}.json", SOURCES[bfcl])) as f:
            for row in map(json.loads, f):
                texts.extend(m["content"] for turn in row["question"] for m in turn if m["role"] == "user")
    return texts


class GuardOverlap:
    """Word GUARD_NGRAM-grams of the guard's texts; a chat whose messages share one with them overlaps.

    Tool declarations are left out: they come from TOOLS, and JSON keys alone would match BFCL's schemas."""

    def __init__(self, texts: list[str]):
        self._grams = set().union(*(_ngrams(text) for text in texts))

    def overlaps(self, chat: Chat) -> bool:
        return not self._grams.isdisjoint(_ngrams(" ".join(m["content"] for m in chat.messages)))


# --- replies to rows ---


def reply_message(text: str) -> dict | None:
    """The assistant message that renders back to `text`; None when a tool call's arguments are not a JSON object.

    `text` is decoded with special tokens kept, so Mistral's `[TOOL_CALLS]name[ARGS]{json}` calls show. The arguments
    stay the model's own JSON text, which the chat template writes as stored.
    """
    if MISTRAL_CALL not in text:
        return {"role": "assistant", "content": text}
    content, *chunks = text.split(MISTRAL_CALL)
    calls = []
    for chunk in chunks:
        name, marker, arguments = chunk.partition("[ARGS]")
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return None
        if not marker or not name or not isinstance(parsed, dict):
            return None
        calls.append({"type": "function", "function": {"name": name, "arguments": arguments}})
    return {"role": "assistant", "content": content, "tool_calls": calls}


def drop_reason(text: str, finish: str) -> str | None:
    """Why a reply is not kept: "cut" at the token cap, "loop" when a span repeats four times, else None."""
    if finish != "stop":
        return "cut"
    if LOOP.search(text):
        return "loop"
    return None


def anchor_row(chat: Chat, message: dict) -> dict:
    """A training row: the conversation, and the tool declarations as JSON text (null when none)."""
    return {"messages": [*chat.messages, message], "tools": json.dumps(chat.tools) if chat.tools else None}


def _family_rows(generator, family, chats, batch_size, overlap):
    """Generate the family's replies; return its kept rows and the count of each drop reason."""
    drops = {"overlap": 0, "cut": 0, "loop": 0, "bad_call": 0, "render": 0}
    kept_chats = []
    for chat in chats:
        if overlap.overlaps(chat):
            drops["overlap"] += 1
        else:
            kept_chats.append(chat)
    completions = generator.generate(
        kept_chats, max_new_tokens=MAX_NEW_TOKENS[family], batch_size=batch_size, skip_special_tokens=False
    )
    eos = generator.tokenizer.eos_token
    rows = []
    for chat, (completion,) in zip(kept_chats, completions, strict=True):
        reason = drop_reason(completion.text, completion.finish)
        message = reply_message(completion.text) if reason is None else None
        if reason is None and message is None:
            reason = "bad_call"
        if reason is None:
            row = anchor_row(chat, message)
            rendered = generator.tokenizer.apply_chat_template(row["messages"], tools=chat.tools, tokenize=False)
            if rendered != generator.render(chat) + completion.text + eos:
                reason = "render"
        if reason is not None:
            drops[reason] += 1
            continue
        rows.append(row)
    return rows, drops


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--families", nargs="+", default=list(FAMILY_SIZES), choices=list(FAMILY_SIZES))
    parser.add_argument("--scale", type=float, default=1.0, help="multiplies FAMILY_SIZES (smoke runs)")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    overlap = GuardOverlap(guard_texts())
    generator = ChatGenerator(MODEL, revision=REVISION, chat_template=CHAT_TEMPLATE)
    summary = {
        "generated_with": {
            "model": MODEL,
            "revision": REVISION,
            "decoding": "greedy",
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "chat_template_sha256": hashlib.sha256(CHAT_TEMPLATE.read_bytes()).hexdigest(),
        "seed": args.seed,
        "train_sources": TRAIN_SOURCES,
        "guard_sources": SOURCES,
        "families": {},
    }
    for family in args.families:
        part = args.out / f"{family}.jsonl"
        if part.exists():  # a family finished by an earlier run of the same command
            continue
        started = time.monotonic()
        chats = build_chats(family, round(FAMILY_SIZES[family] * args.scale), args.seed)
        rows, drops = _family_rows(generator, family, chats, args.batch_size, overlap)
        part.with_suffix(".drops.json").write_text(json.dumps({"built": len(chats), **drops}))
        part.write_text("".join(json.dumps(row) + "\n" for row in rows))
        sys.stdout.write(
            f"{family}: built {len(chats)} kept {len(rows)} drops {drops} {time.monotonic() - started:.0f} s\n"
        )
        sys.stdout.flush()
    with open(args.out / "anchors.jsonl", "w") as out:
        for family in args.families:
            text = (args.out / f"{family}.jsonl").read_text()
            out.write(text)
            built = json.loads((args.out / f"{family}.drops.json").read_text())
            summary["families"][family] = built | {"kept": text.count("\n")}
    summary["sha256"] = hashlib.sha256((args.out / "anchors.jsonl").read_bytes()).hexdigest()
    summary["rows"] = sum(f["kept"] for f in summary["families"].values())
    (args.out / "anchors.json").write_text(json.dumps(summary, indent=1))
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
