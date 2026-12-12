# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Three changes speed up Halo's offline text bake, `tokenize_dataset` in text mode, the stage every preparation row
times. Text mode now maps a batch per call (`build_text_batch_processor`, `halo/data/pipeline/text_rows.py`). A stock
fast tokenizer encodes it through its backend's `encode_batch_fast`, which skips the offsets the bake never reads. A
tokenizer whose call is overridden, or whose backend holds a setting the call would reset first, keeps the call. Under
the fork start method the map workers inherit the map callable with the parent's memory (`_inherited_map_callable`,
`halo/data/pipeline/coordinated_map.py`). They no longer unpickle a copy of it and its tokenizer, and other start
methods keep the pickle-once path. The rejected-row filter builds its keep mask in one process over the Arrow buffers
(`valid_token_rows`, `halo/data/pipeline/rejected_rows.py`) instead of reading every row into Python on the workers.
The baked rows are the base's bit for bit as far as the kit checks: its `batch_digests` check compares the `input_ids`
of every output row, in order, on the tokenization rows (the headline among them), and `input_ids` and `seq_lengths` on
the packed data-processing rows. The kit digests neither `attention_mask` nor column dtypes; a CPU test checks
`attention_mask` against one tokenizer call per document, on Qwen3-0.6B only.

Other differences from the base. Text mode with a `text_field` naming no column raises before the map. The filter
raises on an id or mask column that is not a list of integers, and runs in one process whatever `num_proc` says.
Under fork, `datasets` fingerprints the map by Halo's cache name, which Halo's key derives from the callable and its
`fn_kwargs`. A callable reduced for a forked worker and unpickled outside its pool raises. Two doc paragraphs
describe the new paths. No config key, environment variable or dependency is added.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Headline: `mistral-small-4-tokenization-cpu16`, judged by `compare.py run` against `base_commit`, 3 interleaved
repeats a side on 16 pinned CPUs: 6,035,807.5 -> 9,540,354.1 text-tokens/s, gain 1.5806, with every check ok
(inputs, `batch_digests`, `cold_launches`, `whole_launch`). The row has one point, the whole sample. The 1.581 is
the kit's text-tokens/s over the timed stage; from launch to exit, the median run goes from 30.2 s to 23.3 s (1.30).

Each change's share was judged in its own run of `gemma4-26b-a4b-tokenization-cpu16`, not of this row: the full
stack against the stack without that one change, 3 repeats a side, every check ok. Without the batched encode:
1.137. Without the inherited callable: 1.379 (launch to exit 32.7 -> 27.7 s, a fixed saving per launch). Without
the Arrow filter: 1.284. The three ratios do not multiply to that row's 1.842 (their product is 2.013): a fixed cost
removed counts for more once the rest is fast. The head ran 7.83 to 8.02 M text-tokens/s in that run against 8.48 M
in that row's own judged run, same code on the same host type, so the split is its own run.

The same changes run in every preparation row, so the other rows stand beside it as evidence, judged the same way
with every check ok. Each row's `result.json` is under `competition/results/`.

| Row | Base | Head | Unit | Gain |
|---|---|---|---|---|
| `gemma4-26b-a4b-tokenization-cpu16` | 4,602,369.1 | 8,478,145.0 | text-tokens/s | 1.842 |
| `gemma4-26b-a4b-data-processing-cpu16` | 4,090.6 | 7,296.6 | rows/s | 1.784 |
| `qwen3-4b-tokenization-cpu16` | 5,034,020.4 | 8,923,987.7 | text-tokens/s | 1.773 |
| `qwen3-4b-data-processing-cpu16` | 4,624.9 | 7,628.9 | rows/s | 1.650 |
| `nemotron-3.5-lightning-data-processing-cpu16` | 4,923.7 | 7,990.4 | rows/s | 1.623 |
| `gpt-oss-20b-data-processing-cpu16` | 4,940.2 | 7,177.7 | rows/s | 1.453 |
| `nemotron-3.5-lightning-tokenization-cpu16` | 6,335,778.7 | 9,170,845.4 | text-tokens/s | 1.447 |
| `inkling2-small-tokenization-cpu16` | 5,998,786.4 | 8,624,669.0 | text-tokens/s | 1.438 |
| `mistral-small-4-data-processing-cpu16` | 5,606.3 | 8,004.5 | rows/s | 1.428 |
| `inkling2-small-data-processing-cpu16` | 4,975.9 | 7,049.7 | rows/s | 1.417 |
| `gpt-oss-20b-tokenization-cpu16` | 5,605,182.3 | 7,816,283.6 | text-tokens/s | 1.394 |

The data-processing row was also judged on a second machine type, an HF Jobs cpu-performance machine (AMD EPYC 7R13
Processor, 16 physical cores pinned), with the same code: 3,515.8 -> 5,169.0 rows/s, gain 1.4702, every check ok. Its
`result.json` is `competition/results/hf-cpu-performance/mistral-small-4-data-processing-cpu16/result.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run it in a checkout of `base_commit` and in this one: the last line of each starts with `REFERENCE_RESULT` and holds
the same `batch_digests_sha256`. The row runs on CPUs only, so `run.hardware` is empty; it was measured on the 16 CPUs
of an RTX PRO 6000 Blackwell node. From a fresh clone with empty caches and no HF token, `run.command` took 61.9 s cold
and 35.6 s and 35.9 s warm, against 70.8 s cold and 44.7 s twice warm on `base_commit`, so `run.minutes` is 1; the cold
time includes downloading the public data and tokenizer. That timing ran on another machine than the headline, an H200
node with 24 vCPUs (Xeon Platinum 8592+), alone on the box.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The headline was measured on one machine type and the data-processing row on two, over one corpus sample
(FineWeb-Edu). Chat and VLM bakes get the inherited callable and the Arrow filter only, and no row times them. Under
spawn or forkserver the inherited callable does not apply and was not measured. A tokenizer without a fast backend, or
with an overridden call, keeps the tokenizer call with no test of its own; no row times any fallback.
`test_main_first_wrapper_diverges_the_collective_sequence` fails on a one-GPU machine at `base_commit` as well as
here: its second rank asks for a GPU the machine lacks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
