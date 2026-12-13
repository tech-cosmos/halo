# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-glimmer-30b-tokenization-cpu16
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

This is the same change as the team's opt-mistral entry, measured on the Muse Glimmer rows; nothing in it is
specific to Muse Glimmer. Three changes speed up Halo's offline text bake, `tokenize_dataset` in text mode, the stage every preparation row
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

Headline: `muse-glimmer-30b-tokenization-cpu16`, judged by `compare.py run` against `base_commit`, 3 interleaved
repeats a side on 16 pinned CPUs: 3,724,255.5 -> 5,837,447.2 text-tokens/s, gain 1.5674, with every check ok
(inputs, `batch_digests`, `cold_launches`, `whole_launch`). The row has one point, the whole sample. The 1.567 is
the kit's text-tokens/s over the timed stage; from launch to exit, the median run goes from 42.0 s to 32.1 s.

Additional phase: `muse-glimmer-30b-data-processing-cpu16`, judged the same way in the same job: 3,504.7 -> 5,390.0
rows/s, gain 1.5379, every check ok; from launch to exit, 42.7 s to 32.6 s. Each row's `result.json` is under
`competition/results/`, beside the opt-mistral entry's rows for the same code.

These rows time data preparation only, a small share of a training run end to end. No GPU row of this model was
measured.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16
```

Run it in a checkout of `base_commit` and in this one: the last line of each starts with `REFERENCE_RESULT` and holds
the same `batch_digests_sha256`. The row runs on CPUs only, so `run.hardware` is empty; it was measured on 16 of the
24 vCPUs (Xeon Platinum 8592+) of an H200 node. From a fresh clone with empty caches and no HF
token, `run.command` took 60.1 s cold and 35.2 s and 35.5 s warm, against 68.4 s cold and 44.0 s and 44.9 s warm on
`base_commit`, so `run.minutes` is 1; the cold time includes downloading the public data and tokenizer.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Both rows were measured on one machine type over one corpus sample (FineWeb-Edu), and they time data preparation
only. Chat and VLM bakes get the inherited callable and the Arrow filter only, and no row times them. Under spawn or
forkserver the inherited callable does not apply and was not measured. A tokenizer without a fast backend, or with an
overridden call, keeps the tokenizer call with no test of its own; no row times any fallback.
`test_main_first_wrapper_diverges_the_collective_sequence` fails on a one-GPU machine at `base_commit` as well as
here: its second rank asks for a GPU the machine lacks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
