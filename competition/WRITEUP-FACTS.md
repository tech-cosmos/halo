# Writeup facts: opt-mistral tokenization entry

Facts for the participant to write SUBMISSION.md and the public writeup from. Not prose for the entry. Every number
names its source. "Not measured" means no run or file holds it. Logs named `<stamp>-<who>-<commit>.log` are the
team's sandbox run logs (not in the repository); `result.json` files are in `competition/results/<row>/`.

## Entry

| Field | Value | Source |
|---|---|---|
| Track | opt-mistral | submission.yaml |
| Model | mistralai/Mistral-Small-4-119B-2603, tokenizer revision a11f36bebf709121056b1dbcc943d1c6afbe494d | submission.yaml `extra`; result.json `model` |
| Category | tokenization | submission.yaml |
| Headline row | mistral-small-4-tokenization-cpu16 | submission.yaml `extra.reference_row` |
| Base commit | 85b2d5569cf63d621ebe72243f0675e353854675 (Halo `competition` branch) | submission.yaml |
| Code measured | 391f211044dd; every later commit on this branch changes only `competition/`, and `AGENTS.md` and `README.md` (the cutoff date) | result.json `head_commit`, `git diff --stat 391f2110 HEAD` |
| Dataset | HuggingFaceFW/fineweb-edu, subset sample-10BT (the kit's pinned sample) | submission.yaml |
| Config | scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml | submission.yaml `run.config` |
| Reproduce | `python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16` | submission.yaml `run.command` |
| final_review | false | submission.yaml |

## Headline

Source: `competition/results/mistral-small-4-tokenization-cpu16/result.json` and the `conditions` line of
submission.yaml; run log `1204T055657-dean-391f211044.log` (Dec 4). `compare.py run` against `base_commit`, 3
interleaved repeats a side, one discarded warm-up launch a side, 16 map workers pinned to CPUs 0-15.

| Item | Base | Head |
|---|---|---|
| text-tokens/s (whole sample) | 6,035,807.5 | 9,540,354.1 |
| gain (kit's judgment) | | 1.5806, outside noise, verdict pass |
| launch to exit, median s | 30.2 | 23.3 |
| head warm-up launch, s | | 23.5 |
| seconds saved, clock / launch to exit | | 6.4 / 6.9 |
| CPU seconds per pinned CPU and second (process tree) | 0.64 | 0.61 |
| checks on every repeat | | inputs, batch_digests, cold_launches, whole_launch: ok |

`kit_modified: false`, `head_changed_during_run: false` in result.json.

## Evidence rows (same code, same run setup)

Source: each row's result.json; all head 391f2110 vs base 85b2d556, 3 repeats, verdict pass, every check ok.
Seconds = median launch to exit base/head.

| Row | Unit | Base | Head | Gain | Seconds | Log |
|---|---|---|---|---|---|---|
| gemma4-26b-a4b-tokenization-cpu16 | text-tokens/s | 4,602,369.1 | 8,478,145.0 | 1.842 | 36.1 / 26.0 | 1204T055657-dean |
| gemma4-26b-a4b-data-processing-cpu16 | rows/s | 4,090.6 | 7,296.6 | 1.784 | 37.6 / 27.9 | 1204T055657-dean |
| qwen3-4b-tokenization-cpu16 | text-tokens/s | 5,034,020.4 | 8,923,987.7 | 1.773 | 33.3 / 23.7 | 1204T055629-dean |
| qwen3-4b-data-processing-cpu16 | rows/s | 4,624.9 | 7,628.9 | 1.650 | 33.6 / 25.8 | 1204T055629-dean |
| nemotron-3.5-lightning-data-processing-cpu16 | rows/s | 4,923.7 | 7,990.4 | 1.623 | 32.5 / 24.0 | 1204T065219-dean |
| gpt-oss-20b-data-processing-cpu16 | rows/s | 4,940.2 | 7,177.7 | 1.453 | 32.6 / 26.6 | 1204T065219-dean |
| nemotron-3.5-lightning-tokenization-cpu16 | text-tokens/s | 6,335,778.7 | 9,170,845.4 | 1.447 | 29.1 / 24.7 | 1204T065219-dean |
| inkling2-small-tokenization-cpu16 | text-tokens/s | 5,998,786.4 | 8,624,669.0 | 1.438 | 31.5 / 25.7 | 1204T065219-dean |
| mistral-small-4-data-processing-cpu16 | rows/s | 5,606.3 | 8,004.5 | 1.428 | 29.8 / 24.4 | 1204T055657-dean |
| inkling2-small-data-processing-cpu16 | rows/s | 4,975.9 | 7,049.7 | 1.417 | 33.1 / 27.0 | 1204T065219-dean |
| gpt-oss-20b-tokenization-cpu16 | text-tokens/s | 5,605,182.3 | 7,816,283.6 | 1.394 | 31.0 / 26.2 | 1204T055657-dean |

Seconds columns are from the Dean's s96 report.txt files (state/dean/artifacts/s96/<row>/), copied in
state/bake/facts-opt-gemma.md.

## Second machine type: the data-processing row

Source: `competition/results/hf-cpu-performance/mistral-small-4-data-processing-cpu16/result.json`, its `compare.py
report` output and host files, HF Jobs job 6b1d6503cc12545d6565bbe1 (bake s290, Dean 15:14Z Dec 12). Head 50888271
applied as a diff over `base_commit` in the job, tree checked equal to the commit's; halo/, tests/, scripts/ and
agent-docs/ equal 391f2110's. `compare.py run mistral-small-4-data-processing-cpu16 --base 85b2d556 --repeats 3` under
`taskset` on 16 map workers pinned to 16 physical cores, one hardware thread each, of a 32-vCPU HF Jobs
cpu-performance machine (AMD EPYC 7R13 Processor, 2 threads per core, 2 NUMA nodes); the row uses no GPU, CPUs
0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15.

| Item | Base | Head |
|---|---|---|
| rows/s (whole sample) | 3,515.8 | 5,169.0 |
| gain (kit's judgment) | | 1.4702, outside noise, verdict pass |
| launch to exit, median s | 44.2 | 35.3 |
| checks on every repeat | | inputs, batch_digests, cold_launches, whole_launch: ok |
| ruff check | | rc 0 |

The RTX-box result for this row (1.428, table above) and this one are different hosts: compare ratios, not rates.

## Per-change split

Measured on gemma4-26b-a4b-tokenization-cpu16 only, NOT on the Mistral row (no split exists for it). Log
`1206T085038-bake-6f091b5755.log`: full stack (work 6f091b57, same halo/ as 391f2110) judged against the stack without
one change, 3 repeats, every check ok, all outside noise.

| Left out | Without -> with (text-tokens/s) | Ratio | Launch to exit s |
|---|---|---|---|
| (1) batched backend encode | 7,051,218.8 -> 8,019,115.3 | 1.137 | 29.5 / 27.4 |
| (2) fork-inherited map callable | 5,677,482.9 -> 7,830,716.6 | 1.379 | 32.7 / 27.7 |
| (3) Arrow rejected-row filter | 6,178,022.0 -> 7,934,406.5 | 1.284 | 31.4 / 27.4 |

The product (2.013) is not the row's 1.842: a fixed cost removed counts for more once the rest is fast. The head ran
7.83-8.02 M in that run against 8.48 M in the row's own judged run: compare ratios within a run only.

## What changed and why it is faster

Diff outside `competition/`, `AGENTS.md` and `README.md`, base 85b2d556 -> this branch: 9 files, +318 / -50.

| File | + | - |
|---|---|---|
| halo/data/pipeline/text_rows.py | 51 | 22 |
| halo/data/preprocessed/tokenization.py | 29 | 12 |
| halo/data/pipeline/rejected_rows.py | 28 | 0 |
| halo/data/pipeline/coordinated_map.py | 25 | 3 |
| tests/cpu/data/test_preprocessing.py | 70 | 0 |
| tests/cpu/data/test_map_callable_pickling.py | 62 | 8 |
| tests/cpu/data/test_rejection_sentinels.py | 44 | 2 |
| agent-docs/data/dataset-preparation.md | 5 | 1 |
| agent-docs/data/dataset-formats.md | 4 | 2 |

No config key, environment variable or dependency added. No path in `.github/sensitive-paths` touched.

1. **Batched backend encode** (`build_text_batch_processor`, text_rows.py; tokenization.py). Text mode maps a batch
   of documents per call instead of one. A stock fast tokenizer (type is a `PreTrainedTokenizerFast` subclass with
   the stock `__call__` and `_encode_plus`) encodes the batch with `backend_tokenizer.encode_batch_fast`, which builds
   no offsets and no token strings; transformers' call builds both and the bake never reads them. Probe (log
   1202T045052, Qwen3, 16-worker map, 3 rotated reps, ids identical): tokenizer call 14.67 s mean, backend
   encode_batch_fast 12.45 s. Single process the two are within drift (log 1202T044033): the saving shows only with 16
   concurrent workers; the cause (allocation / memory bandwidth) is a guess, not measured. Fallback to the tokenizer
   call: an overridden call, or a backend holding truncation, padding or a `split_special_tokens` value the call
   would reset first (transformers 5.24.1 resets them per call). ids equal to the call on 3,000 rows for 7 tokenizers:
   Qwen3, gpt-oss, Gemma 4, Mistral Small 4, Nemotron, Inkling 2, Qwen3.5 (tok s3, COORD Results 05:35Z Dec 2).
   The type check (not `isinstance`) keeps a proxy tokenizer that spoofs `__class__` on its own call.
2. **Map workers inherit the callable under fork** (`_inherited_map_callable`, coordinated_map.py). Base pickled the
   map callable with its captured tokenizer and each worker unpickled a copy. Measured on Qwen3 (bake s3/s4, logs
   1202T043926, 1202T044551): tokenizer payload 10.3 MB, dumps 1.08 s once + unpickle ~0.3 s per worker, and the
   inherited tokenizer encodes ~25-30% faster per worker (busy 8.1-10.4 s vs 10.7-14.1 s; cause not isolated).
   Other start methods keep the pickle-once path. Serves every `coordinated_map` and pack at num_proc > 1.
3. **Arrow rejected-row filter** (`valid_token_rows`, rejected_rows.py). The keep mask is built in one process over
   the Arrow list buffers instead of reading each row into Python on the workers. tok s1 (COORD Results 00:52Z Dec 2,
   Qwen3 row): filter 3.6-4.2 s -> 0.04 s; row 5.62 M -> 6.87 M text-tokens/s, 1.222.

Output: batch_digests compares every output row in order: input_ids only on the tokenization rows (kit
`preparation.py` `TOKEN_COLUMNS = ("input_ids",)`), input_ids and seq_lengths on the packed data-processing rows
(`PACKED_COLUMNS`); equal on every repeat of every row above. Not digested by the kit: attention_mask, column dtypes;
attention_mask is checked only by `test_text_mode_ids_match_one_tokenizer_call_per_document` (Qwen3-0.6B, CPU). Wording
corrected Pope 06:14Z Dec 12 (it said input_ids and seq_lengths for every row).

## Tests (wording to keep: do not write "tests pass")

| Check | Result | Log |
|---|---|---|
| ruff on 391f2110 | all checks passed | 1204T063036-dean |
| tests/cpu/conventions + tests/cpu/data | 2,589 passed, 411 skipped, 1 failed, 5 errors, 1 deselected | 1204T063036-dean |
| the 5 errors | test_token_sources_e2e.py, 2-rank gloo worker killed as stalled; same five at base on this box | 1204T073401-dean |
| the 1 failure | test_token_mix.py::test_a_rank_that_sees_other_files_fails_every_rank[held out]; passed on head and base run alone | 1204T073401-dean |
| deselected | test_main_first_wrapper_diverges_the_collective_sequence: fails on a one-GPU box at base too | SUBMISSION.md Limits |

None of the six is in a file the change touches.

## Tried and dropped

| Idea | Result | Source |
|---|---|---|
| Batched encode through the tokenizer call alone (no backend path) | 1.000 vs the stack below it; kept only as the base of change 1 | COORD Results 04:46Z Dec 2 (Dean s4) |
| Skip the NFC normalizer (Qwen3) | no gain over encode_batch_fast (13.22 vs 12.45 s mean) | log 1202T045052 |
| BPE cache resized to 2M | 12.28 vs 12.45 s, within noise | log 1202T045052 |
| Arrow table as the map's output | -0.70 s mean, not on every rep, wrong dtype | tok s5, COORD Results 07:21Z Dec 2 |
| Byte-balanced map shards | +2.5 to +5.6% raw, judged 1.000 on 3 rows; reverted (69bdaef4) | log 1202T080417 |
| Overshard the map (K = 64/128/256) | best -0.37 s, dead | logs 1202T043926, 1202T044551 |
| P processes x T tokenizer threads | 16x1 9.1-9.4 s; 8x2 15.7; 4x4 29; 2x8 56; 1x16 24-26 | log 1202T114821 |
| input_ids only from the map + mask rebuilt after (memory-mapped mask) | +2.0% raw tok row, 1.000; reverted | COORD Results 18:46Z Dec 2 (bake s17) |
| Tokenizer cache-key signature without the JSON round trip | 0.735 -> 0.224 s on Gemma, missed the 0.15 s mark | log 1207T034720-tok |
| gc paused around the tokenizer load | 1.121 in one run, not reproduced (1.000, log 1207T043912-dean); Mistral row 1.000 | logs 1207T040347-tok, 1207T042446-tok |
| Typed Arrow batch from the batch processor | 6-rep A/B 1.000 on Gemma and Mistral rows | log 1207T051021-bake |
| Build the stock tokenizer from tokenizer.json without Python json.load | no supported transformers 5.24.1 path; needs a patch | NOTES-tok s174 (tokenization_utils_tokenizers.py:114-121) |

## Disclosures

- The row uses no GPU. Measured on the 16 CPUs of an NVIDIA RTX PRO 6000 Blackwell Server Edition node (log header
  lines); `run.hardware` is "" because the row is CPU-only. CPU model of the Dec 4 host: not recorded.
- Headline on one machine type, the data-processing row on two (RTX box and HF cpu-performance); one corpus sample
  (FineWeb-Edu). Fewer cores and other corpora: not measured.
- Chat and VLM bakes get changes 2 and 3 only; no row times them.
- Under spawn or forkserver change 2 does not apply: not measured.
- A tokenizer without a fast backend or with an overridden call keeps the call, with no test of its own; CPU tests
  cover the fallback for truncation set at load and split_special_tokens changed after load. No row times a fallback.
- Per-change shares are from the Gemma 4 row, not the Mistral row.
- Behaviour differences besides speed: a `text_field` naming no column raises before the map (base rejected every
  row, then raised that the split lost every row); the filter raises on an id or mask column that is not a list of
  integers and runs in one process whatever `num_proc` says; under fork `datasets` fingerprints the map by Halo's cache
  name; a callable reduced for a forked worker and unpickled outside its pool raises.
- Fresh-clone run time of this row's command, from the TOKMIN lines of log 1212T053401-tok-b50d488ef2.log (head
  b50d488e, whose halo/, scripts/ and tests/ equal this commit's): 61.9 s cold (empty caches, no HF token), 35.6 s and
  35.9 s warm; base_commit 70.8 s cold, 44.7 s warm twice. It ran on halo-gpu, an H200 node with 24 vCPUs (Xeon
  Platinum 8592+), alone on the box, not on the headline's machine. `run.minutes` is 1 from that. The Gemma 4 row's
  timing (52 s cold / 29 s warm, log 1206T092152-bake-6f091b5755.log) is no longer used.
- The same code was earlier entered in an opt-gemma manifest (6f091b57); that branch is now the step-time entry, so the
  tokenization code is entered in opt-mistral only.
- Gemma 4 shows the larger gain (1.842) on this code; the track is opt-mistral by the user's choice (Pope 18:15Z Dec 8).

## Open fields (the participant's call)

- `builds_on`: empty; ask the participant.
- SUBMISSION.md: "Branch of the public fork that holds the final code", "What it builds on", "Best-use tracks".
- `writeup`, `trajectories`, `final_review`: unset.

## Outline of SUBMISSION.md (sections the file already has)

1. Track: track, model, category, reference row, team lead, public-fork branch.
2. What changed and why: the three changes, one paragraph each from "What changed and why it is faster".
3. Result: headline line; per-change split (Gemma row, stated as such); evidence table.
4. How to reproduce: the `compare.py measure` command, base vs head digests, run.minutes basis.
5. What it builds on.
6. Limits: from "Disclosures".
7. Acknowledgment (filled).
