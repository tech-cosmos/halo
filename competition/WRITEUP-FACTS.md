# Writeup facts: opt-meta tokenization entry (Muse Glimmer)

Facts for the participant to write SUBMISSION.md and the public writeup from. Not prose for the entry. Every number
names its source. "Not measured" means no run or file holds it. Logs named `<stamp>-<who>-<commit>.log` are the
team's sandbox run logs (not in the repository); `result.json` files are in `competition/results/<row>/`.

This entry carries the opt-mistral entry's code unchanged: the same three `halo/data` changes, measured on the two
Muse Glimmer preparation rows. Nothing in the change is specific to Muse Glimmer. Every section from "Evidence rows"
on is the opt-mistral record of that code.

## Entry

| Field | Value | Source |
|---|---|---|
| Track | opt-meta | submission.yaml |
| Model | meta-models/Muse-Glimmer-30B, tokenizer revision 1297fd7dfeac4598948a5d15886968435c81c2b7 | submission.yaml `extra`; rows.yaml |
| Category | tokenization | submission.yaml |
| Headline row | muse-glimmer-30b-tokenization-cpu16 | submission.yaml `extra.reference_row` |
| Additional phase | muse-glimmer-30b-data-processing-cpu16 (data-processing) | submission.yaml `extra.additional_phase_*` |
| Base commit | 85b2d5569cf63d621ebe72243f0675e353854675 (Halo `competition` branch) | submission.yaml |
| Code measured | 582e29b54a7c (opt-mistral's head); later commits on this branch change only `competition/` | result.json `head_commit` |
| Dataset | HuggingFaceFW/fineweb-edu, subset sample-10BT (the kit's pinned sample) | submission.yaml |
| Config | scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml | submission.yaml `run.config` |
| Reproduce | `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16` | submission.yaml `run.command` |
| final_review | false | submission.yaml |

Why tokenization is the headline: of the two Muse Glimmer rows it has the larger kit gain (1.5674 vs 1.5379), the
rule the opt-mistral entry used.

## Headline

Source: `competition/results/muse-glimmer-30b-tokenization-cpu16/result.json` and the `conditions` line of
submission.yaml; run log `1213T091645-tok-582e29b54a.log` (Dec 13, tok s230). `compare.py run` against
`base_commit`, 3 interleaved repeats a side, one discarded warm-up launch a side, 16 map workers pinned to CPUs 0-15
of halo-gpu, an NVIDIA H200 node with 24 vCPUs (Xeon Platinum 8592+); the row uses no GPU. Recomputed by the Dean
from each launch's `recording.json` (logs 1213T114422-dean, 1213T114441-dean).

| Item | Base | Head |
|---|---|---|
| text-tokens/s (whole sample), per repeat | 3,672,187.3 / 3,724,255.5 / 3,728,125.4 | 5,801,048.4 / 5,855,453.7 / 5,837,447.2 |
| text-tokens/s, median | 3,724,255.5 | 5,837,447.2 |
| gain (kit's judgment) | | 1.5674, outside noise |
| tokenize stage, median s | 27.107 | 17.294 |
| launch to exit, median s | 42.0 | 32.1 |
| head warm-up launch, s | | 32.2 |
| seconds saved, clock / launch to exit | | 9.8 / 9.9 |
| CPU seconds per pinned CPU and second (process tree) | 0.74 | 0.65 |
| tokens out (every repeat) | 100,954,325 | 100,954,325 |
| checks on every repeat | | inputs, batch_digests, cold_launches, whole_launch: ok |

## Additional phase: data processing

Source: `competition/results/muse-glimmer-30b-data-processing-cpu16/result.json`; same job, log and host as the
headline. Stage seconds are medians of the three measured launches' `recording.json`.

| Item | Base | Head |
|---|---|---|
| rows/s (whole sample), per repeat | 3,499.2 / 3,504.7 / 3,525.2 | 5,462.7 / 5,356.2 / 5,390.0 |
| rows/s, median | 3,504.7 | 5,390.0 |
| gain (kit's judgment) | | 1.5379, outside noise |
| load / map (tokenizing) / filter / pack / write, s | 3.70 / 18.32 / 5.15 / 0.79 / 0.44 | 3.71 / 13.06 / 0.61 / 0.71 / 0.44 |
| timed total, median s | 28.53 | 18.55 |
| launch to exit, median s | 42.7 | 32.6 |
| output rows / tokens (every repeat) | 21,713 / 88,599,483 | 21,713 / 88,599,483 |
| checks on every repeat | | inputs, batch_digests, cold_launches, whole_launch: ok |

Most of the saving is the map (changes 1 and 2) and the rejected-row filter (change 3); load, pack and write are
unchanged.

## Evidence rows (opt-mistral: same code, Dec 4, RTX PRO 6000 node)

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

## Second machine type: opt-mistral's data-processing row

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

The rows above are the Dec 4 run at 391f2110, whose halo/, tests/, scripts/, pyproject.toml and uv.lock equal 50888271's and c2d45c84's.

### Whole CPU suite on HF Jobs (Dec 12)

Whole CPU suite on HF Jobs (AMD EPYC 7R13; HF offers no Intel CPU flavor), at work 50888271 (code of c2d45c84).
A single clean whole-suite run was not obtained on HF hosts: both whole-suite runs were cut by their time limit.

| Check | Result | Log |
|---|---|---|
| ruff check . + ruff format --check . | rc 0, 2,539 files | job 6b1d8f4e |
| whole suite, cpu-xl 16 vCPU, -n 12, cut at 76% (5,400 s) | 18,810 passed, 1,153 skipped, 14 failed (unnamed: cut before the summary), 0 errors | job 6b1d77d2, runs/1212T1635Z-508882711981-bake-cpusuite |
| whole suite, cpu-performance 32 vCPU, -n 28, cut at 97% (3,600 s) | 23,867 passed, 1,876 skipped, 395 failing ids, no base verdict | job 6b1d8f4e, runs/1212T1815Z-508882711981-bake-cpusuite |
| the 395, by traceback (one cause per id) | 381 host resource or setup: thread/pid limit 215, rank SIGSEGV/SIGABRT 82, collective or store stall 59, Qwen3-0.6B missing from the unseeded HF cache inside a torchrun rank 21, sandbox Errno 22 2, test_sandbox_multilang module error 1 (28 error lines, Errno 22), interrupted by the cut 1; 1 known AMD base failure (test_ep_grad_scoring [gpt_oss]); 13 with no resource sign. 294 of the 395 are in tests/cpu/parallelism | bake logs/s298-failures.tsv |
| targeted job, head c2d45c84 and base 85b2d556 on one host, -n 8 | the 13: 3 pass both, 10 fail both with the same assertion (test_fsdp2_mixed_image_rows x7, test_reference_provenance every_other_file, reasoning_key_render roster, sandbox_faults recursion-limit[bubblewrap]); no id fails at head only | job 6b1da393, runs/1212T1942Z-c2d45c84cca0-bake-targeted |
| same job: the 15 data/conventions files cut in 6b1d8f4e | 29 of 99 test functions ran (bake's 101 counted 2 names defined inside a string in test_cpu_tier_gloo_groups.py) (174 ids: 149 pass both, 24 skip both, 1 one side only); the 2 tests/cpu/data failures of 6b1d8f4e (thread limit) pass both | job 6b1da393 |
| relaunch: the 70 remaining functions (+1 id) | ran nothing: 0 items collected at head and base (bake's list held the 2 non-test names; pytest under xdist collected nothing, no error printed) | job 6b1da92f, runs/1212T2006Z-c2d45c84cca0-bake-targeted |
| last job: the same 15 files passed by path, head then base, -n 8, collect-only gate at head first | gate: 312 items, 121 functions collected, all 99 found. Head: all 312 ran, 276 passed, 36 skipped, 0 failed (283 s); of the 99 functions 96 pass, 3 skip (tokenizer not in the unseeded HF cache: Qwen3-0.6B, Mistral-Small-4, gpt-oss-20b). Base: cut by the job's 0.30 USD cap after 222 s, 266 of 312 ran: 238 pass both, 28 skip both, no failure on either side; 76 of the 99 functions pass both, 2 skip both, 21 ran at head only (preference_normalization, prefix_lm_collators, one each in preference_empty_replies and preference_template_columns) | job 6b1daedd, runs/1212T2030Z-c2d45c84cca0-bake-files |

No file holding one of the 395 failing ids imports a changed module (coordinated_map, rejected_rows, text_rows, preprocessed/tokenization) directly
(grep at 50888271; transitive imports not traced). In the targeted jobs (head and base on one host) no id failed at head only; the 381 resource failures were never run at base.
Not all 381 are multi-rank gloo tests:
215 are thread/pid-limit failures (OpenBLAS pthread_create under -n 28), incl. the 2 tests/cpu/data ids.

Every one of the 99 data/conventions functions ran at head on HF in job 6b1daedd and none failed (3 skip for an uncached tokenizer); 21 have no base run on that host, which is only needed to classify a head failure, and there was none.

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

- The rows use no GPU. Both Muse Glimmer rows were measured on 16 pinned CPUs of halo-gpu, an NVIDIA H200 node with
  24 vCPUs (Xeon Platinum 8592+), in one job (log header lines); `run.hardware` is "" because the rows are CPU-only.
  The opt-mistral evidence rows ran on another host type (RTX PRO 6000 node): compare ratios, not rates.
- One machine type and one corpus sample (FineWeb-Edu) for Muse Glimmer. Fewer cores and other corpora: not measured.
- These CPU phases are a small share of a training run end to end; no GPU row of Muse Glimmer was measured.
- Chat and VLM bakes get changes 2 and 3 only; no row times them.
- Under spawn or forkserver change 2 does not apply: not measured.
- A tokenizer without a fast backend or with an overridden call keeps the call, with no test of its own; CPU tests
  cover the fallback for truncation set at load and split_special_tokens changed after load. No row times a fallback.
  Muse Glimmer's tokenizer loads as a stock fast tokenizer and takes the batched backend path: `encode_batch_fast`
  ids equal the tokenizer call's on 3,000 mixed documents (transformers 5.24.1; tok s229, COORD Requests 09:05Z Dec 13).
- Per-change shares are from the Gemma 4 row, not a Muse Glimmer row.
- Behaviour differences besides speed: a `text_field` naming no column raises before the map (base rejected every
  row, then raised that the split lost every row); the filter raises on an id or mask column that is not a list of
  integers and runs in one process whatever `num_proc` says; under fork `datasets` fingerprints the map by Halo's cache
  name; a callable reduced for a forked worker and unpickled outside its pool raises.
- Fresh-clone run time of this row's command, from the RUNMIN lines of log 1213T114553-dean-a485e66af4.log (head
  a485e66a, whose halo/, scripts/ and tests/ equal 582e29b5's): 60.1 s cold (empty caches, no HF token), 35.2 s and
  35.5 s warm; base_commit 68.4 s cold, 44.0 s and 44.9 s warm. Same host as the headline (halo-gpu, 16 physical cores
  pinned, cgroup cpu.max 16 CPUs), alone on the box. `run.minutes` is 1 from that.
- The same code is entered in opt-mistral (headline mistral-small-4-tokenization-cpu16, 1.5806); this entry is the
  opt-meta track's measurement of it (user yes, Pope 08:47Z Dec 13).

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
