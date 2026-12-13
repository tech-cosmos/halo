# Submission

<!-- One page at most. Keep it in step with submission.yaml. -->

## Track

- Track: ft-gpt-oss
- Model: gpt-oss-20b (`unsloth/gpt-oss-20b-BF16`, the BF16 copy of `openai/gpt-oss-20b`)
- Best-use tracks: modal
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: TODO(user) (the work is on `dan/genz-slang`)

## What changed and why

gpt-oss-20b learns to give its final answer in Gen Z slang while its reasoning stays its own. The goal was to keep math and tool calls working.

Every training row keeps the reasoning the base model wrote itself, served by vLLM with Halo's gpt-oss parsers. Only the final answer is rewritten in slang, and math and tool rows keep their exact values. The rows are built by `competition/genz-slang/replay/generate.py`. A math row is kept only when the model's own answer was right, and a tool row only when its call matched the gold call.

Training runs in two stages, each a LoRA (r32, attention only):

- Stage 1 is SFT on 1,634 rows: 1,193 chat, 267 GSM8K train, 143 Glaive calls and 31 no-call rows. It runs 2 epochs at LR 1e-4.
- Stage 2 is DPO on 1,193 chat pairs. The chosen answer is the slang one. The rejected answer is the plain one or a failed slang draft, behind the same reasoning. It runs 2 epochs at beta 0.1 and LR 5e-6, with an SFT term.

Attention sinks stay live (`reset_sinks: false`). That needs FA4, so training ran on 2× B200.

Nothing under `halo/` changed. The work is new files under `competition/genz-slang/`.

## Result

The headline setting, top_p 0.5, was selected on a dev set after four pre-registered test-set arms had missed, and it is the model's declared setting: temperature 1.0 and top_p 0.5 in its `generation_config.json`, which `run.command` reads at. Each value below is the mean of three reads; brackets are a paired bootstrap 95% interval against the base at the same setting, over items.

| top_p 0.5 (declared) | base | entry |
|---|---|---|
| slang rate, 100 held-out questions | 0.000 | 0.603 [+0.550, +0.657] |
| GSM8K test, answer the reply commits to | 0.937 | 0.925 [-0.027, +0.003] |
| GSM8K test, last number in the reply | 0.862 | 0.682 [-0.223, -0.137] |
| tool calls, 150 held-out Glaive rows | 0.802 | 0.793 [-0.042, +0.024] |
| tool calls, 83 rows with no prompt in training | 0.771 | 0.767 [-0.048, +0.036] |

The setting was picked on a dev set, by a rule posted before the reads: 60 GSM8K train questions and 50 slang prompts the model never trained on (`dev/`). Six candidates were read three times each, and only top_p 0.5 passed (committed math 0.011 below the base, slang 0.58). Its three test reads then passed the mark set before any of today's runs: the committed-math lower bound sits above -0.05, slang's lower bound is not below +0.490, and tool calls hold.

At top_p 1.0 the same weights score:

| top_p 1.0 | base | SFT | SFT+DPO (entry) |
|---|---|---|---|
| slang rate, 100 held-out questions | 0.000 | 0.357 | 0.553 [+0.490, +0.617] |
| GSM8K test, answer the reply commits to | 0.935 | 0.815 | 0.808 [-0.157, -0.097] |
| GSM8K test, last number in the reply | 0.842 | 0.577 | 0.588 [-0.300, -0.207] |
| tool calls, 150 held-out Glaive rows | 0.802 | 0.829 | 0.776 [-0.060, +0.004] |
| tool calls, 83 rows with no prompt in training | 0.751 | 0.787 | 0.727 [-0.072, +0.020] |

Every arm read on the test set, committed math against the base at the same setting:

| arm | setting | committed math vs base | slang | verdict |
|---|---|---|---|---|
| entry (v1) | top_p 1.0 | -0.130 [-0.158, -0.102] | 0.553 | misses |
| v2: one-number finals, 346 math pairs (`v2/`) | top_p 1.0 | -0.193 [-0.228, -0.157] | 0.643 | misses |
| v3: 203 math pairs from the entry's samples (`v3/`) | top_p 1.0 | -0.133 [-0.165, -0.102] | 0.580 | misses |
| entry | top_p 0.9 (`decode-p09/`) | -0.068 [-0.093, -0.043] | 0.593 | misses |
| entry | top_p 0.5 (`decode-p05/`) | -0.012 [-0.027, +0.003] | 0.603 | passes |

An exploratory single read at top_p 0.9, earlier, gave 0.885 against 0.935. In this list, committed math is graded by Codex (gpt-6.2-astra, low effort), because the original grader's account has no credits. The top_p 1.0 table above uses the original grader.

The reasoning stays as long as before: median about 120 words in every model. The drop comes from the slang answer restating numbers loosely.

## How it is scored

- Slang is scored by code only: `labeling/pipeline.py:code_check`, the labeler's own checks. No model judges it, and it does not judge coherence. Some tuned replies hold invented words.
- Math, last number: `replay/eval.py`, token-free.
- Math, committed answer: a model reads each reply and returns the number it commits to. The top_p 1.0 table used gpt-6.3-astra (`replay/extract_math.py`, needs an OpenAI key). `v2/`, `v3/`, `decode-p09/`, `decode-p05/` and `dev/` used Codex (gpt-6.2-astra, low effort) with one fixed prompt, because the OpenAI account has no credits. On the 1,200 rows of the base and entry reads at top_p 1.0 the two graders agree on 1,188, and of the 12 they split on, each credits 6.
- Spot check of the top_p 0.5 pass: in 5 random rows that Codex credits and last-number scoring does not, each reply commits to the gold number and trails another, as in "225 mins total, ong that's 3 hours 45 mins".
- Intervals and per-read means: `replay/summarize.py` recomputes them from the raw files in `results/`.

## Data hygiene

- The 100 held-out slang questions share no prompt with the 1,700 training questions. The closest pair is "Heart Sutra" vs "Bodhi tree".
- GSM8K train and test share no question.
- Glaive repeats prompts: 67 of the 150 tool-eval rows have a user prompt that also appears in `tool_train.jsonl`. They are reported apart.

## How to reproduce

Score both models at the declared setting, one GPU each run, from the repo root:

```bash
OSS_TOP_P=0.5 bash competition/genz-slang/eval.sh unsloth/gpt-oss-20b-BF16 competition/genz-slang/results/rerun/base.json && OSS_TOP_P=0.5 bash competition/genz-slang/eval.sh tech-cosmos-halo/genz-slang-gptoss-20b competition/genz-slang/results/rerun/entry.json
```

`eval.sh` needs docker with GPU access, Halo's image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`, about 34 GB on disk, and `HF_HOME` on a disk with 90 GB free. It needs `HF_TOKEN` while the model repo is private. Leave out `OSS_TOP_P` to read at top_p 1.0. `replay/summarize.py` rebuilds every table from the raw files and the grade files beside them.

Training runs on Modal: generation and evals on 1x H200, SFT and DPO on 2x B200 with Halo v1.3.1.

```bash
cd competition/genz-slang && uv run --python 3.12 --with modal modal run --detach modal_run.py
```

The dev reads that picked top_p 0.5 come from `modal_run.py::decode_run` for the top_p sweep and `strength_run` for the blends, with the dev set in `replay/dev_math.jsonl` and `data/dev_slang.jsonl`.

## What it builds on

- openai/gpt-oss-20b, Apache 2.0, trained from its BF16 copy unsloth/gpt-oss-20b-BF16.
- GSM8K main config, MIT: 267 train questions in stage 1, 60 other train questions as the dev set, 200 test questions for eval.
- Glaive function calling v2, Apache 2.0: 174 training rows and 150 eval rows.
- UltraChat 200k test_sft split, MIT: 1,700 training questions and the 100 held-out slang questions.
- Slang finals for the training rows were written by Claude Code CLI with sonnet, and the last 183 by gpt-6.3-astra.

## Limits

- The math guard holds only at the declared top_p 0.5. At top_p 1.0 the committed answer drops -0.130 against the base, and at top_p 0.9 -0.068 [-0.093, -0.043], which misses the -0.05 bound.
- top_p 0.5 was the fifth pre-registered arm read on the test set and the first to pass. The setting itself was chosen on the dev set, not the test set.
- Last-number GSM8K still drops 18 points at 0.5, because slang finals trail extra numbers.
- Slang varies from read to read. Over four reads at top_p 0.5 it ranged 0.46 to 0.67: the three filed reads gave 0.67, 0.53 and 0.61, and a fourth, unseeded read in a docker rerun of `run.command` gave 0.46. One run of `run.command` can land well below the 0.603 headline. The check needs at least one word from a fixed list of 20, and whether a reply uses one varies: 73 of the 100 questions pass in some reads and fail in others. With the fourth read added, slang is +0.568 [+0.520, +0.615] against the base, still above the +0.490 bound. The rerun's files are in `decode-p05/docker-rerun/`; the headline stays the three reads fixed before it.
- One training seed. Slang is judged by code checks, not by people or a model, and some replies misuse slang.
- The tool eval is a small Glaive slice of 150 rows, 67 of which share a prompt with training.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
- Rules read and accepted by: @rrrozhd, 2026-12-11
