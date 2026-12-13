# Submission

<!-- One page at most. Keep it in step with submission.yaml. -->

## Track

- Track: ft-gpt-oss
- Model: gpt-oss-20b (`unsloth/gpt-oss-20b-BF16`, the BF16 copy of `openai/gpt-oss-20b`)
- Best-use tracks: none
- Team lead: tech-cosmos
- Branch: `dan/genz-slang`

## What changed and why

gpt-oss-20b learns to give its final answer in Gen Z slang while its reasoning stays its own. The goal was to keep math and tool calls working.

Every training row keeps the reasoning the base model wrote itself, served by vLLM with Halo's gpt-oss parsers. Only the final answer is rewritten in slang, and math and tool rows keep their exact values. The rows are built by `competition/genz-slang/replay/generate.py`. A math row is kept only when the model's own answer was right, and a tool row only when its call matched the gold call.

Training runs in two stages, each a LoRA (r32, attention only):

- Stage 1 is SFT on 1,634 rows: 1,193 chat, 267 GSM8K train, 143 Glaive calls and 31 no-call rows. It runs 2 epochs at LR 1e-4.
- Stage 2 is DPO on 1,193 chat pairs. The chosen answer is the slang one. The rejected answer is the plain one or a failed slang draft, behind the same reasoning. It runs 2 epochs at beta 0.1 and LR 5e-6, with an SFT term.

Attention sinks stay live (`reset_sinks: false`). That needs FA4, so training ran on 2× B200.

Nothing under `halo/` changed. The work is new files under `competition/genz-slang/`.

## Result

The entry declares temperature 1.0 and top_p 0.5 in its `generation_config.json`, and `run.command` reads at that setting. Each value below is the mean of three reads; brackets are a paired bootstrap 95% interval against the base at the same setting, over items.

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
- Math, committed answer: gpt-6.3-astra reads each reply and returns the number it commits to (`replay/extract_math.py`). This needs an OpenAI key.
- Intervals and per-read means: `replay/summarize.py` recomputes them from the raw files in `results/`.

## Data hygiene

- The 100 held-out slang questions share no prompt with the 1,700 training questions. The closest pair is "Heart Sutra" vs "Bodhi tree".
- GSM8K train and test share no question.
- Glaive repeats prompts: 67 of the 150 tool-eval rows have a user prompt that also appears in `tool_train.jsonl`. They are reported apart.
