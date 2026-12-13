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

The headline setting is temperature 1.0 and top_p 1.0, with three reads per model. Each value is the mean of the reads; brackets are a paired bootstrap 95% interval against the base, over items.

| | base | SFT | SFT+DPO (entry) |
|---|---|---|---|
| slang rate, 100 held-out questions | 0.000 | 0.357 | 0.553 [+0.490, +0.617] |
| GSM8K test, answer the reply commits to | 0.935 | 0.815 | 0.808 [-0.157, -0.097] |
| GSM8K test, last number in the reply | 0.842 | 0.577 | 0.588 [-0.300, -0.207] |
| tool calls, 150 held-out Glaive rows | 0.802 | 0.829 | 0.776 [-0.060, +0.004] |
| tool calls, 83 rows with no prompt in training | 0.751 | 0.787 | 0.727 [-0.072, +0.020] |

Slang is up a lot. Tool calls hold within the interval. Math drops about 13 points at the default sampling.

At top_p 0.9 (one read, chosen after the 1.0 reads), the committed-answer math score is 0.935 for the base and 0.885 [-0.090, -0.010] for the entry, with slang at 0.61.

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
