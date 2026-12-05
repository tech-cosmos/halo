# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16 (revision fb3313d2)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @tech-cosmos
- Status: NOT READY. Seed 2 of the recipe fails the regression check (see Limits); the recipe needs a change
  that passes it on three new seeds.
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Ministral-3-8B-Instruct-2512 learns to write an SVG drawing from a plain-language layout spec (shapes, colours,
counts, positions, sizes and relations on a given canvas). A seeded procedural generator (`competition/svg/generator.py`)
draws each spec with machine-readable constraints and one gold SVG. A pure-Python verifier (`verifier.py`) parses the
answer's SVG subset and checks every constraint, so the score needs no judge model. The recipe is one SFT run of
Halo's `scripts/training/sft.py`, driven by `rounds.py`: a rank-32 LoRA on the language model's projections, trained
on gold answers to specs of six trained families on nine canvas sizes. Its config is
`examples/sft/ministral3/ministral3-8b-svg-warmup-lora.yaml`. Two families (symmetry, grid) and one canvas size (250x400) never appear in training.

Generator, verifier, eval and recipe are those of our ft-hf entry on Qwen3-4B-Instruct-2507, unchanged. For this
model, `textgen.py` loads the image-text composite for text-only chats. Training and eval both render prompts with
`jinja-templates/ministral3/ministral3-fixed-date.jinja`, Mistral's hub template with one edit: the default system
prompt no longer states the day it renders, so a prompt reads the same on any day. On dev set 3 the base
model passes 0.300 with the hub template and 0.280 with the edited one; every number here uses the edited one.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

The headline is the pass rate over all eight families, what `eval.py` prints first: the share of specs whose SVG
passes every constraint. On eval sets 31, 32 and 33, 600 specs with greedy decoding on one RTX 6000 PRO, it is
**0.280** for the base model and **0.753** for the mean of the three adapters, trained with `--seed` 0, 1 and 2:
0.7450, 0.7433, 0.7717. The gain, mean minus base, is +0.4733, with a paired bootstrap 95% interval of +0.4294 to
+0.5161. The sets were named before any adapter existed and
were scored once, after the three trainings.

| Pass rate (trained = mean of three seeds), sets 31-33 | base | trained |
|---|---|---|
| all eight families (600 specs) | 0.280 | 0.753 |
| trained families, seen canvases (368 specs) | 0.2989 | 0.9185 |
| trained families, held-out canvas 250x400 (82 specs) | 0.2683 | 0.8659 |
| held-out families symmetry and grid (150 specs) | 0.2400 | 0.2867 |
| all eight families, without the 3 specs that match a training row (597 specs) | 0.2781 | 0.7521 |

On the held-out families the change is +0.0467 with an interval from -0.0311 to +0.1289, so no gain is shown there.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

Train on one GPU, score a model on one eval set, and rebuild the training dataset with its overlap check; seeds 0,
1 and 2 differ only in `--seed`:

```bash
python competition/svg/rounds.py --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
python competition/svg/eval.py --model <hub id or adapter directory> --seed <N>
python competition/svg/build_dataset.py --publish <empty dir> --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
```

The eval specs are generated on the fly: `eval_specs(N, 25)` gives 25 specs for each of the eight families per
seed. The 2,400 steps ran in 3 or 4 chunks of under 49 minutes. Each chunk resumed the last complete checkpoint
exactly, with its optimizer, scheduler and RNG state, on the same cosine schedule. Peak GPU memory was 36,384 MiB.

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- The training teaches the six trained families; on the two held-out families the interval spans 0.
- Seed 2 fails the verifier's gate, which wants a readable SVG that draws something, on 21 of 600 final specs and 7 of 200 dev specs; the
  base model and seeds 0 and 1 fail it on none.
- Sets 31-33 were named after the training draws, so 3 of their 600 specs match a training row of one seed exactly
  and 2 more are near duplicates of one; the last table row leaves out the 3 exact matches only.
- The eval is our own generator and verifier and measures this task only. A separate check on math, knowledge,
  instruction following and tool calls found no area whose interval lies below 0 for seeds 0 and 1; the knowledge
  and tool-call intervals span 0.
- Seed 2 fails that check in all four areas: math -0.033, knowledge -0.365, instructions -0.126 and tool calls
  -0.693, each interval below 0. It writes no SVG off-task; it stops calling tools, answers multiple choice in prose
  and repeats itself. The judges retrain from the recipe with their own seed, so the entry is not ready.
  Its training ran the same way as seeds 0 and 1; data of SVG answers only leaves off-task replies unconstrained.
  This finding is why the next recipe mixes in anchor rows, the base model's own replies to general prompts; that
  recipe is not trained yet.
- Reinforcement learning was not tried on this model, and the vLLM path of `eval.py` was not run for it.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
