# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Qwen3-4B-Instruct-2507 learns to write an SVG drawing from a plain-language layout spec (shapes, colours, counts,
positions, sizes and relations on a given canvas). A seeded procedural generator (`competition/svg/generator.py`)
draws each spec with machine-readable constraints and one gold SVG. A pure-Python verifier (`verifier.py`) parses the
answer's SVG subset and checks every constraint, so the score needs no judge model. The recipe is one SFT run of
Halo's `scripts/training/sft.py`: a rank-32 LoRA on gold answers to specs of six trained families on nine canvas
sizes (`examples/sft/qwen3/qwen3-4b-svg-warmup-lora.yaml`, driven by `rounds.py`). Two families (symmetry, grid)
and one canvas size (250x400) never appear in training, so the eval can show what carries over. Offline GRPO in
rounds on top of the SFT adapter (`rounds.py` without `--rounds 0`) was tried twice and gained nothing outside
noise over the SFT run on the dev set; it is not in the recipe.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

<!-- Not filled yet: the numbers come from the final scoring of the base and the three kept adapters (seeds 0, 1,
2) on eval sets 7, 8, 9, with sets 0, 1, 2 beside them, and go into result in submission.yaml first. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

Train (one GPU; seeds 0, 1 and 2 differ only in `--seed`), score a model on one eval set, and rebuild the training
dataset with its overlap check against every eval and dev set:

```bash
python competition/svg/rounds.py --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
python competition/svg/eval.py --model <hub id or adapter directory> --seed <N>
python competition/svg/build_dataset.py --publish <empty dir> --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
```

The eval specs are generated on the fly: `eval_specs(N, 25)` gives 25 specs for each of the eight families per
seed. Decoding is greedy. The seed-0 adapter was trained at commit d86cd79c on a training file this tree's
`rounds.py` writes byte for byte; seeds 1 and 2 were trained at fa61ccfb.

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- On the two held-out families the trained adapters pass less often than the base model: the training teaches the
  six trained families and does not carry to the unseen mirror and lattice relations.
- The eval is our own generator and verifier and measures this task only. A separate check
  on math, knowledge, instruction following and tool calls looked for regressions against the base.
- Eval sets 0, 1 and 2 were scored during development, dev set 3 chose between recipes, and sets 7, 8 and 9 were
  scored once, after the recipe was fixed.
- Eval set 4 was scored once in development, on the seed-0 adapter and the 600-step reference. It was not on the
  never-train list, so three of its 200 specs (count family) are also in seed 0's training rows under another
  wording; seeds 1 and 2 hold none. Set 4 is not a reported set.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
