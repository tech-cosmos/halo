# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time (main row); data-processing as the second phase
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2; second phase gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: `alt/opt-gemma-steptime`

## What changed and why

Two sets of changes, in two phases of a run. Step time: six changes to Halo's SFT step on Gemma 4 26B-A4B with EP2.
The EP grad clip stops walking the module tree every step, AdamWBF16 uses its multi-tensor launch on Hopper, the
expert-gradient divide folds into the optimizer's grad scale, Gemma 4's RoPE runs as one Triton launch each way
(`halo/kernels/rotary.py`), and the head_dim-512 global attention layers past a score budget keep SDPA's forward and
recompute the backward over query chunks. Data preparation: the opt-mistral entry's three text-bake changes in
`halo/data/`, the same code. Text mode maps a batch per call through the fast backend, fork map workers inherit the
map callable, and the rejected-row filter works over the Arrow buffers in one process. The two sets share no file.

## Result

Main row `gemma4-26b-a4b-sft-ep2`, 2x B200, judged by `compare.py run` against `base_commit`, 3 interleaved repeats a
side, seed 42: 10,112.3 -> 11,852.1 tokens/s/GPU, gain 1.1721, the geometric mean over the 7 points both sides fit (at
8k, batch 1 is also the largest batch that fits, so the table lists that point twice). Every check passed on every
repeat. The 16k and 32k points do not fit on either side.

| Point | Base | Head | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 4,441.1 | 4,743.4 | 1.068 |
| seq 1k, largest batch that fits (8) | 13,789.4 | 14,922.9 | 1.082 |
| seq 2k, batch 1 | 8,195.8 | 8,852.4 | 1.080 |
| seq 2k, largest batch that fits (4) | 15,340.1 | 16,659.9 | 1.086 |
| seq 4k, batch 1 | 11,613.0 | 12,588.4 | 1.084 |
| seq 4k, largest batch that fits (2) | 12,253.8 | 16,388.9 | 1.337 |
| seq 8k, batch 1 | 9,869.0 | 15,254.1 | 1.546 |
| seq 8k, largest batch that fits (1) | 9,869.0 | 15,254.1 | 1.546 |

Second phase `gemma4-26b-a4b-data-processing-cpu16`, judged the same way with 3 interleaved repeats a side: 2,797.0 ->
5,177.1 rows/s, gain 1.8509, every check ok. Beside it, `gemma4-26b-a4b-tokenization-cpu16`: 3,028,452.8 ->
5,733,356.0 text-tokens/s, gain 1.8932. Hardware: 16 map workers pinned to CPUs 0-15 of a 24-CPU H200 sandbox; the row
uses no GPU. The step-time result was measured before the data changes were merged; they act only before step 1.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 2048x1
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base 85b2d5569cf63d621ebe72243f0675e353854675 --repeats 3
```

The first needs 2 GPUs and was measured on B200, about 1 minute a launch. The second runs on CPUs only.

## What it builds on

Nothing.

## Limits

One of the six step-time changes is not bit-identical in the backward: the global attention layers past the budget
round their gradients differently, closer to fp64 than SDPA's. The other changes keep every bit as far as the kit
checks. The rest is in `limitations` in submission.yaml.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
