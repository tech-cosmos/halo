# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini (the main row times Inkling-2-Small's tokenizer, which Mini ships too)
- Category (optimization tracks): data-processing (main row); sft-step-time reported as an additional phase
- Reference row (optimization tracks): inkling2-small-data-processing-cpu16; additional phase inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: <!-- TODO(user) -->

## What changed and why

Two sets of changes, in two phases of a run. Data preparation: the opt-mistral entry's three text-bake changes in
`halo/data/`, the same code. Text mode maps a batch per call through the fast backend, fork map workers inherit the
map callable, and the rejected-row filter works over the Arrow buffers in one process. Packed rows stay byte for byte
what the base bakes. Step time: Inkling 2's routed experts combine gate and up with a softcapped SwiGLU that ran as
eager elementwise ops in both directions. It is now a fourth mode of Halo's fused GLU Triton kernel
(`halo/kernels/fused_glu.py`), and Inkling 2's EP MoE layer switches to it when fused GLU is on and a CPU probe finds
it equal to the model's own activation. Each op rounds as ATen does, so outputs and gradients match eager bit for bit.
The two sets share no file.

## Why the main row is a CPU row

The organizers said on Dec 11 that LoRA reference rows cannot be a main row. Every Inkling step-time row in the kit is
LoRA (`inkling2-mini-sft-lora-1gpu`, `inkling2-small-sft-lora-ep4`), so the main row is the CPU data-processing row.
We report the step-time result as an additional phase for completeness and do not know whether it is scored.

## Result

Main row `inkling2-small-data-processing-cpu16`, judged by `compare.py run` against `base_commit`, 3 interleaved
repeats a side: 3,249.6 -> 4,759.9 rows/s, gain 1.4648, every check ok on every repeat (inputs, batch_digests,
cold_launches, whole_launch). Hardware: 16 map workers pinned to 16 physical cores, one hardware thread each, of a
32-vCPU HF Jobs cpu-performance machine (AMD EPYC 7R13 Processor, 2 threads per core, 2 NUMA nodes, the 16 cores split
across them); the row uses no GPU. Beside it, `inkling2-small-tokenization-cpu16` times the tokenize stage inside the
same bake: 3,662,371.8 -> 5,496,941.9 text-tokens/s, gain 1.5009. It supports the main row and is not another phase.

Additional phase `inkling2-mini-sft-lora-1gpu`, 1x H200, judged the same way, seed 42: 2,458.8 -> 2,675.9
tokens/s/GPU, gain 1.0883, every check on every repeat. The kit's per-point table and result block are in
`competition/results/inkling2-mini-sft-lora-1gpu/compare.log`. It was measured before the data changes were merged;
they act only before step 1.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base 85b2d5569cf63d621ebe72243f0675e353854675 --repeats 3
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

The first two run on CPUs only; one launch of the head took 37.2 s on that machine, plus the first download of
the tokenizer and the sample. The third is the additional phase: 1 GPU, measured
on H200, about 1.41 minutes a launch.

## What it builds on

Nothing.

## Limits

The main row was measured on one CPU machine type and one corpus sample. The step-time gain is the combine alone,
measured only on H200 and only on Inkling-2-Mini; peak memory is unchanged. The rest is in `limitations` in
submission.yaml.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
