# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time (main row); data-processing as the second phase
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu; second phase inkling2-small-data-processing-cpu16
- Best-use tracks: none
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: <!-- TODO(user) -->

## What changed and why

Two sets of changes, in two phases of a run. Step time: Inkling 2's routed experts combine gate and up with a
softcapped SwiGLU that ran as eager elementwise ops in both directions. It is now a fourth mode of Halo's fused GLU
Triton kernel (`halo/kernels/fused_glu.py`), and Inkling 2's EP MoE layer switches to it when fused GLU is on and a
CPU probe finds it equal to the model's own activation. Each op rounds as ATen does, so outputs and gradients match
eager bit for bit. Data preparation: the opt-mistral entry's three text-bake changes in `halo/data/`, the same code.
Text mode maps a batch per call through the fast backend, fork map workers inherit the map callable, and the
rejected-row filter works over the Arrow buffers in one process. The two sets share no file.

## Result

Main row `inkling2-mini-sft-lora-1gpu`, 1x H200, judged by `compare.py run` against `base_commit`, 3 interleaved
repeats a side, seed 42: 2,458.8 -> 2,675.9 tokens/s/GPU, gain 1.0883, the geometric mean over the 9 points both sides
fit (at 16k, batch 1 is also the largest batch that fits, so the table lists that point twice). Every check passed on
every repeat. The 32k points fit on neither side, and seq 1k, batch 1 is within noise, counted as 1.0.

| Point | Base | Head | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 1,189.5 | 1,226.5 | 1.031 |
| seq 1k, largest batch that fits (16) | 2,702.9 | 2,991.1 | 1.107 |
| seq 2k, batch 1 | 2,273.3 | 2,387.9 | 1.050 |
| seq 2k, largest batch that fits (8) | 2,868.8 | 3,186.4 | 1.111 |
| seq 4k, batch 1 | 2,676.4 | 2,959.6 | 1.106 |
| seq 4k, largest batch that fits (5) | 2,898.3 | 3,222.2 | 1.112 |
| seq 8k, batch 1 | 2,745.1 | 3,034.5 | 1.105 |
| seq 8k, largest batch that fits (2) | 2,816.4 | 3,123.2 | 1.109 |
| seq 16k, batch 1 | 2,612.6 | 2,875.4 | 1.101 |
| seq 16k, largest batch that fits (1) | 2,612.6 | 2,875.4 | 1.101 |

Second phase `inkling2-small-data-processing-cpu16`, judged the same way with 3 interleaved repeats a side: 3,249.6 ->
4,759.9 rows/s, gain 1.4648, every check ok. Beside it, `inkling2-small-tokenization-cpu16`: 3,662,371.8 ->
5,496,941.9 text-tokens/s, gain 1.5009. Hardware: 16 map workers pinned to 16 physical cores, one hardware thread
each, of a 32-vCPU HF Jobs cpu-performance machine (AMD EPYC 7R13 Processor, 2 threads per core, 2 NUMA nodes, the 16
cores split across them); the row uses no GPU. The rows time Inkling-2-Small's tokenizer, which Inkling-2-Mini ships
too. The step-time result was measured before the data changes were merged; they act only before step 1.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base 85b2d5569cf63d621ebe72243f0675e353854675 --repeats 3
```

The first needs 1 GPU and was measured on H200, about 1.41 minutes a launch. The second runs on CPUs only.

## What it builds on

Nothing.

## Limits

The step-time gain is the combine alone, measured only on H200 and only on Inkling-2-Mini; peak memory is unchanged.
The data side was measured on one CPU machine type and one corpus sample. The rest is in `limitations` in
submission.yaml.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
