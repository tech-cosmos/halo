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
- Branch of the public fork that holds the final code: `opt/inkling-swiglu`

## What changed and why

Two sets of changes, in two phases of a run. Data preparation: the opt-mistral entry's three text-bake changes in
`halo/data/`, the same code. Text mode maps a batch per call through the fast backend, fork map workers inherit the map
callable, and the rejected-row filter works over the Arrow buffers in one process. Packed rows stay byte for byte what
the base bakes. Step time: Inkling 2's routed experts combine gate and up with a softcapped SwiGLU that ran as eager
elementwise ops in both directions. It is now a fourth mode of Halo's fused GLU Triton kernel
(`halo/kernels/fused_glu.py`), and Inkling 2's EP MoE layer switches to it when fused GLU is on and a CPU probe finds it
equal to the model's own activation. Each op rounds as ATen does, so outputs and gradients match eager bit for bit. Also
on step time, Inkling-2-Mini's looped decoder replays every pass under reentrant gradient checkpointing (48 layer calls
a step). A loop plan for SFT fixes that: `gradient_checkpointing_plan: loop`, the new SFT default, while `off` restores
full checkpointing. From step 2 it measures fully checkpointed steps and projects peak memory to `max_length`. It then
keeps the activations of as many layer calls as fit 85% of the card, and those calls skip their replay. It applies only
on one GPU, with reentrant checkpointing and padded, non-packed text rows. A fused CUDA mix
(`halo/kernels/message_gate.py`) runs the looped layers' message gate; its output matches the eager ops byte for byte
where the CUDA build's `tanh_backward` uses a fused multiply-add, as the image's does. Last, Inkling 2's block and
message attention residuals (a learned query attending over the RMS-normalized finished blocks) ran as an fp32
concatenation, a multi-pass RMSNorm and two matmuls. They now run as one Triton kernel per direction
(`halo/kernels/block_attention_residual.py`), warmed at load, that reads each position's states once and saves only its
inputs. It is not bit-identical: its fp32 sums run in another order. Then Inkling 2's relative-position flex attention
ran a batch one row at a time through indexed slices, and each slice's backward built a zero gradient the size of the
whole batch; it now splits the batch once (`halo/models/attention/inkling2_relative_flex.py`), with outputs and
gradients unchanged bit for bit.

Last, two norms ran as eager ops. Inkling 2 normalizes each 128-wide query and value head with an unweighted RMSNorm.
Inkling-2-Mini's message gate normalized its two inputs, concatenated them and cast the result in five steps. Both now
run on one Triton kernel per direction (`halo/kernels/unweighted_rms_norm.py`), warmed at load. It sums each row in
ATen's order and rounds as the eager graph does. The gate's backward hands each input's two gradient terms to autograd
in eager's order, so outputs and gradients stay bit for bit what they were. The data and step-time sets share no file.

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

Additional phase `inkling2-mini-sft-lora-1gpu`, 1x H200, judged the same way, seed 42: 2,464.2 -> 3,878.5 tokens/s/GPU,
gain 1.5739, all 9 points outside noise, every check on every repeat. The kit's per-point table and result block are in
`competition/results/inkling2-mini-sft-lora-1gpu/compare.log`, measured on commit 8da2bdf0, whose code this branch
carries with ruff format applied (whitespace only).

The residual kernel makes the run differ from the base. The batch split and the norm kernel change no bit: every step's
loss and gradient norm equal the rows measured without them, on 9c530c45 and 4014148b. The 25-step mean loss moves by at
most 0.07% per point and single steps by up to 2.29%. Single-step gradient norms differ by up to 8.3 times: ulp-level
differences flip about 3% of the MoE routing choices, and a 1-ulp change of the matmuls flips as many. With the routing
frozen, the kernel's gradient norm is within 6% of the matmuls' at the four probed steps.

The loop plan is on by default here and raises peak memory at the batch-1 points: 53.6/58.0/66.7/84.2 ->
70.2/91.2/114.2/109.9 GiB at 1k/2k/4k/8k. The largest-batch points keep their batch size and fall in peak (119.2 ->
109.2 GiB; 4k x5 136.6 -> 118.3). Without the norm kernel, on 4014148b: 2,463.9 -> 3,678.6, gain 1.4930. Without the
batch split, on 9c530c45: 2,468.3 -> 3,534.4, gain 1.4319. Filed before: the step-time changes without the residual
kernel at f51bf869 (2,460.7 -> 2,977.7, gain 1.2101, losses byte-equal), and the SwiGLU kernel alone at 570b5e57
(2,458.8 -> 2,675.9, gain 1.0883).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base 85b2d5569cf63d621ebe72243f0675e353854675 --repeats 3
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

The first two run on CPUs only; one launch of the head took 37.2 s on that machine, plus the first download of the
tokenizer and the sample. The third is the additional phase: 1 GPU, measured on H200, about 1.36 minutes a launch.

## What it builds on

Nothing.

## Limits

The main row was measured on one CPU machine type and one corpus sample. The step-time gain was measured only on
H200 and only on Inkling-2-Mini. The loop plan spends spare memory: peak rises at the batch-1 points, and since its
estimate cannot reserve memory, another process on the card or a later step above the estimate ends in an
out-of-memory error; `gradient_checkpointing_plan: off` turns it off. The residual kernel is not bit-identical and was
measured in a row only at Inkling-2-Mini's width. The rest is in `limitations` in submission.yaml.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
