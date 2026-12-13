# Facts for the opt-inkling entry writeup

Facts and plain descriptions, with sources, for the people who write SUBMISSION.md. Nothing here is prose for the
submission. "In-job" means base and head ran interleaved in one job with the kit's `compare.py run`, 3 launches a
side, every check the kit runs; a ratio "outside noise" is the kit's own judgment. Logs are named by their file in
the team's run-log folder, with the first 16 hex characters of their sha256; the judged one is committed.

## Identity

| | |
|---|---|
| Track | opt-inkling, category data-processing (`optimization.category: data-processing`), main row `inkling2-small-data-processing-cpu16`; step time on `inkling2-mini-sft-lora-1gpu` is an additional phase |
| Main row choice | The organizers said on Dec 11 (Discord #support, admin) that LoRA reference rows cannot be a main row. The kit's Inkling step-time rows are both LoRA (`inkling2-mini-sft-lora-1gpu`, `inkling2-small-sft-lora-ep4`), so the main row is a CPU row. Of the two, data-processing times the whole bake; tokenization times the tokenize stage inside it, so it supports the main row and is not a second phase. The step-time result is reported for completeness; whether it is scored is the organizers' call |
| Step-time row | `inkling2-mini-sft-lora-1gpu` (rows.yaml: `scripts/training/sft.py`, python, nproc 1, LoRA r16 on the text attention, EP1, reentrant gradient checkpointing, unit tokens) |
| Model | `thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| Data | the kit's UltraChat rows (`HuggingFaceH4/ultrachat_200k`, `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`) |
| Base | `85b2d5569cf63d621ebe72243f0675e353854675` (whitecircle/halo competition) |
| Measured head | Step time: `8da2bdf085ec3f9e10998e2826fc9ee60b67e89d` (SwiGLU kernel, loop plan, message gate, attention-residual kernel, relative-flex batch split and unweighted RMS norm kernel, with the data changes); outside `competition/` this branch holds the 8da2bdf0 code with ruff format applied to two of its files (whitespace only, the same syntax tree). Superseded rows: `4014148b51679e9ee0ff61cd70b3a795ac139059` (without the norm kernel), `9c530c452c6f5440a5e0846122c768522f582e14` (without the batch split), `b6597e4a32a6f2bbc1cd90089ce45bd2d6efdd54` (without the residual kernel), `b51d4d543c2ed89b00714f8a6cb4dc251b8b280e` (SwiGLU only) |
| Branch | `opt/inkling-swiglu`: dc8ee49c (4682226f merged with work's data-preparation changes), then b6597e4a (loop plan and message gate) merged on 2026-12-13 with no conflict, then 9c530c45 (attention-residual kernel, five commits on f51bf869) and 4014148b (relative-flex batch split, three commits on 9c530c45), their code brought on as one commit, e9403145, on 2026-12-13; then 8da2bdf0 (unweighted RMS norm kernel, seven commits on 4014148b), its code brought on as one commit and ruff format applied in a second on 2026-12-13; the competition files sit on top and change no code |
| Diff vs base | Outside `competition/`: 35 files, +2,315/-176. Unweighted RMS norm kernel: 5 files, +509/-6 (`halo/kernels/unweighted_rms_norm.py` (new), `halo/models/families/inkling2.py`, `tests/gpu/models/test_inkling2_unweighted_rms_norm.py` (new), `tests/gpu/manifest.py`, `agent-docs/models/inkling2.md`). Relative-flex batch split: 2 files, +62/-5 (`halo/models/attention/inkling2_relative_flex.py`, `tests/gpu/models/test_inkling2_relative_flex.py`). Attention-residual kernel: 6 files, +448/-41 (`halo/kernels/block_attention_residual.py` (new), `halo/models/families/inkling2.py`, `halo/models/introspection/param_roles.py`, `halo/model_loading/liger/fused_modules.py`, `tests/gpu/models/test_inkling2_block_residual.py`, `agent-docs/models/inkling2.md`). Loop plan and message gate: 13 files, +765/-66 (`halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/gradient_checkpointing_plan.py`, `halo/configs/sft.py`, `halo/entrypoints/script.py`, `halo/kernels/message_gate.py` (new), `halo/models/families/inkling2.py`, three test files, four doc pages). Before that merge: Data preparation: 9 files, +318/-50, the opt-mistral entry's code byte for byte; the two sets share no file. Step time: 6 files, +217/-12: `halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `tests/cpu/parallelism/test_fused_glu_activation_gates.py`, `tests/gpu/kernels/test_fused_glu.py`, `agent-docs/models/inkling2.md`, `agent-docs/optimization/liger-kernels.md` |
| Hardware | 1x NVIDIA H200 on a Daytona sandbox, 24 CPUs; every run under the team's one-job GPU lock, 0 MiB GPU memory in use at the start of each run |
| Sensitive paths | `halo/kernels/fused_glu.py` and `halo/distributed/expert_parallel/families/**` are in `.github/sensitive-paths`. The participant approved this exact scope on 2026-12-10 at 20:40 UTC, after reading the mechanism and blast radius, before the code was written. No dependency, lock, image, config key or environment variable is added. The loop plan and message gate touch no listed path; they add the value `loop` to `gradient_checkpointing_plan` and make it SFT's default. The participant approved merging commit b6597e4a on 2026-12-13 at 04:00 UTC, on a written account of its mechanism, blast radius and measured row. The attention-residual kernel touches no listed path. The relative-flex batch split touches no listed path. The unweighted RMS norm kernel touches no listed path; the participant approved bringing 8da2bdf0 onto this branch on 2026-12-13 at 22:23 UTC, on the condition, checked before the merge, that its row verify from the raw files with every step's loss and gradient norm equal to 4014148b's. The participant approved bringing both, 9c530c45 and 4014148b, onto this branch on 2026-12-13 at 18:15 UTC, on a written account of the kernel's mechanism, its difference from the base and the measured row |

## What changed and why it is faster

Inkling 2's routed experts combine gate `g` and up `u` with a softcapped SwiGLU:
`cap_g*tanh(g/cap_g) * sigmoid(g) * cap_u*tanh(u/cap_u)` (transformers' `Inkling2SoftcappedSwiGLU`, caps from
`mlp_gate_softcap` / `mlp_up_softcap`). On the base it runs as eager elementwise ops, forward and backward.

| # | Commit | Files | What it does | Bits |
|---|---|---|---|---|
| 1 | b46b2882 | `halo/kernels/fused_glu.py` | A fourth constexpr mode `_SOFTCAPPED_SILU = 3` in the existing `_glu_fwd` / `_glu_bwd` Triton kernels. The two caps go through the kernel's existing runtime `alpha` / `limit` arguments, so no signature changes; `GluCombine.softcapped_swiglu()` sits beside the SiLU, GELU-tanh and clamped modes, which are unchanged. `resolve_softcapped_glu_mul` probes on CPU that a module computes this function before the fused combine is used for it. | identical to eager, forward and both gradients |
| 2 | b46b2882 | `halo/distributed/expert_parallel/families/inkling2.py` | `EPInkling2MoELayer._adopt_expert_compute` (inherited by `EPInkling2LoopMoELayer`) latches the fused combine when `fused_glu_enabled()` and the probe passes; otherwise it keeps `experts.act_fn.forward`, as the base does. `HALO_FUSED_GLU=0` keeps the eager combine. The EP warm-up already runs the latched combine, so the kernel compiles at load, not mid-run. | identical |
| 3 | b51d4d54 | `agent-docs/models/inkling2.md`, `agent-docs/optimization/liger-kernels.md` | Docs: the fused mode and where it applies. | n/a |

Also in b46b2882, disclosed beside rows 1 and 2 (Pope 06:14Z Dec 12; source: `git diff 85b2d556 b46b2882`):
- `softcapped_silu_mul_eager` (`fused_glu.py`): an eager form that upcasts to fp32 and casts back. `GluCombine` runs it on
  non-CUDA tensors (`__call__` / `packed` fall back to `_eager`), and `resolve_softcapped_glu_mul` compares `act_fn` against
  it on CPU. The GPU bit-identity test also asserts it `torch.equal` to `Inkling2SoftcappedSwiGLU`.
- Packed path: with a `GluCombine` latched, `_glu_combine_packed` (`moe_layer/compute.py`) runs the fused packed kernel
  (reads `[gate | up]` in place, returns one gradient buffer) instead of chunk + eager forward. The bit-identity test
  covers the packed call.
- `GluCombine.name` is `softcapped_swiglu`, so the EP layer's INFO line (`glu_combine=`) changes from `forward`.
- The latch is an implementation swap, not a bug fix: the base's eager combine was correct, only slower, and
  `HALO_FUSED_GLU` had no effect on Inkling 2 before. Rows 1 and 2 are not separable (row 2 without row 1 has nothing to
  latch), so the gain belongs to the pair.

How it stays bit-identical: each op in the kernel reproduces ATen's rounding. Per-op probe on H200, 4,194,304
elements each (log `1210T203221-bake-b46b28823e.log`, `a066548bcce82f1d`):

| Op | Kernel form | Mismatches vs ATen | Rejected form | Mismatches |
|---|---|---|---|---|
| `x / cap` | `x * div_rn(1, cap)` | 0 | true division | 1,174,391 |
| `tanh` | libdevice `tanh` | 0 | | |
| `sigmoid` | `div_rn(1, 1 + exp(-x))` | 0 | `tl.sigmoid` | 1,715,635 |
| tanh backward | `g * fma(-t, t, 1)` | 0 | unfused `g * (1 - t*t)` | 1,261,209 |
| sigmoid backward | `g * (1 - s) * s` | 0 | | |

Microbenchmark, fwd+bwd of the combine alone (log `1210T204419-bake-b46b28823e.log`, `375ba794062f1284`): 32,768 rows
2.591 → 0.439 ms, 65,536 rows 5.076 → 0.854 ms (5.9x each).

Why it matters on this row: at 4096x1 the eager combine costs an estimated 169 ms a step (48 layers × (1.04 ms fwd +
2.48 ms bwd) in a microbenchmark), about 11% of the base's 1.53 s step. Estimate, not a profile reading.

## Additional phase, step time: judged result

`compare.py run inkling2-mini-sft-lora-1gpu --base 85b2d556` then `compare.py report`, on the H200, head 8da2bdf0,
out dir `/scratch/reference/results/bake-s347-row` on the sandbox, one detached launch under the team's GPU lock,
2026-12-13 19:25 to 22:15 UTC. `REPORT rc 0`. Log: `competition/results/inkling2-mini-sft-lora-1gpu/compare.log`
(= `1213T223227-dean-8da2bdf085.log`, sha256 `d67faf733d07bc4a`, the kit's `compare.py report` over that out dir).
The Dean recomputed the block from the raw files (Dean s776, 2026-12-13 22:27 UTC, `1213T222744-dean-8da2bdf085.log`,
`b221deec1a822661`): geometric mean 1.57393, every point's base and head repeats disjoint.

| Point | base tok/s/GPU | head tok/s/GPU | Ratio (kit) | Peak GiB base/head |
|---|---|---|---|---|
| 1k x1 | 1,229.5 | 1,769.8 | 1.439 | 53.6/70.2 |
| 1k x16 (base max) | 2,706.2 | 4,701.0 | 1.737 | 119.2/109.2 |
| 2k x1 | 2,236.1 | 3,500.2 | 1.565 | 58.0/91.2 |
| 2k x8 (base max) | 2,867.3 | 4,658.2 | 1.625 | 119.2/109.2 |
| 4k x1 | 2,685.9 | 4,842.9 | 1.803 | 66.7/114.2 |
| 4k x5 (base max) | 2,900.1 | 4,513.3 | 1.556 | 136.6/118.3 |
| 8k x1 | 2,741.1 | 4,282.6 | 1.562 | 84.2/109.9 |
| 8k x2 (base max) | 2,813.2 | 4,187.6 | 1.489 | 119.2/109.2 |
| 16k x1 (= base max) | 2,614.7 | 3,735.0 | 1.428 | 119.2/109.2 |
| 32k x1 / max | not measured | not measured | fits on neither side | -/- |

Row: baseline 2,464.2 → value 3,878.5 tokens/s/GPU, gain 1.5739 (+57.39%), geometric mean over the 9 points both
sides fit, all 9 outside noise. Checks on every repeat: finite_loss, batch_digests, order, data, step1_loss,
loss_band, loss_mean. Update record 240/240 parameters on every point, as the first base repeat. Largest batches
16/8/5/2/1, the same on both sides and the same as the superseded rows. Peaks against the 4014148b row: 0.0 to 0.2
GiB lower at every point but 4k x1 (113.2 → 114.2). The gain belongs to the six step-time changes together; no row
splits it. Every step's loss and gradient norm, at every point and repeat, is byte-equal to the 4014148b row's
(head and base alike; Dean s776, same log), so the 9c530c45 row's are too. The 1k x1 head ran 1.8% slower than in
the 4014148b row and 2k x1 0.6% slower, the other seven points 6.2 to 8.0% faster; separate runs, not interleaved.

## Unweighted RMS norm kernel: bit-identical to the head before it

Inkling 2 normalizes each 128-wide query and value head with `Inkling2UnweightedRMSNorm` (fp32, no weight), and
Inkling-2-Mini's message gate normalizes the residual and the message at the hidden width, concatenates them and casts
to the down projection's dtype, all eager ops. `halo/kernels/unweighted_rms_norm.py` runs both as one Triton kernel
per direction, warmed at load per device and width. Each lane sums its 4 contiguous values per 128-wide chunk, then
the 32 lanes pair up halves first, the order of ATen's vectorized inner reduction, with `enable_fp_fusion=False`,
and every step rounds as the eager graph does. The gate's backward returns each input's gradient as the eager
graph's two terms in two slots, so autograd adds them to the mix's gradient in eager's order. A strided input, another
width, torch.compile, a call before the warm-up and a double backward take the eager graph.
- In-job A/B against 4014148b of the head norm alone (d8e28a0e, 3 repeats a side, `1213T172748` log): 1k x16 1.010,
  4k x5 1.000. Of the gate part, d2a0ba43 against e7978606: 1k x16 4,399.1 → 4,706.2 (1.070), 4k x5 4,234.6 →
  4,516.5 (1.067), both outside noise, 7/7 checks, 25-step fp32 losses and gradient norms equal over all launches.
- Tests: `tests/gpu/models/test_inkling2_unweighted_rms_norm.py` (outputs and gradients `torch.equal` to upstream's
  eager graph at the query, value and gate shapes in fp32 and bf16 on heavy-tailed rows, no variant compiled after
  the warm-up, each fallback): 8/8 on the H200 at 8da2bdf0; `test_inkling2_block_residual.py` 11/11 and
  `test_inkling2_relative_flex.py` 8/8 in the same job; ruff check clean.

## Superseded step-time result: without the norm kernel (4014148b)

`compare.py run inkling2-mini-sft-lora-1gpu --base 85b2d556` then `compare.py report`, on the H200, head 4014148b,
out dir `/scratch/reference/results/bake-s331-row` on the sandbox, one detached launch under the team's GPU lock,
2026-12-13 13:44 to 16:36 UTC. `KIT rc 0`, `REPORT rc 0`. Log:
`1213T163822-bake-4014148b51.log` (sha256 `105c2238672b448a`), the committed `compare.log` until 8da2bdf0. The Dean recomputed the block from the raw files (Dean s757, 2026-12-13 16:42 UTC,
`1213T164049-dean-4014148b51.log`, `77e73f82edf82b5f`): geometric mean 1.49297, every point's base and head
repeats disjoint.

| Point | base tok/s/GPU | head tok/s/GPU | Ratio (kit) | Peak GiB base/head |
|---|---|---|---|---|
| 1k x1 | 1,223.8 | 1,801.7 | 1.472 | 53.6/70.3 |
| 1k x16 (base max) | 2,703.5 | 4,358.8 | 1.612 | 119.2/109.3 |
| 2k x1 | 2,247.9 | 3,522.4 | 1.567 | 58.0/91.3 |
| 2k x8 (base max) | 2,869.9 | 4,313.6 | 1.503 | 119.2/109.3 |
| 4k x1 | 2,682.9 | 4,495.7 | 1.676 | 66.7/113.2 |
| 4k x5 (base max) | 2,898.9 | 4,193.5 | 1.447 | 136.6/118.3 |
| 8k x1 | 2,741.1 | 3,988.8 | 1.455 | 84.2/110.1 |
| 8k x2 (base max) | 2,816.3 | 3,909.6 | 1.388 | 119.2/109.3 |
| 16k x1 (= base max) | 2,611.7 | 3,515.8 | 1.346 | 119.2/109.3 |
| 32k x1 / max | not measured | not measured | fits on neither side | -/- |

Row: baseline 2,463.9 → value 3,678.6 tokens/s/GPU, gain 1.4930 (+49.30%), geometric mean over the 9 points both
sides fit, all 9 outside noise. Checks on every repeat: finite_loss, batch_digests, order, data, step1_loss,
loss_band, loss_mean. Update record 240/240 parameters on every point, as the first base repeat. Largest batches
16/8/5/2/1, the same on both sides and the same as the superseded rows; peaks equal the 9c530c45 row's at every
point. The gain belongs to the five step-time changes together; no row splits it. Every step's loss and gradient
norm, at every point and repeat, is byte-equal to the 9c530c45 row's (head and base alike; Dean s757, same log).

## Relative-flex batch split: bit-identical to the head before it

`inkling2_relative_flex_attention` (`halo/models/attention/inkling2_relative_flex.py`) runs the flex kernel one batch
row at a time (each row has its own block mask). It indexed `query`, `key`, `value` and `position_bias` with
`[row : row + 1]`; each `SliceBackward` writes a zero gradient the size of the whole batch and autograd sums one per
row, so the backward's cost grew with the square of the batch. It now takes the rows from one `split(1)` per tensor
(one concatenation in the backward), and the whole tensors at batch 1.
- Where it showed: the s331 breakdown of 9c530c45 at 4096x1 (`1213T122610-bake-9c530c452c.log`) put relative-flex
  attention at about 211 ms of an 873 ms GPU step, with about 40 ms of bias-gradient fills, slice copies and
  transposes; at 4k and 8k the 9c530c45 row's largest-batch points ran slower per token than batch 1 (4k x5 3,994.9
  against 4k x1 4,431.4; 8k x2 3,854.6 against 8k x1 3,952.9).
- Per call, old module against new, bf16, 18 shapes (`1213T123404-bake-68f4d597aa.log`, `274ca6f68c73b82a`): output
  and the gradients of the hidden states, query, key, value and sinks equal bit for bit in 18 of 18; forward and
  backward per call, sliding | full layer, 1k x16 40.50 → 24.92 | 39.75 → 24.78 ms, 2k x8 28.77 → 21.08 | 33.20 →
  26.03 ms, 4k x5 29.69 → 24.41 | 49.98 → 44.79 ms, 4k x1 5.61 → 5.28 | 9.57 → 9.30 ms.
- In-job A/B against 9c530c45, 3 interleaved repeats a side (`1213T123608-bake-ed6f8eb762.log`,
  `49a9018b6b9e1517`): 1k x16 3,656.1 → 4,358.3 (1.192), 4k x5 3,997.0 → 4,196.0 (1.050), both outside noise, 7/7
  checks, peaks equal.
- Tests: `tests/gpu/models/test_inkling2_relative_flex.py::batch_matches_rows` (a bf16 batch of three rows past the
  tile and the sliding window gives its rows' outputs and gradients alone, `torch.equal`, and the relative logits reach
  the graph through one autograd node): the file 8/8 on the H200 at ed6f8eb7 (same log). At 4014148b
  (`1213T134311-bake-4014148b51.log`, `ba9dc2a7df010d3e`): ruff check and format clean, the file's CPU tests 37
  passed, and the 25-step losses and gradient norms of the A/B's launches equal across all base and head repeats.

## Superseded step-time result: without the batch split (9c530c45)

`compare.py run inkling2-mini-sft-lora-1gpu --base 85b2d556` then `compare.py report`, on the H200, head 9c530c45,
out dir `/scratch/reference/results/bake-s314-row` on the sandbox, one detached launch under the team's GPU lock,
2026-12-13 08:30 to 11:23 UTC. `KIT rc 0`, `REPORT_RC=0`. Log: `1213T112413-bake-9c530c452c.log` (sha256
`cfdfee74a24c73dd`), the committed `compare.log` until 4014148b. The Dean recomputed the block from the raw files
(Dean s738, 2026-12-13 11:28 UTC).

| Point | base tok/s/GPU | head tok/s/GPU | Ratio (kit) | Peak GiB base/head |
|---|---|---|---|---|
| 1k x1 | 1,235.1 | 1,800.8 | 1.458 | 53.6/70.3 |
| 1k x16 (base max) | 2,707.4 | 3,659.9 | 1.352 | 119.2/109.3 |
| 2k x1 | 2,261.8 | 3,508.0 | 1.551 | 58.0/91.3 |
| 2k x8 (base max) | 2,869.8 | 3,958.1 | 1.379 | 119.2/109.3 |
| 4k x1 | 2,676.0 | 4,431.4 | 1.656 | 66.7/113.2 |
| 4k x5 (base max) | 2,900.9 | 3,994.9 | 1.377 | 136.6/118.3 |
| 8k x1 | 2,743.8 | 3,952.9 | 1.441 | 84.2/110.1 |
| 8k x2 (base max) | 2,814.1 | 3,854.6 | 1.370 | 119.2/109.3 |
| 16k x1 (= base max) | 2,614.4 | 3,486.4 | 1.334 | 119.2/109.3 |
| 32k x1 / max | not measured | not measured | fits on neither side | -/- |

Row: baseline 2,468.3 → value 3,534.4 tokens/s/GPU, gain 1.4319 (+43.19%), geometric mean over the 9 points both
sides fit, all 9 outside noise. Checks on every repeat: finite_loss, batch_digests, order, data, step1_loss,
loss_band, loss_mean. Update record 240/240 parameters on every point, as the first base repeat. Largest batches
16/8/5/2/1, the same on both sides and the same as the superseded rows. The gain belongs to the four step-time
changes together. Against f51bf869 (the three changes without the residual kernel), 3 interleaved
repeats each, the kernel alone gave 4k x1 3,493.6 → 4,403.8 (1.261, peak 114.3 → 113.2 GiB) and 8k x2 3,218.0 →
3,852.9 (1.197, peak 119.2 → 109.3 GiB), every check ok (`1213T060007-bake-39d0b1040b.log`,
`1213T061941-bake-af75ed705b.log`; code before the review fixes of 6a54371f/9c530c45).

## Residual kernel: not bit-identical

The kernel (`halo/kernels/block_attention_residual.py`, wired in `_attend_blocks`, `halo/models/families/inkling2.py`)
sums in fp32 in another order than the two matmuls it replaces. Per-step losses and gradient norms of the 9c530c45
row, median of three repeats a side, read from each launch's `recording.json` in `bake-s314-row`
(`1213T114341-bake-9c530c452c.log`); the judged 4014148b row's are byte-equal to them (Dean s757):

| Point | Step-1 loss base/head | Largest per-step loss difference, relative | 25-step mean loss base/head | Step with the largest gradient-norm difference relative to the base: ratio (base/head norm) | Base repeats equal |
|---|---|---|---|---|---|
| 1k x1 | 1.2744/1.2800 | 2.29% (step 4) | 0.8157/0.8156 | 1.79x base/head (step 6: 0.6963/0.3880) | yes |
| 1k x16 | 0.9255/0.9258 | 0.17% (step 11) | 0.9201/0.9206 | 4.16x head/base (step 24: 0.1435/0.5974) | yes |
| 2k x1 | 1.3998/1.4026 | 0.37% (step 19) | 0.8953/0.8960 | 1.28x head/base (step 20: 0.3314/0.4255) | yes |
| 2k x8 | 0.9852/0.9849 | 0.20% (step 11) | 0.9121/0.9127 | 1.48x head/base (step 6: 0.2486/0.3690) | yes |
| 4k x1 | 1.2130/1.2150 | 0.34% (step 6) | 0.8600/0.8598 | 8.32x head/base (step 23: 0.2323/1.9333) | yes |
| 4k x5 | 0.9932/0.9938 | 0.29% (step 12) | 0.9066/0.9069 | 1.52x base/head (step 16: 0.1822/0.1201) | yes |
| 8k x1 | 1.0791/1.0794 | 0.25% (step 14) | 0.8601/0.8601 | 2.04x head/base (step 11: 0.1584/0.3236) | yes |
| 8k x2 | 0.8743/0.8752 | 0.16% (step 3) | 0.8780/0.8782 | 1.29x base/head (step 19: 0.1421/0.1098) | yes |
| 16k x1 | 0.8588/0.8586 | 0.11% (step 2) | 0.8635/0.8634 | 2.23x head/base (step 19: 0.1157/0.2584) | yes |

Probes at identical parameters and batch (4096x1, the kit's config, seed 42; logs `1213T080113`, `1213T080641`,
`1213T081317` `-bake-9c530c452c.log`):
- Per call against fp64: forward relative error 1.3e-7 (matmuls 2.3e-7); state and partial gradients 1.7e-3 for both
  (bf16 rounding); query gradient below 1e-5 for both, at most 2.7 times the matmuls' on a single call.
- MoE routing: 7.7 to 11 thousand of 283 thousand token routings a step pick other top-k experts than the matmul pass
  at three steps of the base trajectory (6.7 of 246 thousand at step 23 of the head's), the same count for an
  fp64-exact residual.
- E1: ±1 fp32 ulp on the kernel's output, 12 seeds a step: each natural kernel spike (2.39x, 7.11x, 8.80x the
  matmuls' norm) falls into the band the matmuls occupy under the same noise in 36 of 36 seeds (step 23: 1.933 →
  0.217 to 0.224; matmuls 0.220). The matmuls under that noise: 1 spike of 2x or more in 72 seeds (2.02x).
- E2: 0 output and 0 path mismatches between each forward and its reentrant recompute, 0 backward fallbacks, saved
  tensors equal to the forward's; with checkpointing off the step-23 spike stays (1.9348).
- E3: with every top-k replayed from a matmul pass, no arm spikes and the kernel's norm is 1.000 to 1.055 times the
  matmuls'; the remaining whole-gradient difference is 9 to 16% for the kernel, 12 to 37% for an fp64 residual and 7
  to 38% for the matmuls with ulp noise, and 44% for the kernel at step 23.
- Not shown: at step 23 the matmul-with-noise and fp64 controls ran out of memory; the kernel's spike rate (3 of 50
  probed steps) against the reference perturbations' (2 of 122) is not distinguishable at these counts (Fisher
  p = .15), nor shown equal.
- Tests at 9c530c45 (`1213T072709-bake-9c530c452c.log`): `tests/gpu/models/test_inkling2_block_residual.py` 11/11 on
  the H200 (kernel against the matmuls at Mini's block and message shapes, Small's width, fp32 states, an odd width,
  fifteen blocks, trained and frozen queries, peak no higher; double backward, autocast, no-block and sixteen-block
  fallbacks, reentrant recompute; no kernel variant compiled after the warm-up); ruff check and format clean;
  `check_links` ok. CPU tests `tests/cpu/conventions` and `tests/cpu/models` filtered to inkling, layering, private,
  naming and prefix: 260 passed, 30 skipped at 6a54371f (`1213T065740-bake-6a54371fe0.log`).

## Superseded step-time result: the three changes without the residual kernel (filed until f51bf869)

`compare.py run inkling2-mini-sft-lora-1gpu --base 85b2d556` then `compare.py report`, on the H200, head b6597e4a,
out dir `/scratch/reference/results/opt-inkling-row-b6597e4a-vs-85b2d556` on the sandbox, one launch under the team's
GPU lock, 2026-12-12 22:07 to 2026-12-13 01:14 UTC. `KIT_RC=0`, `REPORT_RC=0`. Log:
`competition/results/inkling2-mini-sft-lora-1gpu/compare.log` at f51bf869 (sha256 `296abea1cecc2d85`). The Dean reran `report`
on the raw files (block identical, `result.json` unchanged) and hashed the float64 losses and gradient norms of all
25 steps per launch: one hash per point across the three base and three head repeats, at all 9 points.

| Point | base tok/s/GPU | head tok/s/GPU | Ratio (kit) | Peak GiB base/head |
|---|---|---|---|---|
| 1k x1 | 1,203.2 | 1,671.7 | 1.389 | 53.6/76.5 |
| 1k x16 (base max) | 2,707.9 | 3,074.0 | 1.135 | 119.2/119.2 |
| 2k x1 | 2,264.7 | 3,030.2 | 1.338 | 58.0/103.7 |
| 2k x8 (base max) | 2,867.1 | 3,288.6 | 1.147 | 119.2/119.2 |
| 4k x1 | 2,673.5 | 3,491.9 | 1.306 | 66.7/114.3 |
| 4k x5 (base max) | 2,898.6 | 3,323.7 | 1.147 | 136.6/136.6 |
| 8k x1 | 2,745.1 | 3,257.7 | 1.187 | 84.2/112.7 |
| 8k x2 (base max) | 2,813.1 | 3,216.7 | 1.143 | 119.2/119.2 |
| 16k x1 (= base max) | 2,612.4 | 2,955.3 | 1.131 | 119.2/119.2 |
| 32k x1 / max | not measured | not measured | fits on neither side | -/- |

Row: baseline 2,460.7 → value 2,977.7 tokens/s/GPU, gain 1.2101 (+21.01%), geometric mean over the 9 points both
sides fit, all 9 outside noise. Checks on every repeat: finite_loss, batch_digests, order, data, step1_loss,
loss_band, loss_mean. Update record 240/240 parameters on every point, as the first base repeat. Largest batches
16/8/5/2/1, the same on both sides and the same as the superseded row. The gain belongs to the three step-time
changes together; no row splits it. Losses and gradient norms of all 25 steps were byte-equal between base and head.

## Superseded step-time result: the SwiGLU kernel alone (filed until 570b5e57)

`compare.py run inkling2-mini-sft-lora-1gpu --base 85b2d556` then `compare.py report`, on the H200, out dir
`/scratch/reference/results/bake-full` on the sandbox. The run was split over several launches into one out dir;
the kit reads back launches it finished earlier, as it does on resume. The last launch printed `KIT rc 0`,
`REPORT rc 0` and the result block. Log: `competition/results/inkling2-mini-sft-lora-1gpu/compare.log`
(= `1211T021816-bake-b51d4d543c.log`, sha256 `dbce30d30696e6c1f17fda4c3d4d3438858e010f75634ca09bef986bad99ab1b`).
The manifest's `result` block was copied from that log by script.

| Point | base tok/s/GPU | head tok/s/GPU | Ratio (kit) | Peak GiB base/head |
|---|---|---|---|---|
| 1k x1 | 1,189.5 | 1,226.5 | 1.000 (within noise; raw 1.031) | 53.6/53.6 |
| 1k x16 (base max) | 2,702.9 | 2,991.1 | 1.107 | 119.2/119.2 |
| 2k x1 | 2,273.3 | 2,387.9 | 1.050 | 58.0/58.0 |
| 2k x8 (base max) | 2,868.8 | 3,186.4 | 1.111 | 119.2/119.2 |
| 4k x1 | 2,676.4 | 2,959.6 | 1.106 | 66.7/66.7 |
| 4k x5 (base max) | 2,898.3 | 3,222.2 | 1.112 | 136.6/136.6 |
| 8k x1 | 2,745.1 | 3,034.5 | 1.105 | 84.2/84.2 |
| 8k x2 (base max) | 2,816.4 | 3,123.2 | 1.109 | 119.2/119.2 |
| 16k x1 (= base max) | 2,612.6 | 2,875.4 | 1.101 | 119.2/119.2 |
| 32k x1 / max | not measured | not measured | fits on neither side | -/- |

Row: baseline 2,458.8 → value 2,675.9 tokens/s/GPU, gain 1.0883 (+8.83%), geometric mean over the 9 points both
sides fit, 8 outside noise. Checks on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band,
loss_mean. Update record 240/240 parameters on every point, as the first base repeat.

## Training unchanged

- Kit checks above, on every repeat of every point.
- Per-step losses (log `1210T210910-bake-b46b28823e.log`, `4f607f9c6685b543`): at 4096x1 and 8192x1, all 25 step
  losses of every base and head launch are equal (`ALL_IDENTICAL True`).
- Bit-identity tests (log `1210T204419-bake-b46b28823e.log`): `tests/gpu/kernels/test_fused_glu.py`
  `test_softcapped_swiglu_is_bit_identical_to_upstream` compares output and both gradients with
  `Inkling2SoftcappedSwiGLU` by `torch.equal` at caps (4.0, 25.0) (Inkling-2-Mini's) and (0.5, 0.3), fp32 and bf16,
  widths 1152 and 5: 8/8 pass. `test_the_switch_runs_the_softcapped_combine_eagerly_on_cuda` passes. The file's
  other 41 checks (the existing modes) pass: 50/50. `tests/cpu/parallelism/test_fused_glu_activation_gates.py`:
  20 passed, including both Inkling 2 EP layers latching the kernel at their own caps, the latched combine equal to
  upstream bit for bit (two dtypes), the switch keeping the upstream forward, and the resolver latching only the
  function it computes.
- Ruff check and format clean on the touched files (log `1210T203221-bake-b46b28823e.log`).

## Main row: data preparation

The three text-bake changes of the opt-mistral entry (branch `work`), the same code byte for byte: 9 files under
`halo/data/`, `tests/cpu/data/` and `agent-docs/data/`, +318/-50 over `opt/inkling-swiglu` 4682226f. Merged with no
code conflict. What they do and the data-side disclosures: the opt-mistral entry's SUBMISSION.md and `notes`.

| Row | Base | Head | Unit | Gain | Checks on every repeat |
|---|---|---|---|---|---|
| `inkling2-small-data-processing-cpu16` | 3,249.6 | 4,759.9 | rows/s | 1.4648 | inputs, batch_digests, cold_launches, whole_launch |
| `inkling2-small-tokenization-cpu16` | 3,662,371.8 | 5,496,941.9 | text-tokens/s | 1.5009 | inputs, batch_digests, cold_launches, whole_launch |

- Rows: rows.yaml times Inkling-2-Small's tokenizer and says Inkling-2-Mini ships the same one (same sha256 and
  digests), so the rows cover Mini.
- Judged by `compare.py run <row> --base 85b2d556 --repeats 3` at dc8ee49c, 3 interleaved repeats a side,
  one discarded warm-up launch a side; `modified` false, kit not modified. HF Jobs job `6b1d227683f78225c4a0e323`; the job applied
  dc8ee49c as a diff over the base and checked the tree (b7a5783a), so the result files name its local commit
  3873a6ea.
  Hardware: CPU only: 16 map workers pinned to 16 physical cores, one hardware thread each, of a 32-vCPU HF Jobs cpu-performance machine (AMD EPYC 7R13 Processor, 2 threads per core, 2 NUMA nodes, the 16 cores split across them); the row uses no GPU. The kit reports 16 map workers on CPUs 0-15.
  Result files: `competition/results/<row>/result.json`.
- The opt-mistral entry lists both rows from the Dean's run at work 391f2110 on the 16 CPUs of an RTX PRO 6000 node, a
  different host, so the absolute rates differ.
- No step-time path touched: the data files act while the dataset is prepared, before step 1. `halo/kernels/`,
  `halo/distributed/`, `halo/models/`, `halo/trainers/` and `tests/gpu/` are byte-identical to 4682226f, so the H200
  result above was not re-measured on dc8ee49c.
- Tests at dc8ee49c: ruff check and format clean (job `6b1d227683f78225c4a0e323`); CPU tests in job `6b1d2cdbcc12545d65653cd4` (`tests/cpu/conventions`, the three touched
  `tests/cpu/data` files, `tests/cpu/parallelism/test_fused_glu_activation_gates.py`): 855 passed, 24 skipped, 1 failed: test_routing_pinned_on_its_own_picks_changes_nothing[gpt_oss], a cosine-similarity tolerance on a gpt_oss bf16 gradient (0.9999 against > 0.9999), which fails the same way at base_commit on the same machine type (HF Jobs job 6b1d2f6783f78225c4a0ff22); neither side changes that test or the gpt_oss path. The GPU test
  `tests/gpu/kernels/test_fused_glu.py` is unchanged by the merge and did not run in these CPU-only jobs.
- The organizers weight each phase's gain by its share of baseline runtime (admin, Discord, Dec 11); we report both
  phases and do not combine them.
- `run.command` is `compare.py measure inkling2-small-data-processing-cpu16`, one launch of one tree. `run.minutes: 2`:
  the head's warm-up launch took 37.2 s from launch to exit in job `6b1d227683f78225c4a0e323` (in result.json), and
  `run.command` timed from a fresh clone of b3c075a3 on a 24-vCPU Daytona sandbox (Intel Xeon Platinum 8592+) took
  64.5 s with empty caches, the tokenizer and sample downloads included, and 38.7 s with warm caches (manifest `notes`).

Reproduce (CPU only, no GPU):

```bash
python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base 85b2d5569cf63d621ebe72243f0675e353854675 --repeats 3
python scripts/benchmarks/reference/compare.py report <root>/results/inkling2-small-data-processing-cpu16
```

## What is not claimed

- 32k: fits on neither side on one H200; no long-context points (64k, 128k).
- Only H200 and only Inkling-2-Mini. Other Inkling 2 models use the same two EP layers but were not measured, and
  nothing ran on Blackwell.
- Bit-identity of the attention-residual kernel: see its section above; the step-time losses are not byte-equal to the
  base's.
- Memory: the loop plan raises peak allocated memory at the batch-1 points (table above) and its estimate cannot
  reserve memory: another process on the card, or a later step above the estimate, ends the run out of memory.
  `gradient_checkpointing_plan: off` keeps full checkpointing.
- The full `tests/cpu/conventions` suite has no recorded run on this head; the 186-test CPU run in
  `1210T203221-bake-b46b28823e.log` does not record which files it covered.
- The step-time phase's `minutes: 1.36` (`extra.additional_phase_minutes`) is the wall time of `run.command` alone (81.2 s,
  rc 0) in a fresh clone of 64ee375d (this branch's code) on one H200, with the model already cached on the scratch
  volume, so it excludes the download; the launch read 3,483.9 tok/s/GPU at 114.3 GiB peak
  (`1213T040900-dean-64ee375d0c.log`, `74d2361d3a5657dc`). It was timed on the head only, not on the base, and not
  again on 9c530c45 or 4014148b.

## Other measurements, not the judged row

| Run | Log | Result |
|---|---|---|
| Kit diagnostic, in-job, code commit b46b2882 | `1210T204419-bake-b46b28823e.log` (`375ba794062f1284`) | 4k x1 2,674.7 → 2,960.4 (1.107), 8k x1 2,745.4 → 3,035.8 (1.106), 66.7/84.2 GiB both sides, 7/7 checks |
| Full-row chunk 1 | `1210T212759-bake-b51d4d543c.log` (`ed5a50ff06737ba3`) | 16k x1 1.101 (same launches as the judged 16k point); 32k on neither side |
| Full-row chunk 2 | `1210T232855-bake-b51d4d543c.log` (`5d0187f2fbb005b3`) | 1k x1 1.000 (in noise), 1k x16 1.107 (same launches as the judged 1k points) |

## Open items for the Dean

- `SUBMISSION.md` is drafted. `final_review` is false; `writeup`, `trajectories` and public URLs are unset: the
  participant fills them.
