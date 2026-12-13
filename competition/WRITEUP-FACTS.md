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
| Measured head | Step time: `b6597e4a32a6f2bbc1cd90089ce45bd2d6efdd54` (SwiGLU kernel, loop plan and message gate, with the data changes); this branch's tree equals it outside `competition/`. The superseded SwiGLU-only row: `b51d4d543c2ed89b00714f8a6cb4dc251b8b280e` |
| Branch | `opt/inkling-swiglu`: dc8ee49c (4682226f merged with work's data-preparation changes), then b6597e4a (loop plan and message gate) merged on 2026-12-13 with no conflict; the competition files sit on top and change no code |
| Diff vs base | Outside `competition/`: 27 files, +1,300/-128. Loop plan and message gate: 13 files, +765/-66 (`halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/gradient_checkpointing_plan.py`, `halo/configs/sft.py`, `halo/entrypoints/script.py`, `halo/kernels/message_gate.py` (new), `halo/models/families/inkling2.py`, three test files, four doc pages). Before that merge: Data preparation: 9 files, +318/-50, the opt-mistral entry's code byte for byte; the two sets share no file. Step time: 6 files, +217/-12: `halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `tests/cpu/parallelism/test_fused_glu_activation_gates.py`, `tests/gpu/kernels/test_fused_glu.py`, `agent-docs/models/inkling2.md`, `agent-docs/optimization/liger-kernels.md` |
| Hardware | 1x NVIDIA H200 on a Daytona sandbox, 24 CPUs; every run under the team's one-job GPU lock, 0 MiB GPU memory in use at the start of each run |
| Sensitive paths | `halo/kernels/fused_glu.py` and `halo/distributed/expert_parallel/families/**` are in `.github/sensitive-paths`. The participant approved this exact scope on 2026-12-10 at 20:40 UTC, after reading the mechanism and blast radius, before the code was written. No dependency, lock, image, config key or environment variable is added. The loop plan and message gate touch no listed path; they add the value `loop` to `gradient_checkpointing_plan` and make it SFT's default. The participant approved merging commit b6597e4a on 2026-12-13 at 04:00 UTC, on a written account of its mechanism, blast radius and measured row |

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

`compare.py run inkling2-mini-sft-lora-1gpu --base 85b2d556` then `compare.py report`, on the H200, head b6597e4a,
out dir `/scratch/reference/results/opt-inkling-row-b6597e4a-vs-85b2d556` on the sandbox, one launch under the team's
GPU lock, 2026-12-12 22:07 to 2026-12-13 01:14 UTC. `KIT_RC=0`, `REPORT_RC=0`. Log:
`competition/results/inkling2-mini-sft-lora-1gpu/compare.log` (sha256 `296abea1cecc2d85`). The Dean reran `report`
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
changes together; no row splits it.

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
- `run.command` is `compare.py measure inkling2-small-data-processing-cpu16`, one launch of one tree. `run.minutes: 1`:
  the head's warm-up launch took 37.2 s from launch to exit in job `6b1d227683f78225c4a0e323` (in result.json),
  plus the first download of the tokenizer and the sample; the command was not timed on its own.

Reproduce (CPU only, no GPU):

```bash
python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base 85b2d5569cf63d621ebe72243f0675e353854675 --repeats 3
python scripts/benchmarks/reference/compare.py report <root>/results/inkling2-small-data-processing-cpu16
```

## What is not claimed

- 32k: fits on neither side on one H200; no long-context points (64k, 128k).
- Only H200 and only Inkling-2-Mini. Other Inkling 2 models use the same two EP layers but were not measured, and
  nothing ran on Blackwell.
- Memory: the loop plan raises peak allocated memory at the batch-1 points (table above) and its estimate cannot
  reserve memory: another process on the card, or a later step above the estimate, ends the run out of memory.
  `gradient_checkpointing_plan: off` keeps full checkpointing.
- The full `tests/cpu/conventions` suite has no recorded run on this head; the 186-test CPU run in
  `1210T203221-bake-b46b28823e.log` does not record which files it covered.
- The step-time phase's `minutes: 1.36` (`extra.additional_phase_minutes`) is the wall time of `run.command` alone (81.2 s,
  rc 0) in a fresh clone of 64ee375d (this branch's code) on one H200, with the model already cached on the scratch
  volume, so it excludes the download; the launch read 3,483.9 tok/s/GPU at 114.3 GiB peak
  (`1213T040900-dean-64ee375d0c.log`, `74d2361d3a5657dc`). It was timed on the head only, not on the base.

## Other measurements, not the judged row

| Run | Log | Result |
|---|---|---|
| Kit diagnostic, in-job, code commit b46b2882 | `1210T204419-bake-b46b28823e.log` (`375ba794062f1284`) | 4k x1 2,674.7 → 2,960.4 (1.107), 8k x1 2,745.4 → 3,035.8 (1.106), 66.7/84.2 GiB both sides, 7/7 checks |
| Full-row chunk 1 | `1210T212759-bake-b51d4d543c.log` (`ed5a50ff06737ba3`) | 16k x1 1.101 (same launches as the judged 16k point); 32k on neither side |
| Full-row chunk 2 | `1210T232855-bake-b51d4d543c.log` (`5d0187f2fbb005b3`) | 1k x1 1.000 (in noise), 1k x16 1.107 (same launches as the judged 1k points) |

## Open items for the Dean

- `SUBMISSION.md` is not drafted (not asked); `final_review`, `writeup`, `builds_on`, `trajectories` and public URLs
  are unset.
