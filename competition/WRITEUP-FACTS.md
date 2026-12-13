# Facts for the step-time entry writeup (opt-gemma)

Facts and plain descriptions, with sources, for the people who write SUBMISSION.md. Nothing here is prose for the
submission. "In-job" means base and head ran interleaved in one job with the kit's `compare.py run`, 3 launches a
side, every check the kit runs; a ratio "outside noise" is the kit's own judgment.

## Identity

| | |
|---|---|
| Track | opt-gemma, category step-time (`optimization.category: sft-step-time`) |
| Row | `gemma4-26b-a4b-sft-ep2` (rows.yaml: `scripts/training/sft.py`, torchrun, nproc 2, dp 2, EP2, unit tokens) |
| Model | `google/gemma-4-26B-A4B-it` @ `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Data | the kit's UltraChat rows (`HuggingFaceH4/ultrachat_200k`, `train_sft`) |
| Base | `85b2d5569cf63d621ebe72243f0675e353854675` (whitecircle/halo competition) |
| Measured head | `51d94d6bb33107c90492ec447d29b05b81c188e4`, tree `ec70b7f564e5f54a3bd9453c722630134ad43e38` |
| Branch | `alt/opt-gemma-steptime`. Its code is f27f36d4 = the step-time branch (base + 13 step-time commits) merged with work's data-preparation changes; the commits after it (419b2892 and later) change only `competition/` |
| Diff vs base | Outside `competition/`: 35 files, +1270/-124. Step time: 26 files, +952/-74. Data preparation: 9 files, +318/-50, the opt-mistral entry's code byte for byte; the two sets share no file |
| Hardware | Filed result: Modal 2x NVIDIA B200 (183 GB), image `halo:blackwell-1.3.0` (user decision, Pope 17:50Z Dec 9). Second-hardware result, not filed: 2x NVIDIA H200 NVL (139.8 GiB each), JARVIS Slurm job 1321848, image `halo:hopper-1.3.0` under Apptainer. Other Hopper numbers: HF Jobs 2x H200 |

## What changed and why it is faster

Six changes. Five keep every bit of the run; the sixth keeps the forward bits and changes gradient rounding.

| # | Commits | Files | What it does | Where it acts | Bits |
|---|---|---|---|---|---|
| 1 | d9b3b5a5 | `halo/trainers/distributed_trainer.py`, `halo/trainers/parallelism/grad_sync.py` | The EP grad clip ran accelerate's recursive unwrap twice per step (a full module walk) and read `param.data` on every FSDP2 parameter (a DTensor dispatch). The top-level model is now memoized per model object, and DTensor-ness is read with `isinstance(param, DTensor)`. Host work after backward, while the GPU idles. | Any GPU, EP/TP clip | identical (same buckets, same grads) |
| 2 | 085fbc74 | `halo/optimizers/adamw_bf16.py` | AdamWBF16 launched its Triton kernel once per bf16 tensor on sm_90 (627 launches a step on this row). It now uses the multi-tensor launch already used on sm_100/sm_103. | Hopper only. No change on B200/B300 (base already does it) | identical |
| 3 | 00f65add, 6b83b848 | `halo/trainers/parallelism/grad_sync.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py` | With one EP group the sweep divided every expert gradient in place (60 `div_` launches, about 10.7 ms/step on GPU). A power-of-two divisor is now folded into AdamWBF16's per-parameter grad scale, and the clip divides the expert norm² by divisor². Halving commutes with rounding. Any other divisor or optimizer keeps `div_`. | Any GPU, single EP group, power-of-two divisor | identical (subnormal grads aside) |
| 4 | f6aac4d6, 1465eb06, 56d102c9, de85e6ac | `halo/kernels/rotary.py` (new), `halo/model_loading/liger/*` | Upstream Liger's Gemma 4 `rope` flag patches nothing (transformers rotates one tensor at a time; Liger's kernel takes the q/k pair), so the row ran eager RoPE: about 5 launches forward and 9 backward per call, about 840 a step. One Triton launch each way now, rounding each product and sum where eager does, fp contraction off, -0/+0 as eager. CPU tensors keep the eager function. | Any GPU, Gemma 4 | identical |
| 5 | 59148a29, c5fa6ac7, 9fd77ec4 | `halo/models/attention/sdpa_flex_sliding.py` | Gemma 4's head_dim-512 global layers (5 of 30) run matmul attention while 16 heads × S² × 6 B ≤ 2 GiB (`MATMUL_GLOBAL_BUDGET_BYTES`). Past it they ran mem-efficient SDPA, the only SDPA kernel above head_dim 256, whose backward at head_dim 512 is slow (about 71 of 82.5 ms fwd+bwd per layer at 8k, RTX PRO 6000). An unmasked causal call past the budget now keeps that forward kernel and its logsumexp, and recomputes the backward over query chunks with fp32 scores. | Any GPU, any model routed to `sdpa_flex_sliding` (Gemma 4 on this row): unmasked causal calls SDPA would run on its mem-efficient kernel alone (a head wider than flash, or any head with flash SDPA off), past the budget | forward identical; gradients differ (closer to fp64 than SDPA's) |
| 6 | 9857264b, 51d94d6b | `halo/models/attention/sdpa_flex_sliding.py` | FlexAttention backward of the head_dim-256 sliding layers on sm_90 with `bwd_num_warps=8` over the default tiles: same summation order. | Hopper only, any model routed to `sdpa_flex_sliding`, bf16/fp16 head_dim-256 flex calls. No change on B200/B300 (base already tunes sm_100) | identical |

Which row points change 5 (kit rows are exactly `seq` tokens with no padding, so global layers get no mask): score
bytes per row 1k 100.7 MB, 2k 402.7 MB, 4k 1,610.6 MB, 8k 6,442 MB against 2 GiB. It fires at 4k from batch 2, at 2k
from batch 6, at 1k from batch 22, and at 8k, 16k and 32k always. On 2x B200 (base max batch 1k 8, 2k 4, 4k 2, 8k 1)
it fires at 4k x2 and 8k x1 only.

Item 5 probe (RTX PRO 6000 sm_120, one Gemma 4 global layer, fwd+bwd, B=1): 8k 82.5 → 43.7 ms, 16k 286.8 → 163.4 ms.
Error vs fp64: mem-eff SDPA o 2.09e-3, dq 2.94e-3, dk 3.35e-3, dv 2.83e-3; new path o 2.09e-3 (same forward), dq
2.41e-3, dk 2.39e-3, dv 2.29e-3. Peak +1.63 vs +1.17 GiB at the layer. On B200 it saves about 255 ms of an about
795 ms step at 8192x1 (about 51 ms per global layer).

Item 6 probe (H200 job 6b175272, Gemma 4 sliding shape, 20 iterations): backward 1.682 → 1.201 ms at 4k, 0.872 →
0.610 ms at 2k, out/dq/dk/dv bitwise.

## Measurements

None of these ran on 51d94d6b itself. On B200, 51d94d6b runs the code of 9fd77ec4/f809d104 (item 6 is Hopper only).

| Head (stack) | vs | GPU | Point | tok/s/GPU base → head | Ratio | Checks | Source |
|---|---|---|---|---|---|---|---|
| d820fc2b (1+2+3) | 85b2d556 | 2x B200 | 1k x1 | 4,418.9 → 4,759.1 | 1.077 outside noise | 7/7 | Modal ap-y5SoGUUIIIzGFIxhtptGoG (Dean s312) |
| d820fc2b | 85b2d556 | 2x B200 | 2k x1 | 8,310.1 → 8,815.3 | 1.061 outside noise | 7/7 | same |
| d820fc2b | 85b2d556 | 2x B200 | 4k x1 | 10,815.6 → 11,707.7 | raw 1.082, within noise (1.000) | 7/7 | Modal ap-HVpfTry3JFw4ib0v8x56pY (Dean s315) |
| d820fc2b | 85b2d556 | 2x B200 | 8k x1 | 9,727.6 → 9,860.8 | 1.014 outside noise | 7/7 | same |
| d820fc2b | 85b2d556 | 2x B200 | 1k x5 | 10,404.3 → 10,700.5 | raw 1.028, within noise (1.000) | 7/7 | same |
| 814f9444 (3 alone) | 85b2d556 | 2x B200 | 2k x1 | 7,479.3 → 7,573.8 | raw 1.013, within noise (1.000) | 7/7 | same |
| 71b569ee (1-4) | 85b2d556 | 2x B200 | 8k x1 | 9,858.6 → 10,398.0 | 1.055 outside noise | 7/7 | Modal ap-6rfm8t6ymMtxYLUYcx7Dd8 (Dean s322) |
| 71b569ee | 85b2d556 | 2x B200 | 1k x8 (kit max) | 13,789.6 → 14,918.5 | 1.082 outside noise | 7/7 | same |
| 24e42f93 (1-5) | 71b569ee | 2x B200 | 8k x1 | 10,308.3 → 15,169.9 | 1.472 outside noise, margin 1.11% | 7/7 | Modal ap-xFxlrD3A4Ru2Oe9BvIg4zQ (bake s141) |
| f809d104 (1-5, docs) | 71b569ee | 2x B200 | 8k x1 | 10,278.4 → 15,029.4 | 1.462 outside noise | 7/7 | Modal ap-g877NKuHUd2wt7RNJ36uJw (Dean s323) |
| f809d104 | 85b2d556 | 2x B200 | 4k x2 (kit max) | 11,857.5 → 15,508.6 | 1.308, diagnostic only | 7/7 | Modal ap-QyO8EXuKjRrmkgPOovRgPb (Dean s324) |
| d820fc2b | 85b2d556 | 2x H200 | 1k x1 / 2k x1 | 3,129.4 → 3,449.8 / 5,629.3 → 6,168.5 | 1.102 / 1.096 | 7/7 | HF job 6b174f24 (Dean s306) |
| d820fc2b | 85b2d556 | 2x H200 | 1k x1, 1k x5, 2k x1, 2k x2, 4k x1 | see source | 1.090, 1.044, 1.095, 1.052, 1.065 (geomean 1.069) | 7/7 each | HF jobs 6b175301 + 6b1759d9 (Dean s307) |

Notes on the table:
- 4k x2 (s324): the job hit its 28 min limit during the max-batch search, so each side has 2 interleaved launches plus
  a warm-up or probe as the third. Not a kit judgment. step1_loss 6.818919 on all; loss_mean 1.1168 vs 1.1150
  (allowed 0.0335).
- 8k x1 (s141): step1_loss 6.695676 on all 6 launches; loss_mean 1.1040 vs 1.1152 (allowed 0.0398); update 627/627;
  batch_digests ok. Peak allocated 151.62 → 150.54 GiB. Step-1 grad norm head 337.245 on all 3 (deterministic), base
  337.02-337.57 (mem-eff SDPA's atomics).
- Cross-job product, not a measurement: 1-5 vs base at 8k x1 ≈ 1.055 × 1.462 ≈ 1.54.
- Items 1-3 save a fixed amount per step: about 14-17 ms on B200, 25-34 ms on H200 (Dean s314). Their ratio falls as
  steps get longer.
- Result files: HF dataset `tech-cosmos-halo/halo-steptime-runs`, under `day2/` (B200) and `runs/` (H200).

Other rows, items 1-3 (d820fc2b) vs 85b2d556, 2x H200 or 1x H200, in-job x3, all checks ok (bake s127):

| Row | GPU | 1k ratio | 2k ratio | Job | Note |
|---|---|---|---|---|---|
| gpt-oss-20b-sft-ep2 | 2x H200 | 1.071 | 1.045 | 6b1761c0 | items 1 + 3 carry to Blackwell; 2 does not |
| qwen3-4b-sft-1gpu | 1x H200 | 1.156 | 1.114 | 6b1764db | item 2 only: 1.000 expected on Blackwell |
| qwen3-4b-offline-grpo-1gpu | 1x H200 | 6144x1 1.000 | 6144x8 1.000 | 6b17683a | within noise |

## Tests on 51d94d6b

- Ruff 0.9.10 check and format: clean.
- HF h200 job 6b18150f: GPU `tests/gpu/optimizers/test_adamw_bf16.py` 14/14 checks, `tests/gpu/kernels/test_rotate_half_rotary.py`
  16/16, `tests/gpu/kernels/test_sdpa_flex_sliding.py` 25/25; 20 files of `tests/cpu/conventions` pass.
- HF h200 job 6b1816c9: 209 focused CPU tests pass (EP grad sync, param id cache, `tests/cpu/optimizers`, Liger
  delegation, flex sliding autocast).
- Not run: the full `tests/cpu/conventions` suite (78 files).
- New tests: `tests/cpu/optimizers/test_deferred_expert_divide.py`, `tests/gpu/kernels/test_rotate_half_rotary.py`,
  new checks in `tests/gpu/kernels/test_sdpa_flex_sliding.py` (forward bits pinned, gradient error vs fp64 ≤ 1.5x
  SDPA's) and `tests/gpu/optimizers/test_adamw_bf16.py`.

## Tried and dropped

| Idea | Result | Why dropped |
|---|---|---|
| Sliding-window attention fix for calls at or under the window (7107f2cb) | H200 1k +3.0% raw, loss_band and loss_mean FAIL at 1k | The 1k step-1 gradient is chaotic: base's own dq noise moves the grad norm 850-867, so any rounding change at 1k leaves the loss band. At 1k only bit-identical changes pass |
| Mem-eff `is_causal` for a pure causal mask | about 10 ms/step | Bitwise at head_dim 128, not at 256 |
| FSDP units of 4 layers (scratch 4e4982c4) | 1k -1.4%, 2k -1.0% | Slower |
| Triton `_foreach_norm` for the clip (74b1ecc7) | 1.036 over a different stack; on d820fc2b 1k +1.2%, 2k +0.6% within noise (job 6b178e36) | Not outside noise on the stack |
| Chunked recompute for forward and backward of the global layers | 0.73x of mem-eff at 8k | Missed its 0.5x mark; the kept version (item 5) keeps SDPA's forward |
| FlexAttention at head_dim 512 | does not compile | Triton needs 200,704 B shared memory |
| Plain matmul global attention without the budget | no gain, +16 GiB | |
| FSDP tiny parameters out of `fully_shard` (tok) | about 2% projected | Sensitive, whole-matrix change for a small gain |
| Fused rms_norm; q_norm+RoPE fusion (tok s190) | a standalone rms_norm is no faster than aten | No gain |

## Filed result

`compare.py run gemma4-26b-a4b-sft-ep2 --base 85b2d556` on Modal 2x NVIDIA B200 (branch
`steptime/fullrow-result` 41cfed2d, `fullrow-51d94d6bb331-1208T2337Z.tar.gz` and 3 run logs). The measured head is
5d48fb3a, the Modal runner's local commit of tree ec70b7f5 (= 51d94d6b's tree) on 85b2d556; `modified` false, kit
not modified. 3 interleaved repeats a side, seed 42, 25 steps; 76 launches took 4,432 s (about 58 s each, so
`run.minutes` 1), wall 4,930 s. Dean s418 rebuilt 5d48fb3a from the tree with `git commit-tree` and reran
`compare.py report` with the kit of 85b2d556 on the files: output byte-identical to the run's report, 7/7 checks on
every repeat.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup |
|---|---|---|---|
| 1k x1 | 4,441.1 | 4,743.4 | 1.068 |
| 1k x8 (max) | 13,789.4 | 14,922.9 | 1.082 |
| 2k x1 | 8,195.8 | 8,852.4 | 1.080 |
| 2k x4 (max) | 15,340.1 | 16,659.9 | 1.086 |
| 4k x1 | 11,613.0 | 12,588.4 | 1.084 |
| 4k x2 (max) | 12,253.8 | 16,388.9 | 1.337 |
| 8k x1 (= max) | 9,869.0 | 15,254.1 | 1.546 |
| 16k, 32k | does not fit on base and head | | |

Gain 1.172 (+17.2%), geometric mean over the 7 points both sides fit, all 7 outside noise. Result block: baseline
10,112.3, value 11,852.1 tok/s/GPU. Peak memory equal at 1k and 2k; 1.1 GiB lower on the head at 4k x2 and 8k x1.

## Second-hardware result: 2x H200 NVL (not filed)

`compare.py run gemma4-26b-a4b-sft-ep2 --base 85b2d556` on head 51d94d6b (not modified, kit not modified), 2x NVIDIA
H200 NVL, JARVIS job 1321848 (`steptime/fullrow-hf` df0edc68 `jarvis_fullrow.sh`), 3 interleaved repeats a side,
wall 4,166 s. Block printed, 7/7 checks on every repeat. Dean s387 reran `compare.py report` with the kit of
85b2d556 on the uploaded results and got the same block. Results: HF dataset `tech-cosmos-halo/halo-steptime-runs`,
`fullrow/fullrow-jarvis-h200-51d94d6bb331-1209T0421Z/` (private).

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup |
|---|---|---|---|
| 1k x1 | 2,883.3 | 3,108.9 | 1.078 |
| 1k x5 (max) | 6,743.9 | 7,188.3 | 1.066 |
| 2k x1 | 5,130.5 | 5,681.9 | 1.107 |
| 2k x2 (max) | 7,056.8 | 7,822.7 | 1.109 |
| 4k x1 (= max) | 6,819.4 | 7,488.2 | 1.098 |
| 8k, 16k, 32k | does not fit on base and head | | |

Gain 1.0915 (+9.15%), geometric mean over the 5 points both sides fit, all 5 outside noise. Peak memory equal within
0.1 GiB. Step-1 gradient norm equal to the base's at 2k and 4k; at 1k inside the base's own range.

## Second phase: data preparation

The three text-bake changes of the opt-mistral entry (branch `work`), the same code byte for byte: 9 files under
`halo/data/`, `tests/cpu/data/` and `agent-docs/data/`, +318/-50 over the step-time branch. Merged with no code
conflict. What they do and the data-side disclosures: the opt-mistral entry's SUBMISSION.md and `notes`.

| Row | Base | Head | Unit | Gain | Checks on every repeat |
|---|---|---|---|---|---|
| `gemma4-26b-a4b-data-processing-cpu16` | 2,797.0 | 5,177.1 | rows/s | 1.8509 | inputs, batch_digests, cold_launches, whole_launch |
| `gemma4-26b-a4b-tokenization-cpu16` | 3,028,452.8 | 5,733,356.0 | text-tokens/s | 1.8932 | inputs, batch_digests, cold_launches, whole_launch |

- Judged by `compare.py run <row> --base 85b2d556 --repeats 3` at f27f36d4, 3 interleaved repeats a side,
  one discarded warm-up launch a side; `modified` false, kit not modified.
  Hardware: CPU only: 16 map workers pinned to CPUs 0-15 of a 24-CPU H200 sandbox; the row uses no GPU.
  Result files: `competition/results/<row>/result.json`, the files Dean s648 checked and printed the report blocks from.
- The opt-mistral entry's `notes` list both rows from its own runs on the 16 CPUs of an RTX PRO 6000 node, a
  different host, so the absolute rates differ.
- No step-time path touched (Dean s646, s648): the data files act while the dataset is prepared, before step 1; the
  sft-ep2 row times optimizer steps after it and its `batch_digests` check confirms the batches. The B200 result above
  was not re-measured on f27f36d4.
- Tests at f27f36d4: ruff clean; CPU tests 946 passed, 24 skipped; GPU `test_rotate_half_rotary` 16/16,
  `test_sdpa_flex_sliding` 25/25, `test_adamw_bf16` 14/14 (Dean s648 rerun with the checkout on PYTHONPATH, and HF
  Jobs h200 6b1d176d).
- The organizers weight each phase's gain by its share of baseline runtime (admin, Discord, Dec 11); we report both
  phases and do not combine them.

Reproduce (CPU only, no GPU):

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base 85b2d5569cf63d621ebe72243f0675e353854675 --repeats 3
python scripts/benchmarks/reference/compare.py report <root>/results/gemma4-26b-a4b-data-processing-cpu16
```

## Disclosures

- Item 5 is not bit-identical in the backward. Its forward is SDPA's own kernel; gradients are closer to fp64 than
  SDPA's. Every judged point that takes it passed all 7 checks; 16k and 32k have never run.
- Items 5 and 6 key on the `sdpa_flex_sliding` routing, not on Gemma 4: any model it serves (sliding-window layers or a
  head wider than flash) takes them where their gates hold. Item 5's gate also holds at any head dim when flash SDPA is
  off.
- Also in the diff, not named in the table above (Pope 06:14Z Dec 12; source `git diff 85b2d556 5cd02e82`):
  - `find_grad_deferring_optimizer` (`grad_clipping.py`, 00f65add): the existing `defer_grad_scale` lookup moved into a
    helper that `grad_sync.py` imports too. Behavior-preserving refactor.
  - New refusals in `halo/kernels/rotary.py` (`_expanded_trig`): on CUDA the fused rotary raises `ValueError` when
    cos/sin broadcast beyond x, their dtype differs from x's, x has more than 4 dims or an odd head dim, or cos/sin
    require grad. Eager would have run those calls; with Liger rope on they now fail loud.
  - `LigerFamilySpec` raises `ValueError` if both `rope` and `single_tensor_rope` are set, and `single_tensor_rope`
    counts as a role for `delegates_to_upstream`.
  - The Gemma 4 Liger `rope` default flips to on (`applier.py` toolkit default for a `single_tensor_rope` spec) and
    upstream Liger's `rope` is withheld (`upstream_off`). Every Gemma 4 run with Liger on takes item 4 unless it sets
    `rope: false`.
  - `causal` is computed above the `mem_efficient_only` branch in `flex_sliding_attention` (`sdpa_flex_sliding.py`),
    a reorder with no effect.
- Items 2 and 6 act on Hopper only. On B200/B300 the base already does both, so they change nothing there.
- 16k and 32k do not fit 2x B200 on either side (the row's own note: 225 GiB at 16k on B300). On 2x B200 they come
  out as "does not fit on the base and head" under "Not measured".
- The filed block is from 2x B200, where items 2 and 6 change nothing, so the filed gain comes from items 1, 3, 4
  and 5. Item 5 fires at 4k x2 and 8k x1 only, the two points at 1.337 and 1.546.
- On the 2x H200 NVL result the base fits no batch at 8k, 16k or 32k, so item 5 never runs there; that gain
  comes from items 1-4 and 6.
- Max batch resolved by the kit on the base: H200 NVL 1k 5, 2k 2, 4k 1; B200 1k 8, 2k 4, 4k 2, 8k 1.
- Sensitive paths (`.github/sensitive-paths`): `halo/trainers/distributed_trainer.py`,
  `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/parallelism/grad_sync.py`. The user approved them for
  this branch (Pope 18:15Z Dec 8). Also under `halo/models/**`, not listed there: `sdpa_flex_sliding.py`.
- H200 numbers are labelled H200. B200 numbers come from Modal. The 2x H200 A/Bs come from HF Jobs; the second-hardware
  full row (2x H200 NVL) comes from JARVIS Slurm job 1321848.

## Reproduce

On a 2-GPU Blackwell box with the image, from a checkout of the head:

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 \
  --base 85b2d5569cf63d621ebe72243f0675e353854675
python scripts/benchmarks/reference/compare.py report <root>/results/gemma4-26b-a4b-sft-ep2
```

On Modal 2x B200: `competition/steptime-fullrow/modal_fullrow.py` and its RUNBOOK.md on branch
`steptime/fullrow-runner` (aab91a2f). One point: `compare.py measure gemma4-26b-a4b-sft-ep2 --point <seq>x<batch>`.

## Outline for SUBMISSION.md

1. What it is: six changes to Halo's SFT step on Gemma 4 26B-A4B with EP2
2. Result: the kit's result block from the 2x B200 full-row run (section "Filed result"); the 2x H200 NVL run as a second-hardware result
   and the data-preparation row as the second phase (section "Second phase")
3. The changes, one paragraph each (the table above)
4. Bit-identity: five identical, item 5's gradients
5. Where it applies: GPU generation, model family, parallelism mode (items 1 and 3 for other EP rows)
6. What did not work
7. Reproduce
8. Disclosures
