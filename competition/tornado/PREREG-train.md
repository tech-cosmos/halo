# Tornado entry, training side: pre-registration (DRAFT, needs the Dean's OK before any GPU)

Base model google/gemma-4-26B-A4B-it @ 4d7ae498, data jakeryderv/tornet @ a48b6534 (TorNet, CC BY 4.0). Code is Dan's
eval at fd8262c1, unchanged; this branch adds `train_draw.py`, its test and the recipe beside it.

## Data draw (`train_draw.py plan`, seed 0)

- Source: the catalog's `train` partition only. The test partition is read once, by the final read below.
- The 25 storm episodes that hold samples in both partitions are left out of training and validation.
- Validation: every train episode whose `sha256(str(episode_id))` is 0 modulo 20 holds validation samples only
  (pool TOR 453, WRN 2,887, NUL 4,937); the validation slice is 200 of them (67 TOR, 67 WRN, 66 NUL), 138 episodes.
- Train: 8,000 each of TOR, WRN and NUL (random storms), the first rows of a seeded shuffle of each category, from
  the other episodes (pool TOR 11,348, WRN 50,855, NUL 100,890): 24,000 rows over 7,209 episodes, none shared with
  validation or test.
- Measured on the pinned catalog: plan.json sha256 ac21121f316e1191... (re-made on the sandbox before training).
- Row: Dan's renderer picture plus his PROMPT as the user turn, `{"tornado": true|false}` (the label) as the
  assistant turn: the training form `eval.py --prompt-form training` reads. Loss on the answer tokens only.

## Recipe

- Recipe `sft-lora.yaml` (`train_draw.py rows` writes the run's `config.yaml` from it). LoRA rank 16, alpha 32,
  dropout 0.05, on the attention projections `q_proj, k_proj, v_proj, o_proj` only, per bake's STEP 0 read of Halo
  1.3.0: expert adapters are not a stock PEFT adapter `eval.py` could load, and the vision tower's clippable linears
  are left out by the PEFT builder (vision tower, projector, experts and router frozen). Loss on the answer only
  (`train_on_completions_only`, marker `<|turn>model\n`), sdpa, no packing, max length 1024. No Halo change.
- One epoch, 32 rows per optimizer step (750 steps), lr 1e-4, cosine, 20 warm-up steps, bf16, seed 0, one GPU.
- Time rule, fixed now: if the smoke run's rate projects the full epoch over 3.0 h, rows per category drop to the
  largest multiple of 32 that fits 3.0 h (same seed; the draw takes the first rows of each seeded order).
  Nothing else is tuned. The final checkpoint is the one read; no checkpoint is chosen on any score.

## Smoke (about 50 steps)

The run's config with `--max_steps=50`. Pass: mean loss of steps 41-50 below that of steps 1-10, and the adapter
loads in Dan's `Scorer` and scores the 200 validation rows (`val_score.py`, base and adapter; summaries written, no
threshold on them). Fail: stop and report. The smoke sets only the time rule above; nothing is tuned on it.

## The read (once)

`eval.py --prompt-form training --adapter <final> --out <fresh dir>` on the full test split (31,467), H200.
Compare with `metrics.compare(base, tuned, seed=0)`, base = the verified training-form rows at HF
tech-cosmos-halo/tornado-runs@6a7a7994 `base-training/predictions.jsonl` (all AUC .626 [.600,.651]).
Rule: paired `all` AUC difference with its episode-bootstrap 95% interval lower bound > 0 => "fine-tuning improves
tornado detection over the base"; else "no gain shown". vs_warned, vs_random, PR AUCs and mean answer mass are
reported beside it, never as the rule.

Amendment, 2026-12-10 10:50Z, before any tuned test row is scored (Pope 10:25Z): the sandbox came up as an H100 80GB, not
an H200. The read runs on that H100, and the base side is a fresh full `eval.py --prompt-form training` run on the same
H100, image and batch size (16). The rule above is applied to H100 base vs H100 tuned. The H200 base rows (.626) are
reported beside it, and a base `--limit 2000 --seed 0` run on the H100, paired with the H200 rows, records the drift
between the two GPUs. Nothing else changes.

## Regression guard (as in ASM)

The ASM guard's item lists (guard code 3603ca15: GSM8K 300, MMLU 400 + 1,500 pooled, IFEval 446, BFCL 260), base
and adapter in one process on the same GPU, ported to Gemma 4 (model and its chat template only; a $0 change
reviewed before the run). Rule: FAIL if any area's paired 95% interval, or the pooled knowledge one, lies wholly
below 0. A FAIL is reported with the read; it does not change the read's verdict.

Amendment, 2026-12-10 11:25Z, before any guard row is scored (Dean s492): the port (`guard.sh`, `guard_gemma.py`)
changes more than the model and its template. It also loads the model as eval.py does (image-text class,
`finalize_loaded_model`, adapter checked tensor for tensor against its file), and it adds a reader for Gemma 4's
`<|tool_call>call:name{...}<tool_call|>` calls, which the pinned scorer cannot parse, rewriting them into the
`<tool_call>{json}</tool_call>` form it reads. Both sides get the same reader. The tools area stays BFCL 260 (120 simple, 80
multiple, 60 irrelevance: the pinned draw skips the items earlier guards read). The rule is unchanged. The guard
runs base math first and goes on only if the full guard, projected from those seconds, keeps the entry under 7.5 GPU-h.

## Budget

<= 8 GPU-hours. Expected: download + render 0.4 h, smoke 0.3 h, train ~1.7 h (eval scored 15 samples/s forward
only; training at ~4 rows/s), read 0.6 h, guard ~1.5 h. Every job detached, outputs to HF tornado-runs (private).

## v2, more training rows (DRAFT, Pope 03:30Z Dec 11; needs the Pope's choice below and the Dean's OK before any GPU)

v1 = the adapter read above (HF tornado-runs train/checkpoint-750 @cbd3bcdf, sha256 60da85e6), frozen. It stays the
entry unless v2 beats it by the rule below. Dan's option 1 only: more rows, eval untouched.

- Same rules as v1: train partition only, the 25 test-shared episodes and every validation episode left out, the same
  200 validation rows, seed 0, the same seeded order per category (a larger draw is a superset of v1's rows).
  Same recipe: one epoch, 32 rows a step, lr 1e-4 cosine, 20 warm-up steps, LoRA r 16 on q/k/v/o, seed 0.
- **The tornado pool holds 11,348 samples** (plan.json `train_pool`: TOR 11,348, WRN 50,855, NUL 100,890), so a
  balanced draw cannot reach 3-5x v1's 24,000 rows. The choice, for the Pope:
  - A, balanced at the pool's limit: 11,328 of each category (multiple of 32), 33,984 rows (1.42x), 1,062 steps,
    ~36 min on the H100 at v1's 15.8 rows/s. Needs no code change (`--per-category 11328`).
  - B, ~4x rows, every usable tornado: TOR 11,328, WRN 42,336, NUL 42,336 = 96,000 rows (TOR 11.8% of rows; v1 33.3%,
    test 6.3%), 3,000 steps, ~1.7 h. `--per-category TOR=11328,WRN=42336,NUL=42336` (a size per category).
  - Repeating tornado rows to keep 96k balanced is not offered: it is more epochs on the same tornadoes, not more data.
  Recommendation: B. It is the option that adds data on the scale asked for, and AUC, the rule's measure, does not
  depend on the class prior the model learns.
- Read (once, after training): `eval.py --prompt-form training --batch-size 16 --adapter <v2 final>` on the full test
  split, on an H100 80GB like v1's read. If the GPU is another type, v1 is read again on that same GPU in the same job.
- Rule: paired all-AUC difference tuned-v2 minus tuned-v1 (`metrics.compare(v1_rows, v2_rows, seed=0)`) with its
  episode-bootstrap 95% interval lower bound > 0 => v2 replaces v1; else v1 stays. v2 vs base, the subsets, PR AUCs and
  the CSI of `csi.py` are reported beside it, never as the rule. The final checkpoint is read; nothing is chosen on a score.
- Guard (as above, same code and rule) on v2 only if v2 wins.
- Smoke: none new (recipe unchanged); the run stops if the loss of steps 41-50 is not below that of steps 1-10.
