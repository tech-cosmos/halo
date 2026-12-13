# Pre-registration of the filed ft-mistral recipe retrained on a Hopper card

Written before any read named here. Branch `ft/svg-ministral-h200`, from `ft/svg-ministral-4800` at 7a6b7721. The
entry (recipe v2, .7822 on sets 34-36, RTX 6000 PRO) is not touched by anything on this branch. Ordered by the Pope on
Dec 12 at 17:05Z, after the 4,800-step continuation ended on a failed guard (`PREREG-4800.md`, log). Amended at 17:17Z after the outside pre-read
review, before any guard result or read. The gates and the time estimate (1.85 s per step) are copied from the 4,800-step
work; nothing else from it is used: no score, guard result or seed order.

## Question

The filed v2 seeds trained on the RTX 6000 PRO. At the base weights and on the same rows they log gradient norms 4-12x
higher than Hopper cards do (seed 1, steps 1-2: 18.1 / 26.4 on the RTX against 4.06 / 2.23 on the H200), and with
clipping at 1.0, 54-66% of their steps were clipped. A judge who reruns `run.command` on a Hopper card trains where
clipping rarely fires, and so gets a different adapter from ours. How does recipe v2, as filed, score when trained on
the H200, against the filed adapters, on sets nobody has read?

This is not the Dec 8 stage-B run (GRPO from v2 seed 0, stopped at round 0) and not the 4,800-step continuation. It is
the filed SFT recipe, unchanged, on another card.

## Arms

- `v2-H200` seeds 0, 1, 2: recipe v2 trained on halo-gpu (one NVIDIA H200). Each seed uses the `config.yaml` that
  `rounds.py` draws for it with `mixed4800.sh`'s text mode at 0f12584f (`DRAW_ONLY=1`), the same draw as the filed
  seed: sha256 4d8c3c0c / 677fb687 / 8f400048, and anchors f19cc44d (the stored file, sha256 checked, never
  regenerated). The queue checks 2,400 steps, batch 8 x accumulation 2, seed and data seed N, LR 5e-5, cosine,
  `warmup_steps` 5, max length 2,048, LoRA r 32 / alpha 64. Only `output_dir` changes. `scripts/training/sft.py` runs
  from the 0f12584f worktree, whose `halo/` and `scripts/training/` equal the filed seeds' 12c2b7e4. Each run goes in one
  piece and saves once, at step 2,400; the filed seeds were trained in chunks resumed from checkpoints.
- Filed v2 seeds 0, 1, 2 (the headline seeds), `tech-cosmos-halo/halo-svg-ministral-3-8b-lora` @e1b82e65, sha256
  52c55d26 / df6ef04e / d450c315. Trained on the RTX 6000 PRO.
- Base: `mistralai/Ministral-3-8B-Instruct-2512-BF16` @fb3313d2 with the fixed-date template, as in the entry.
- A sha that differs from these stops the queue before any read.

## Order and caps (one card, halo-gpu, H200)

1. Train seed 1, then guard it; train seed 2, then guard it; train seed 0, then guard it. Seed 0's draw runs on the CPU
   while seed 1 trains. A seed that fails its guard stops the queue: no further seed trains and the final read does not
   run. A seed whose training stops part way (a crash, a lost box) stops the queue; on the Dean's word it is relaunched
   and the seed restarts from step 0, the stopped run's time counting against the training cap.
2. Then, in a separate queue, the filed seeds 0-2 are guarded on the H200 with the same script, so both sets are
   guarded on one card. It runs whether the training queue ends with all seeds or on a failed guard. This is reported,
   not a gate: a filed seed with an area wholly below 0 there goes to the Dean at once and changes nothing
   here.
3. Dev set 3 is read at checkpoint 2,400 of each seed (filed seeds: .880 / .904 / .888 seen). Reported, no rule.
4. Then one queue with every read of sets 90-92. It starts only after the outside review of this text and the Dean's
   OK. No output of sets 90-92 is looked at before the rule's one look.

Caps: training (draws, training runs and dev-3 reads) 4.5 H200-hours, the six guards 2.4 H200-hours, the final read
3 H200-hours. Before a seed starts, its projection (the measured rate of the seeds before it, else 1.85 s per step) must
fit what is left of the cap, or the queue stops. The final read must end before the Dec 13 17:00Z freeze, and no read
starts after 16:30Z.

## Guard

The entry's `general_check.py run --adapter <checkpoint-2400>`, with `general_check.py`, `general_tasks.py`,
`textgen.py`, `sample.py`, `generator.py` and `verifier.py` byte-equal to 7db2a12b. Each run scores the base and the
adapter in one process on the H200. Rule unchanged: a seed fails if any area's 95% interval lies wholly below 0. The
base side of each run is compared item by item with the base side of the 4,800-s0 guard (same card, same files), and
the count of differing items is reported. Three seeds and four areas make 12 intervals: if they were independent, the
chance that at least one lies wholly below 0 with no real drop is about 26%. The gate stays as written. Reported beside
it, never as a gate: per area, the mean over the three `v2-H200` seeds minus the base, with the guard's own interval.

## Final read

Sets 90-92: `eval.py --seed 90 ... 92`, 25 specs per family, 600 specs, never scored by any model in this project.
Seven models in one queue on the H200: base, filed v2 seeds 0-2, `v2-H200` seeds 0-2. `eval.py` as the entry's
run.command calls it (greedy, its defaults), each read once. Before any read, the queue stops unless `eval.py`,
`verifier.py`, `svg_subset.py`, `generator.py`, `sample.py`, `textgen.py` and `overlap.py` are byte-identical to
5be87879. Rules read the clean specs of `overlap-80-92.jsonl` (sha256 1cb98d0d, committed before any read): 598 of
600, unchanged, since the `v2-H200` seeds train on the filed seeds' draws. Statistics as the entry: paired bootstrap
over specs, `random.Random(0)`, 2,000 draws, 95%, the mean of the seeds per spec. Outputs go to the private
`tech-cosmos-halo/halo-svg-ministral-3-8b-runs` under `prereg-h200/` as they land.

## Rule

Gates copied from `PREREG-4800.md` as amended at 922b0240, with `v2-H200` in place of the 4,800 seeds. F1-fresh is
dropped: no `v2-H200` seed has been read before, so it would repeat F1.

- F1: mean of `v2-H200` seeds 0-2 minus mean of filed seeds 0-2, all 8 families: point at least +.020, lower end above 0.
  The thresholds are the ones written here and are not tuned.
- F1-pair: `v2-H200` seed N minus filed seed N, for N = 0, 1, 2: each point at least +.010.
- F2: held families (symmetry + grid pooled), mean minus mean: point at least -.010, interval not wholly below 0.
  Symmetry and grid are each reported on their own with their interval.
- F2-canvas: held canvas 250x400 on the trained families, mean minus mean: point at least -.010, interval not wholly
  below 0.
- F3: every `v2-H200` seed passes the guard.

Outcomes, fixed now:

- PASS, all of F1-F3 hold: the `v2-H200` seeds are a candidate to replace the filed adapters. The user decides.
- WORSE: any seed fails the guard, or the F1, F2 or F2-canvas interval lies wholly below 0. The filed adapters stay,
  and the entry text says that the recipe retrained on a Hopper card trains differently, and that it scored lower or
  failed the guard, with the numbers.
- NOT-WORSE, anything else: the filed adapters stay, and the entry text says that a Hopper retrain was checked, with
  how it scored.
- A training, guard or read that does not finish by the freeze: the filed adapters stay, and the text says how far
  the check got.

Reported in every outcome: all cells (all 8, trained families on seen canvases, held canvas, held families, per
family) per model, the per-seed pair differences, `v2-H200` and filed seeds each minus base, dev set 3 per seed, the
guard areas per seed, and each seed's training card (card, image, attention kernel as logged, clipped-step share, grad
norm at steps 1-2 and the median over steps 1-300).

## The card

Every read here runs on the H200, so the paired comparison is between two training cards, read on one card. The entry
is ranked on the RTX 6000 PRO. An H200 number is never quoted on the RTX row. If the outcome is PASS and the user
replaces the adapters, `run.hardware` moves to H200 with the headline on sets 90-92: an H200-trained adapter is never
put on the RTX 6000 PRO row.

## Never claimed

- No difference between a number here and the entry's .782 (sets 34-36).
- No pooling of sets 90-92 with sets 80-85 or 34-36.
- No statement about held families beyond what F2 and its two per-family reports test.
- No cause for the card effect: the gradient-norm gap is reported as measured, and why it arises is not claimed.

## Stops

- A sha that differs, a gate that fails or a read that fails: stop and report, no rerun without the Dean.
- A training run that stopped part way restarts from step 0 (its time counted); it is never resumed from a partial
  state. A read of sets 90-92 that stopped part way is never used or redone in part: the read fails.
- A missing read or guard fails its rule.

## Log

- Dec 12 17:09Z: training queue written, not launched. Files outside the repository: `s617-q-h200-train.sh` (sha256
  865e2666), launched through `s617-launch-h200-train.sh` and `s617-holder-h200-train.sh`. It is the
  Dean-OK'd control queue of `PREREG-4800.md` with the seed as a variable, plus seed 0's draw, the two caps and the
  stop on a failed guard. The config gate was checked against the drawn configs of seeds 1 and 2 on halo-gpu. It
  starts when the Dean has read it, and it reads nothing of sets 90-92.
- Dec 12 17:16Z: final-read queue and rule written, not launched, before any read of sets 90-92. On synthetic reads
  the rule prints the same F1, F1-pair, F2 and F2-canvas numbers as the Dean-OK'd `PREREG-4800.md` rule, with
  `v2-H200` in place of the 4,800 seeds, and its outcome line gives PASS, NOT-WORSE and WORSE on inputs built for each.
- Dec 12 17:17Z: amended after the outside pre-read review (Pope 17:14Z, items 1-8), before any guard result or read.
- Dec 12 17:18Z: training queue launched as the Dean read and OK'd it (`s617-q-h200-train.sh` 865e2666, guard cap 4,320 s
  for the three `v2-H200` guards), at de80e7c3; seed 1 started 17:18:34Z. A first launch at 17:16Z was refused by the
  launcher's own already-running check, which matched its own command line; nothing ran. The check is anchored now
  (`s617-launch-h200-train.sh` be7b5c53).
- Frozen files outside the repository, sha256: filed-seed guard queue `s618-q-filed-guards.sh` c4909398 (item 5, run
  after the training queue ends; its cap is 8,640 s minus what the training queue's guards spent; it also prints the
  pooled per-area report of item 4), launcher `s618-launch-filed-guards.sh` 8c7a61e8, holder
  `s618-holder-filed-guards.sh` c80071c0; final-read queue `s618-q-h200-final.sh` cd0eee03, rule `s618-rule-h200.py`
  86ca8aea (rules on the clean ids; the queue refuses a rule with another hash), launcher `s618-launch-h200-final.sh`
  234db7eb, holder `s618-holder-h200-final.sh` 308f9712. The final read starts only after the training queue's SH2_DONE
  with the three `v2-H200` guards passed and the Dean's OK.
- Dec 12 18:34Z: seed 1 trained on the H200 in 4,568 s (cap 16,200 s), 2,400 steps at 1.83 s/step. Steps 1-2 loss
  .3995/.3378, grad_norm 4.03/2.23; median grad_norm over steps 1-300 .307; 0.4% of the 2,400 logged steps clipped.
  Adapter `checkpoint-2400` sha256 2117fa62, HF runs `prereg-h200/train/v2-H200-seed1` @16bc886a. Dev-3, reported with
  no rule: seen .952, held .693. Guard `v2-H200-s1` started 18:34:47Z.
- Dec 12 18:54Z: guard `v2-H200-s1` PASS in 1,160 s on the H200 (guard cap 4,320 s), base side equal to the 4,800-s0
  guard's on all 1,446 items. Math -.003 [-.017, +.010] n300; knowledge -.003 [-.015, +.010] n400; instructions +.027
  [-.013, +.067] n446; tools +.007 [-.013, +.027] n300. No area wholly below 0. HF runs `prereg-h200/guard/v2-H200-s1`
  @6e4a877d. Seed 2 started training at 18:54:09Z (draw 8f400048, projected 4,802 s).
- Dec 12 20:10Z: seed 2 trained in 4,571 s of training (9,139 s of the 16,200 s train cap spent so far), H200, code
  0f12584f. Steps 1-2 loss .3603/.3689, grad_norm 2.109/1.969; median grad_norm over steps 1-300 .295; 0.7% of the 2,400
  logged steps clipped. Adapter `checkpoint-2400` sha256 72c1187f, HF runs `prereg-h200/train/v2-H200-seed2` @a8dd6970.
  Dev-3, reported with no rule: seen .952, held .773. Guard `v2-H200-s2` started 20:10:23Z.
- Dec 12 20:29Z: guard `v2-H200-s2` PASS in 1,146 s on the H200 (guards spent 2,304 s of the 4,320 s cap), base side
  equal to `v2-H200-s1`'s on all 1,446 items (base.json differs only in its `seconds` field). Math -.017 [-.037, +.003]
  n300; knowledge -.013 [-.033, +.005] n400; instructions +.029 [-.011, +.070] n446; tools +.017 [-.007, +.040] n300.
  No area wholly below 0. HF runs `prereg-h200/guard/v2-H200-s2` @afdd2b53. Seed-0 draw done (4d8c3c0c, anchors
  f19cc44d); seed 0 started training at 20:29:29Z, 1.83 s/step, 7,061 s of the train cap left.
- Dec 12 21:45Z: seed 0 trained in 4,571 s of training (13,710 s of the 16,200 s train cap spent, the wait for its draw
  included), H200, code 0f12584f. Steps 1-2 loss .3676/.4192, grad_norm 2.188/2.078; median grad_norm over steps 1-300
  .309; 0.5% of the 2,400 logged steps clipped. Adapter `checkpoint-2400` sha256 7dcd4e31, HF runs
  `prereg-h200/train/v2-H200-seed0` @525f4cf4. Dev-3, reported with no rule: seen .944, held .653.
- Dec 12 22:05Z: guard `v2-H200-s0` PASS (guards spent 3,472 s of the 4,320 s cap), base side equal to the 4,800-s0
  guard's on all 1,446 items. Math -.013 [-.033, +.003] n300; knowledge -.010 [-.028, +.007] n400; instructions +.043
  [+.002, +.083] n446; tools +.013 [-.010, +.040] n300. No area wholly below 0. HF runs `prereg-h200/guard/v2-H200-s0`
  @56fd61d5. SH2_DONE 22:05:15Z: all three `v2-H200` seeds trained and passed their guards. The final read waits on
  the Dean's OK.
- Dec 13 01:35Z: filed-seed guards (item 2, reported, not a gate) started 01:16:07Z on the H200 after the Dean's
  Inkling row. Guard `v2-filed-s0` PASS in 1,156 s (4,012 s of that queue's guard cap left). Math -.010 [-.027, +.003]
  n300; knowledge -.003 [-.030, +.025] n400; instructions -.020 [-.061, +.020] n446; tools +.013 [-.017, +.043] n300.
  No area wholly below 0. HF runs `prereg-h200/guard/v2-filed-s0` @6e3436fe. Filed seed 1's guard started 01:35:24Z.
- Dec 13 01:54Z: guard `v2-filed-s1` PASS in 1,151 s (2,861 s of the guard cap left). Math -.007 [-.023, +.010] n300;
  knowledge -.010 [-.030, +.010] n400; instructions -.016 [-.056, +.025] n446; tools +.023 [-.007, +.053] n300. No area
  wholly below 0. HF runs `prereg-h200/guard/v2-filed-s1` @0dfb94e1. Filed seed 2's guard started 01:54:37Z.
- Dec 13 02:14Z: guard `v2-filed-s2` PASS in 1,174 s; the filed-guard queue ended SH2G_DONE (3,481 s spent, 1,687 s of
  its cap left). Math -.003 [-.017, +.010] n300; knowledge -.022 [-.045, +.000] n400 (upper bound at 0 after rounding,
  verdict unresolved, not wholly below 0); instructions +.004 [-.038, +.049] n446; tools +.020 [-.007, +.047] n300.
  HF runs `prereg-h200/guard/v2-filed-s2` @0c30eb84. The final read on sets 90-92 took the lock at 02:15:58Z and
  started with base-90 at 02:16:16Z (adapter sha256 checks passed).
- Dec 13 03:01Z: final read on sets 90-92 ended SH2F_DONE in 2,715 s (read cap 3 h), 21 reads on the H200, adapter
  sha256 checks passed. 598 of 600 specs clean. All 8, clean: base .294; filed v2 s0/s1/s2 .781/.783/.786 (mean .783);
  `v2-H200` s0/s1/s2 .881/.895/.890 (mean .889). Trained families on seen canvases: filed .896, `v2-H200` .968; held
  canvas: .917 vs .954; held families: .436 vs .658 (symmetry .542 vs .613, grid .329 vs .702).
  F1 +.105 [+.085, +.127] n598 PASS. F1-pair s0 +.100 [+.072, +.129], s1 +.112 [+.082, +.142], s2 +.104 [+.075,
  +.134], each PASS. F2 held families +.222 [+.162, +.280] n150 PASS (symmetry alone +.071 [+.000, +.138], grid alone
  +.373 [+.289, +.458]). F2-canvas +.037 [+.008, +.075] n80 PASS. F3 3/3 guards PASS. Outcome PASS: the `v2-H200`
  seeds are a candidate to replace the filed adapters; the user decides. Every read ran on the H200; an H200-trained
  adapter is never put on the RTX 6000 PRO row. The filed seed 2's guard knowledge interval reached 0 only after
  rounding (reported above). Rule output sha256 01e50135, HF runs `prereg-h200/final/rule` @f7f9877f.
- Dec 13 04:00Z: the user adopted the `v2-H200` seeds as the entry's adapters (headline on sets 90-92 clean,
  `run.hardware` H200), after the Dean's check of the final read (03:05Z) and an outside review of the claim
  (ADOPT-WITH-FIXES, 03:59Z). The adapters were copied, sha256 checked, to `tech-cosmos-halo/halo-svg-ministral-3-8b-lora`
  @f1dd72cc as `h200-seed0..2`; the filed RTX adapters stay in `seed0..2` and at e1b82e65. The reports this text
  promised follow, from the queue outputs on halo-gpu; nothing was trained or read again.

### Reports after the read

Lineage. Recipe v2 was trained on the RTX 6000 PRO on Dec 5 (seeds 0-2, adapters @e1b82e65) and filed at .7822 on
sets 34-36. On Dec 12 a 4,800-step continuation (`PREREG-4800.md`) ended when its seed 2 failed the guard at 17:03Z:
knowledge -.022 [-.040, -.005] (log 48b8b934, final 7a6b7721). The Pope then ordered this text at 17:05Z. It was
written at 7161f3b1 (branch tip f1493830, 17:09Z) and amended after the outside pre-read review at de80e7c3
(17:16Z). The Dean OK'd the training queue at 17:17Z and training launched at 17:18:34Z at de80e7c3. The Dean OK'd the
amended text at 17:32Z, 14 minutes after the launch, before any guard result or read. The final read ran on the
Dean's OK (Dec 12 22:11Z), from 02:16Z to 03:01Z on Dec 13.

Correction. The Question gives the H200's seed-1 gradient norms at steps 1-2 as 4.06 / 2.23. Those are from the
4,800-step run's seed 1 (same YAML, rows and `halo/`). This text's seed-1 run logged 4.03 / 2.23 (`trainer_state.json`
4.031 / 2.234).

Training card, all six seeds. Clipped share, steps 1-2 and median grad norm over steps 1-300 are read from each
adapter's `trainer_state.json` (2,400 logged steps each). The queue's own log parse gave medians .309 / .307 / .295 for
`v2-H200` s0 / s1 / s2.

| seed | card | image | torch, CUDA | attention | how trained | clipped | grad norm steps 1, 2 | median 1-300 |
|---|---|---|---|---|---|---|---|---|
| `v2-H200` s0 | H200 (sm_90) | halo:blackwell-1.3.0 | 2.11.0+cu130, 13.0 | flash_attention_2 (flash-attn 2.7.4.post1), logged | one piece, 4,571 s | 0.5% | 2.19, 2.08 | .307 |
| `v2-H200` s1 | H200 | same | same | same | one piece, 4,568 s | 0.4% | 4.03, 2.23 | .306 |
| `v2-H200` s2 | H200 | same | same | same | one piece, 4,571 s | 0.7% | 2.11, 1.97 | .295 |
| filed s0 | RTX 6000 PRO (sm_120) | halo:blackwell-1.3.0 | 2.11.0+cu130, 13.0 | not in the kept logs | 4 chunks, resumed at 601 / 1,401 / 2,201 | 60.7% | 11.0, 10.06 | 5.27 |
| filed s1 | RTX 6000 PRO | same | same | not in the kept logs | same | 66.4% | 18.1, 26.4 | 3.85 |
| filed s2 | RTX 6000 PRO | same | same | not in the kept logs | same | 54.0% | 23.3, 21.5 | 4.28 |

On the RTX card Halo's detector picks FlashAttention-4 when `flash_attn.cute` imports (compute capability 10 and up),
and another run in the same image on the same card logged `flash_attention_4`. The filed seeds' kept logs are tails
without that line, so their kernel is inferred, not logged. Training differs in more than the card: the `v2-H200` seeds
ran in one piece and saved once, the filed seeds ran in chunks resumed from checkpoints with their optimizer, scheduler
and RNG state. No cause for the score gap is claimed.

Training code. `halo/`, `scripts/training/`, the recipe YAML and the fixed-date template are equal at 12c2b7e4 (filed)
and 0f12584f (`v2-H200`): `git diff 12c2b7e4 0f12584f` touches only `competition/` (18 files: `rounds.py`, `sample.py`,
`textgen.py`, `svg_subset.py` and new image-mode files). The `v2-H200` data are the filed draws by sha256 (above).
The entry's `finetune.command` (`rounds.py` at this branch) writes the same `config.yaml` keys and values as
`config-h200.yaml` apart from paths (`max_steps` 2,400, `save_steps` 2,400 with no `--warmup-evals`,
`save_only_model` true) and runs `scripts/training/sft.py` once. Run uninterrupted, it is the one-piece path; with
`--resume` after an interruption it resumes from the last checkpoint, which this one-piece path never did.

Guards, H200, `general_check.py` at 7db2a12b, paired 95% intervals, adapter minus base. The base
side of every guard, the three filed-seed guards included, equals the 4,800-s0 guard's on all 1,446 items (0 differ).

| model | math (n 300) | knowledge (n 400) | instructions (n 446) | tools (n 300) |
|---|---|---|---|---|
| `v2-H200` s0 | -.013 [-.033, +.003] | -.010 [-.028, +.007] | +.043 [+.002, +.083] | +.013 [-.010, +.040] |
| `v2-H200` s1 | -.003 [-.017, +.010] | -.003 [-.015, +.010] | +.027 [-.013, +.067] | +.007 [-.013, +.027] |
| `v2-H200` s2 | -.017 [-.037, +.003] | -.013 [-.033, +.005] | +.029 [-.011, +.070] | +.017 [-.007, +.040] |
| `v2-H200` mean of 3 | -.011 [-.026, +.002] | -.008 [-.022, +.004] | +.033 [-.001, +.067] | +.012 [-.007, +.032] |
| filed s0 | -.010 [-.027, +.003] | -.003 [-.030, +.025] | -.020 [-.061, +.020] | +.013 [-.017, +.043] |
| filed s1 | -.007 [-.023, +.010] | -.010 [-.030, +.010] | -.016 [-.056, +.025] | +.023 [-.007, +.053] |
| filed s2 | -.003 [-.017, +.010] | -.022 [-.045, +.000] | +.004 [-.038, +.049] | +.020 [-.007, +.047] |

Base: math .940, knowledge .680, instructions .525, tools .833. No interval lies wholly below 0: the guard detects no
drop, which is not a proof of none. All three `v2-H200` seeds are slightly below the base on math and knowledge
(points -.003 to -.017), and the mean's intervals reach -.026 and -.022. Filed s2's knowledge interval reaches 0 only
after rounding.

Final read, 90-92. `eval.py` with its defaults, as `run.command` calls it: one greedy answer per spec,
`max_new_tokens` 1,024, batch 32, the fixed-date template. All 21 reads: 200 answers each, 0 at the 1,024-token cap,
0 verifier faults. The two specs that are not clean: eval-9000145 (absolute, set 90), a near duplicate of a trained
spec, and eval-9100104 (count, set 91), an exact match of one. The index held the SVG warm-up specs of the four v2
draws (seeds 0-3, each rebuilt to its sha256), the specs read before (dev set 3, sets 31-36) and, for 90-92, sets
80-85. The anchor rows were not in it: they are general prompts with no SVG spec, so this rule cannot match them. The
check records the match, not which draw matched.

| pass rate, sets 90-92 | n | base | filed v2, mean of 3 | `v2-H200`, mean of 3 |
|---|---|---|---|---|
| all 8 families, clean | 598 | .2943 | .7832 | .8885 |
| all 8 families, all specs | 600 | .2950 | .7839 | .8889 |

The filed adapters' .7822 on sets 34-36 is another set of specs read on another card. It is kept apart from these
numbers and never compared with them.

Reproducing. These adapters were trained on an H200 in halo:blackwell-1.3.0 (torch 2.11.0+cu130, flash-attn 2.7.4.post1
as the attention kernel). A rerun of the recipe on a card or stack where the gradient norm passes the clip of 1.0 on
most steps, as on the RTX 6000 PRO, is expected to score near the filed .783 on these sets, not .889.
