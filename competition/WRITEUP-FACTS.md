# Writeup facts: ft-mistral SVG entry (E3, Ministral-3-8B)

Facts for the participant and a teammate to write SUBMISSION.md and the public writeup from. Not prose for the entry.
Every number names its source. "Not measured" means no run or file holds it. Logs named `<stamp>-<who>-<commit>.log`
are the team's sandbox run logs (not in the repository). "Manifest" is `competition/submission.yaml` on this branch
(52fe7b15 and later); "COORD" is the team board; "facts sheet" is the Dec 6 sheet `state/bake/facts-ft-mistral.md`. Where the
branch and the facts sheet differ, the branch is used (the sheet predates seed 3, vLLM, HF and the H100 rerun).

## Entry status

- The entry is **recipe v2 trained on one H200, 0.8885** (mean of `h200-seed0..2` on the 598 clean specs of final
  sets 90-92), as the manifest holds it since Dec 13. Until then it was the RTX-trained v2, 0.7822 on sets 34-36; the
  bullets below are that record.
- It changes only if issue #8 (RL stage B from the mixed text+image 4,800-step adapter, dan/svg-rl c040caf0, running
  since Dec 8 18:13Z on the team's GPU sandbox) passes its acceptance by **Dec 11 17:00Z** (COORD, Pope 18:15Z Dec 8).
- Acceptance as pinned, on unread sets 40-47: text seen >= .910; held not significantly below v2text4800; image seen
  > .496 with the paired interval above 0; the #6 guard passes. If not met by the stop: the entry stays v2 text-only .782.
- No #8 result belongs in this file or in the entry until that decision.
- DECIDED by default (Pope 14:15Z Dec 11): RL stage B stopped itself at round 0 on Dec 8 (#8, 20:04Z comment), so no
  RL model exists to pass acceptance by 17:00Z; the entry stays recipe v2 text-only .7822.

## H200 entry (adopted Dec 13 04:00Z)

The user replaced the filed adapters with the three `v2-H200` seeds (COORD Pope 04:00Z Dec 13), after the
pre-registered comparison `competition/svg/PREREG-H200.md` passed (log 0b7b07fd) and the Dean checked it from raw files
(Dean s711 03:05Z). The filed entry head was 3bda2834. Sections below this one, from "Headline (final sets 34-36)"
on, are the record of the filed RTX adapters; their numbers are never compared with sets 90-92.

| Field | Value | Source |
|---|---|---|
| Adapters | `h200-seed0..2` in tech-cosmos-halo/halo-svg-ministral-3-8b-lora @f1dd72cc (private), adapter sha256 7dcd4e31 / 2117fa62 / 72c1187f; filed `seed0..2` kept there and at e1b82e65 | HF repo_info @f1dd72cc (sft s659) |
| Training | Dec 12 17:18-21:45Z, one H200 (halo-gpu), image halo:blackwell-1.3.0, torch 2.11.0+cu130, flash_attention_2 (flash-attn 2.7.4.post1, logged), code 0f12584f (`halo/`, `scripts/training/`, recipe YAML, template equal to 12c2b7e4), filed draws 4d8c3c0c / 677fb687 / 8f400048 + anchors f19cc44d, one piece each (4,571 / 4,568 / 4,571 s), one save at 2,400 | halo-gpu /scratch/svg/ph2/queue.out; runs repo `prereg-h200/train/*` |
| Clipping | grad norm > 1.0 on 0.5 / 0.4 / 0.7% of 2,400 steps; steps 1-2 2.19/2.08, 4.03/2.23, 2.11/1.97; median 1-300 .307/.306/.295 (queue parse .309/.307/.295). Filed RTX: 60.7 / 66.4 / 54.0%, 11.0/10.06, 18.1/26.4, 23.3/21.5, median 5.27/3.85/4.28 | each adapter's `trainer_state.json` (sft s659) |
| Final read | sets 90-92, 600 specs, 598 clean (eval-9000145 near, eval-9100104 exact match of a trained SVG spec; anchors not in the index), 21 reads on the H200 Dec 13 02:16-03:01Z, greedy, max_new_tokens 1024, batch 32, 0 answers at the cap, 0 verifier faults | rule.out sha256 01e50135, runs repo `prereg-h200/final/` @f7f9877f; `eval_summary.json` of each read |
| run.minutes | 26: run.command from a fresh clone of 1f22a2af, empty HF cache, H200, 04:29:44-04:55:06Z Dec 13, 1,522 s, rc 0; 2,400 of 2,400 answers byte-equal to the final read, 0 verdicts differ | halo-gpu /scratch/svg/s659/time.out, log 1213T042343-sft-1f22a2afb0 (sft s659) |

| Pass rate, sets 90-92, clean (n) | base | filed s0 / s1 / s2 (mean) | H200 s0 / s1 / s2 (mean) |
|---|---|---|---|
| all 8 (598) | .2943 | .7809 / .7826 / .7860 (.7832) | .8813 / .8946 / .8896 (.8885) |
| all 8, all specs (600) | .2950 | .7817 / .7833 / .7867 (.7839) | .8817 / .8950 / .8900 (.8889) |
| trained families, seen canvases (368) | .2962 | .8913 / .9022 / .8940 (.8958) | .9755 / .9701 / .9592 (.9683) |
| trained families, held canvas 250x400 (80) | .4250 | .9375 / .9000 / .9125 (.9167) | .9625 / .9625 / .9375 (.9542) |
| held families symmetry + grid (150) | .2200 | .4267 / .4267 / .4533 (.4356) | .6067 / .6733 / .6933 (.6578) |

- Paired, clean: H200 - base +.594 [+.555,+.635]; filed - base +.489 [+.446,+.532]; H200 - filed (F1) +.105
  [+.085,+.127]; pairs +.100 [+.072,+.129], +.112 [+.082,+.142], +.104 [+.075,+.134]; held families (F2) +.222
  [+.162,+.280] (symmetry +.071 [+.000,+.138], grid +.373 [+.289,+.458]); held canvas (F2-canvas) +.037 [+.008,+.075];
  H200 - base on held families +.438 [+.360,+.516], on seen canvases +.672 [+.621,+.719].
- Dev 3 (no rule): H200 seen .944 / .952 / .952, held .653 / .693 / .773.
- Guards (H200, general_check.py at 7db2a12b, first rule): all six pass; tables in the PREREG log and the manifest
  notes. Pooled H200 mean: math -.011 [-.026,+.002], knowledge -.008 [-.022,+.004], instructions +.033 [-.001,+.067],
  tools +.012 [-.007,+.032] (state/sft/logs/s618-filed.log). Base side equal on all 1,446 items in all six runs.
  Filed s2 knowledge -.022 [-.045,+.000], 0 reached only after rounding.
- Lineage: filed v2 RTX Dec 5 -> 4,800-step continuation failed guard s2 knowledge -.022 [-.040,-.005] (Dec 12
  17:03Z, 48b8b934) -> PREREG-H200 ordered 17:05Z, written 7161f3b1, amended de80e7c3 (17:16Z); queue OK 17:17Z,
  launch 17:18:34Z, amended text OK 17:32Z (Dean s676), final-read OK 22:11Z (Dean s693).
- Disclose: one piece (H200) vs resumed chunks (RTX); no cause claimed; a rerun that clips heavily is expected near
  .783, not .889; the PREREG's Question quotes 4.06 at step 1, which is the 4,800-step run's, and this run logged 4.03.

## Identity

| Field | Value | Source |
|---|---|---|
| Track | ft-mistral | manifest |
| Model | mistralai/Ministral-3-8B-Instruct-2512-BF16 @ fb3313d27dd71163eb24636a1845883489b542f2 | manifest `extra`, recipe yaml |
| Base commit | db5cca3f2f529557a50dc9c76d116469dfbbdb32 | manifest |
| Diff vs base | 38 files, +9,194/-35; all under `competition/` (34), `examples/` (3) and `jinja-templates/` (1); no `halo/` file | `git diff --stat db5cca3f 52fe7b15` |
| Recipe config | examples/sft/ministral3/ministral3-8b-svg-warmup-lora.yaml | manifest `finetune.recipe` |
| Training code | H200 adapters: 0f12584f, whose `halo/`, `scripts/training/`, recipe YAML and chat template equal 12c2b7e4 (12c2b7e4 differs from 7a9d1873 only in anchors.py, its test and competition text) | manifest notes; facts sheet |
| Scoring code | eval.py, verifier.py, generator.py and the other eval files byte-equal to 5be87879 for the final read of sets 90-92 | manifest `conditions` |
| Chat template | jinja-templates/ministral3/ministral3-fixed-date.jinja (hub template @ fb3313d2, default system prompt without the render date) | manifest notes |
| GPU | entry: one H200 (`run.hardware`), training and the final read. Filed adapters: one RTX 6000 PRO (the team's Daytona sandbox "halo-gpu" then); peak 48,750 MiB by nvidia-smi | manifest; facts sheet |
| Clipping on the RTX card (filed adapters; H200 in the section above) | gradient norm above the clip 1.0 on 60.7 / 66.4 / 54.0 / 65.8% of 2,400 logged steps, seeds 0-3; step-1 norm 11.0 / 18.1 / 23.3 / 23.1. On an H200 the same YAML and halo/ at seed 1 (4,800-step run, learning rate still 0) logged 4.06 at step 1 against 18.1, loss .3995 against .3983: a rerun on another card may train differently | HF tech-cosmos-halo/halo-svg-ministral-3-8b-lora@e1b82e65 `seed*/trainer_state.json`; COORD sft s593 |
| Checkpoint | tech-cosmos-halo/halo-svg-ministral-3-8b-lora (private); `run.command` and `artifacts` pin @f1dd72cc, folders `h200-seed0..2` | manifest |
| Dataset | tech-cosmos-halo/halo-svg-ministral-3-8b-data @ 82020be8ee35128126fdd898e1ba3643f1e31eb6 (private, CC BY-SA 4.0; HF main on Dec 11, last commit 2026-12-06T22:49:56Z) | manifest; COORD bake s112/s113 |
| run | `run.hardware` H200, `run.gpus` 1, `run.minutes` 26; `run.command` scores the base and `h200-seed0..2` on sets 90, 91, 92 | manifest |
| final_review | false; `writeup`, `finetune.post`, `trajectories`, public-fork branch empty (the participant's) | manifest, SUBMISSION.md |

## Headline (final sets 34-36), filed RTX adapters, superseded Dec 13

Source: Dean's scoring, log `1205T152536-dean`, output `state/dean/artifacts/s141/final-ministral-v2.out`; same numbers
in the manifest. 600 specs (25 per family per set), greedy, scored once. Sets named before any v2 adapter existed.
Adapters (adapter_model sha256) 52c55d26 / df6ef04e / d450c315 for seeds 0 / 1 / 2.

| Cell | n | base | s0 | s1 | s2 | mean | mean - base [paired 95%] |
|---|---|---|---|---|---|---|---|
| all 8 families | 600 | .2833 | .7883 | .7750 | .7833 | .7822 | +.4989 [+.4567,+.5406] |
| trained families, seen canvases | 373 | .3244 | .9088 | .9035 | .9115 | .9080 | +.5836 [+.5344,+.6336] |
| trained families, held canvas 250x400 | 77 | .2597 | .8831 | .8831 | .9221 | .8961 | +.6364 [+.5325,+.7359] |
| held families symmetry + grid | 150 | .1933 | .4400 | .4000 | .3933 | .4111 | +.2178 [+.1400,+.2933] |
| all 8, without 7 overlapping specs | 593 | .2782 | .7858 | .7723 | .7808 | .7797 | +.5014 [+.4598,+.5464] |

- Per set, all 8 (34/35/36): base .2500/.2550/.3450; mean .7883/.7800/.7783 (facts sheet).
- Per family of 75, base / s0 / s1 / s2: absolute 21/75/75/75, composition 13/73/74/74, count 37/54/46/54, grid
  10/19/18/23, relative 33/73/71/70, row 12/57/64/63, symmetry 19/47/42/36, z_order 25/75/75/75 (facts sheet).
- Gate failures (reward 0 before grading): base 1/600, each seed 0. Verifier faults 0 (facts sheet).
- The 7 overlapping specs: exact training-row matches eval-3400114 (seed 0), eval-3600032 and eval-3600168 (seed 1),
  eval-3400090 and eval-3500074 (seed 2); near duplicate eval-3600122 (seed 0, overlap.py); eval-3600154 equals a spec
  of eval set 31, read before (manifest notes).
- Dev set 3 (not a reported set), all 8: base .280, seeds .730/.760/.785; trained families seen canvases base .344,
  seeds .880/.904/.888; mark fixed before training, seen >= .85, met by all three (facts sheet; logs 1205T115239-sft,
  1205T144629-sft, 1205T052525-sft).

## What changed and why it works

- Task: write an SVG from a plain-language layout spec (shapes, colours, counts, positions, sizes, relations on a
  canvas). `generator.py` draws seeded specs with machine-readable constraints and one gold SVG; `verifier.py`
  (pure Python) checks every constraint. No judge model. 8 families; 6 trained, 2 held out (symmetry, grid); 9
  training canvases, 250x400 held out.
- Recipe v2 = CW2400 (the ft-hf entry's recipe: `--train-split train-wide`, 2,400 SFT steps, rank-32 LoRA alpha 64
  on the language model's q/k/v/o/gate/up/down, LR 5e-5 cosine, batch 8 x accumulation 2, max_length 2048) + anchor
  rows. One SFT run of Halo's `scripts/training/sft.py`, driven by `rounds.py --rounds 0` (no RL rounds).
- Model-specific: `textgen.py` loads the image-text composite for text-only chats; completion marker `[/INST]`;
  Liger off (no applier for the class); fixed-date template so a prompt renders the same on any day. Dev set 3 base:
  .300 with the hub template (log 1204T125557-sft), .280 with the fixed-date one (log 1204T135513-sft).
- Anchor rows (anchors.py at 7a9d1873, anchors.jsonl sha256 f19cc44d, 4,262 rows, about 10 percent of rows): the
  base model's own greedy replies (fixed-date template, rev fb3313d2) to general prompts. Tool prompts 1,295 (seeded
  library of 12 functions: asked for, withheld, or beside an unrelated request); short format 1,296 (half ARC-train
  multiple choice; rest one word / one number / one JSON object); Dolly 15k train with format constraints 1,181;
  GSM8K train step by step 490. Dropped: replies cut at the cap or looping; prompts sharing a 10-word run with GSM8K
  test, MMLU test, IFEval or BFCL. 863 tool rows reply with [TOOL_CALLS]; 0 call an unoffered function; 0 SVG, loops
  or empty replies (facts sheet; Dean check log 1205T033354-dean).
- Why anchors: SVG-only data puts no constraint on off-task replies. v1 (SVG rows only) kept general skills on seeds
  0 and 1 and lost them on seed 2, trained the same way (see "Tried and dropped"). The base's own replies hold the
  adapter to answering off-task as the base does.
- SVG draws: train.jsonl sha256 4d8c3c0c / 677fb687 / 8f400048 for seeds 0/1/2 (same as v1 and the ft-hf entry),
  38,393 to 38,395 SVG rows + 4,262 anchor rows (manifest notes; facts sheet).
- Training ran in 4 chunks under 45 min per seed, each resuming the last complete checkpoint with optimizer,
  scheduler and RNG state, same 2,400-step cosine schedule. Seed 1 chunks 1,966 + 2,692 + 2,693 + 652 s; about
  3.1 s/step (facts sheet; COORD sft s211).

## Regression check (the guard)

Areas: math (GSM8K test, 300), knowledge (MMLU test, 400), instructions (IFEval, 446), tool calls (BFCL, 300); plus
1,500 further MMLU test items (0 shared with the 400), pooled 1,900. Base: math .930, knowledge .677, instructions
.518, tool calls .837 (log 1204T165300-tok). Batch 64, left pad. Cells: seed minus base, paired 95%. Logs
1205T120723-tok (s0), 1205T150019-tok (s1), 1205T053955-tok (s2); recomputed by the Dean.

| Area | s0 | s1 | s2 |
|---|---|---|---|
| math | -.003 [-.017,+.007] | +.003 [-.013,+.020] | +.007 [-.010,+.027] |
| knowledge (400) | +.005 [-.022,+.033] | -.007 [-.028,+.013] | -.025 [-.048,-.005] |
| instructions | -.007 [-.049,+.034] | -.013 [-.052,+.025] | +.009 [-.029,+.049] |
| tool calls | +.013 [-.017,+.043] | +.013 [-.017,+.040] | +.017 [-.010,+.043] |
| knowledge pooled 1,900 | +.0026 [-.0089,+.0142] | -.0016 [-.0116,+.0079] | -.0147 [-.0253,-.0042] |
| replies with [TOOL_CALLS] of 300 (base 245) | 250 | 244 | 252 |

- Original rule: a seed fails when any area's interval lies wholly below 0. Seed 2 fails it on knowledge, on the 400
  (-.025 [-.048,-.005]) and on the 1,900 (-.0147 [-.0253,-.0042]). Seeds 0 and 1 pass.
- Changed rule (Pope 12-05 06:54Z, set after reading seed 2): fail only if an interval lies wholly below 0 AND its
  point is below -.03, knowledge judged on the pooled 1,900. All three pass.
- Stated reason: v1 seed 1 (clean) shows the same cost on the 1,900, -.0137 [-.0284,+.0016]; the two clean v1 seeds
  differ on the 1,500, v1 s0 - v1 s1 +.0173 [+.0007,+.0333] (log 1205T062247-tok). On the 1,500 alone: v2 s2 - base
  -.0120 [-.0240,+.0000].
- Disclosure (must stay): the rule changed after the result; under the original rule v2 does not pass on three seeds.
  Seed 2's cost, about 1.5 points of MMLU, is reported as the recipe's cost.

## Seed 3 (check 5, disclosure only)

Trained later at 09726bc0 (same recipe), guarded under the original rule written down before the read (COORD Dean
s199 10:10Z Dec 6). Verified by the Dean (s211, s213). Not in the headline.

- Draw acf9b2c3, 38,395 rows; anchors regenerated on the sandbox, sha f19cc44d; adapter 3840a9d6 (COORD sft s279, s286).
- Dev 3: all .280 -> .700; seen .344 -> .832 (lowest of the four v2 seeds); held .173 -> .480 (log 1206T125209-sft).
- Guard (log 1206T132310-tok): math -.003 [-.030,+.023], knowledge 400 -.013 [-.037,+.010], instructions +.011
  [-.027,+.049], tools +.017 [-.013,+.047], pooled 1,900 -.0095 [-.0205,+.0016]; [TOOL_CALLS] 251 (base 245). PASS.
- Sets 34-36: .7483; +.4650 [+.4167,+.5100] over base; -.0339 [-.0550,-.0122] under the mean of seeds 0-2. Cells:
  seen canvases 341/373 (s0-2: 337-340), held canvas 68/77 (68-71), held families 40/150 (59-66): the shortfall is
  all on held families. Mean of four seeds .7737.

## Checks run on the entry

| Check | Result | Source |
|---|---|---|
| 1, public-recipe rebuild from a fresh clone of 09726bc0 | anchors.py gives f19cc44d (4,262 rows, byte-equal) in 21.6 min; seed-0 draw gives 4d8c3c0c (38,400 specs, 38,393 rows) in 721 s on CPU. Same card only; greedy bf16 on other GPU types not shown | log 1206T082626-tok-09726bc0dc; Dean s194 |
| 2, vLLM 0.32.0 vs in-image, sets 34-36, 600 paired specs | base fixed-date .2883 vs .2833, +.0050 [-.0083,+.0183], 498 equal answers, 15 verdicts differ; s0 fixed-date .7900 vs .7883, +.0017 [-.0083,+.0117], 457/9; base hub template .2733, -.0100 [-.0283,+.0067], 428/28; s0 hub .7817, -.0067 [-.0183,+.0033], 446/12. Seeds 1-3 not run through vLLM | log 1206T093121-tok-09726bc0dc; state/bake/logs/s103-c2-compare.out; Dean s197 |
| 4, verifier attack round 2 (golds of eval sets 0 + 5) | 17 picture-keeping mutations pass 400/400 except whole-document reorder 311/319 (8 specs with a shape on/inside a same-colour shape); 10 picture-breaking mutations pass 0 | state/bake/logs/s99-attack.out; COORD bake s99 |
| 4, colour tolerance (nearest palette colour within RGB distance 130) on the kept sets 34-36 rows | no adapter pass rests on it; 4 base passes do (#8b4513 as brown x3, #00ff00 as green x1): exact palette, base at most .2767 | Dean s194/s199 notes; bake NOTES s103 |
| Tokenizer regex warning | tokenizer.json @ fb3313d2 already holds the corrected pattern; forcing `fix_mistral_regex=True` changes 0 tokens on the seed-0 training rows, 4,262 anchor rows, sets 34-36 and dev 3 prompts | state/dean/artifacts/s244/regex-check.out; COORD Dean s244 |
| Teammate cold rerun of run.command (Dan, fresh clone, cold cache, 1x H100 80GB, halo:hopper-1.3.0) | base .2867; seeds .7950/.7800/.7800 (mean .7850); held families 66/60/58 of 150 (ours 66/60/59); 36.8 min wall; exit 0. Ran ft/svg-ministral at 6cc8018d; text added at bdce7e35 | COORD Pope 17:10Z Dec 7; manifest notes |

Same-GPU-type reruns are byte-identical; another type moves a few rows (Dan, COORD Pope 17:10Z Dec 7).
`run.minutes` stays null: Dan's 36.8 min is H100, the manifest names RTX 6000 PRO, and no RTX timing exists.

## Published (all private; going public is the participant's step)

- tech-cosmos-halo/halo-svg-ministral-3-8b-lora @f1dd72cc: the entry's folders h200-seed0, h200-seed1, h200-seed2
  (7dcd4e31 / 2117fa62 / 72c1187f); the filed folders seed0, seed1, seed2 (52c55d26 / df6ef04e / d450c315, also at
  e1b82e65) and seed3-not-in-headline (3840a9d6). Dataset tech-cosmos-halo/halo-svg-ministral-3-8b-data: SVG rows rebuilt with
  `build_dataset.py --publish` at 496c36fc + anchors/anchors.jsonl (f19cc44d), CC BY-SA 4.0. Every file downloaded
  back and hashed (state/bake/logs/s113-verify.out; Dean s245). Ministral licence Apache 2.0, ungated.

## Tried and dropped

| Item | Result | Source |
|---|---|---|
| v1 (SVG rows only), sets 31-33 | base .280, mean .753 (.7450/.7433/.7717), +.4733 [+.4294,+.5161]; held families +.0467 [-.0311,+.1289] | Dean s119, log 1205T012546-dean |
| v1 seed 2 guard | math -.033 [-.063,-.003], knowledge -.365 [-.417,-.315], instructions -.126 [-.179,-.072], tool calls -.693 [-.753,-.630]; 0/300 [TOOL_CALLS]; MC answers in prose; a phrase repeated in 69 tool / 59 instruction replies; no SVG in any reply | log 1205T013152-tok |
| v3: 8,608 anchor rows (about 20%, + 4,346 SciQ/OpenBookQA/CommonsenseQA train), seed 2 only | pooled knowledge -.0021 [-.0132,+.0089], no area down; dev 3 seen .808 under the .85 mark fixed before training (v2 s2 .888); held families 13/50 (v2 22) | facts sheet; log 1205T091330-tok |
| Image-to-SVG and mixed text+image probes (ft/svg-vision, seed 0, Modal H100, dev 3) | image only 2,400: image seen .520, mark .60 missed, text seen fell .328 -> .224. Mixed 4,800 (0c463076): text seen .944 / held .640, image seen .496 (62/125) +.488 [.400,.576], held .133; mark text >= .85 AND image >= .50 missed by one spec. Not entry numbers | facts sheet (Dean s151/s176/s204); /tmp/sft/s253b-mixed4800.out |
| #6 control, v2 text-only seed 0 at 4,800 steps (Dan, Modal, 0f12584f) | dev 3 text seen .928 (band .910-.930); its guard PASSES the original rule: math +.010 [-.003,+.027], knowledge 400 +.000 [-.018,+.020], instructions +.004 [-.031,+.040], tools +.027 [+.003,+.050], pooled 1,900 -.0021 [-.0116,+.0074]. One seed; not entered; the reference "v2text4800" in #8's acceptance | COORD Pope 22:55Z Dec 7; log 1208T054422-sft-7db2a12bae |

Image probe spend on Modal: $112.11 without the $0.43 image build (facts sheet). No partner platform ran the entry
(`partner_tracks: []`).

## Disclosures (Limits)

- Own generator and verifier; measures this task only. Held families gain +.2178, well under the trained +.5836.
- Guard rule changed after reading seed 2; seed 2 costs about 1.5 MMLU points; v1 lost off-task skills on 1 seed of
  3; v2 passing on four seeds does not prove no seed can fail.
- Seed 3 is the weakest seed (.7483), shortfall all on held families.
- Sets 34-36 were named after the training draws: 7 of 600 specs overlap (last row of the headline table drops them).
- Colour tolerance 130 lets some wrong named colours pass (lime as green, maroon as brown, silver / light gray as
  pink); the verifier is too strict on same-colour reorder (8 of 319).
- The regex warning is a false positive for this tokenizer (0 tokens change).
- The manifest says "RL stage B was tried (issue #8), stopped at round 0; not used." (Pope 14:15Z Dec 11). Do not quote any #8 number.
- The eval-only sets (GSM8K test, MMLU test, IFEval, BFCL) are read, not republished; not in `builds_on`.

## Reproduce

- Headline (`run.command`, one H200, 26 minutes): `hf download tech-cosmos-halo/halo-svg-ministral-3-8b-lora --revision
  f1dd72cc6e4cc11f1641343b3094b47ef6c51b59 --include 'h200-seed*/*' --local-dir /tmp/svg/adapters && for s in 90 91 92;
  do python competition/svg/eval.py --seed $s --out /tmp/svg/eval/base-$s; for k in 0 1 2; do python
  competition/svg/eval.py --model /tmp/svg/adapters/h200-seed$k --seed $s --out /tmp/svg/eval/h200-seed$k-$s; done;
  done` (needs a read token while the repos are private). The headline drops eval-9000145 and eval-9100104
  (`competition/svg/overlap-80-92.jsonl`).
- Filed RTX record (sets 34-36, superseded): the same loop at `--revision e1b82e65b01b13a9ea623d847066945c3df555e2`,
  folders `seed0..2`, sets 34 35 36.
- Train: `hf download tech-cosmos-halo/halo-svg-ministral-3-8b-data anchors/anchors.jsonl --repo-type dataset --revision 82020be8ee35128126fdd898e1ba3643f1e31eb6 --local-dir <data dir>`, then
  `echo "f19cc44dc2f3301706b6bb5ec2b837be25b27c897de7ee5ecdae7512b9d2cc9e  <data dir>/anchors/anchors.jsonl" | sha256sum -c`, then `python competition/svg/rounds.py --out <run
  dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets --anchors <data dir>/anchors/anchors.jsonl`.
  The anchors file is shipped, not regenerated: anchors.py made it on an RTX PRO 6000 (byte-equal rebuild there, check 1),
  and on an H200 it gave a different file, sha dd76f3a9, 4,263 rows (sft s587 Dec 12, halo-gpu /scratch/svg/p48g/anchors-h200-dd76f3a9).
- Rebuild SVG rows: `python competition/svg/build_dataset.py --publish <empty dir> --out <run dir> --seed 0
  --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets` (anchor rows come only from the pinned anchors.jsonl, which anchors.py generated).

## Where sources differ or are stale

- Cutoff: AGENTS.md and the manifest header on this branch say Dec 10, 11:59 PM CET; the live organizers' branch says
  Dec 13, 11:59 PM PT = Dec 14 07:59Z (COORD Pope 06:12Z Dec 8).
- Check 2 intervals: the manifest's are tok's bootstrap (seed 0, 10,000); the Dean's rerun differs by up to .002
  (e.g. base fixed-date [-.0067,+.0183]). Manifest values used here.
- Regex check row count: the check (Dean s244 `check.py`) rendered all 38,400 specs of the seed-0 draw, prompt and
  gold, which hold its 38,393 training rows; SUBMISSION.md says so.
- Facts sheet lists vLLM, run.command, seed 3 as not done; all were done later (branch used).

## Outline of SUBMISSION.md (sections the file already has)

1. Track: track, model + revision, team lead, status line, public-fork branch (empty).
2. What changed and why: task, generator/verifier, recipe v2, fixed-date template, why anchors.
3. Result: headline line; 5-row table; guard paragraph with both rules and the disclosure; guard table; seed 3.
4. How to reproduce: run.command, training commands, vLLM path and check-2 table, H100 rerun.
5. What it builds on: ARC, Dolly 15k, GSM8K train, the edited chat template, with licences; eval-only sets named.
6. Limits: from "Disclosures".
7. Acknowledgment (filled: @tech-cosmos, 2026-12-01).
