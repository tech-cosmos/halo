# Writeup facts: ft-hf SVG entry (Qwen3-4B-Instruct-2507)

Facts for the participant and a teammate to write SUBMISSION.md and the public writeup from. Not prose for the entry.
Every number names its source. "Not measured" means no run or file holds it. Sources: YAML = competition/submission.yaml
and SUB = competition/SUBMISSION.md on this branch (ddf8340c); commit messages of this branch; FACTS = the team's facts
sheet of Dec 4-6 (state/bake/facts-ft-svg.md); COORD = the team's coordination log, Dean lines marked VERIFIED. Logs
named `<stamp>-<who>` are the team's sandbox run logs (not in the repository). Where FACTS and the branch differ, the
branch is used (FACTS predates the HF org move 0acc6b1c and the H100 rerun ddf8340c).

## Entry

| Field | Value | Source |
|---|---|---|
| Track | ft-hf | YAML |
| Model | Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554 | YAML `extra.model`; recipe yaml `model_revision` |
| Base commit | db5cca3f2f529557a50dc9c76d116469dfbbdb32 (Halo `competition` branch) | YAML |
| Frozen recipe code | fa61ccfb (COORD Dean s60 "FREEZE = ft/svg fa61ccfb") | COORD 17:28Z Dec 3 |
| Branch tip | ddf8340c; every commit after fa61ccfb changes text, the yamls' default keys (f3accaa5) or the vLLM path of eval.py (c99169df) | git log |
| Diff vs base | 29 files, +5,254 / -30; outside `competition/` only two example yamls (+118). No file under `halo/` | `git diff --stat db5cca3f HEAD` |
| Recipe | examples/sft/qwen3/qwen3-4b-svg-warmup-lora.yaml | YAML `finetune.recipe` |
| Checkpoint | tech-cosmos-halo/halo-svg-qwen3-4b-lora, folders seed0, seed1, seed2 (private) | YAML; commit 0acc6b1c |
| Dataset | datasets/tech-cosmos-halo/halo-svg-qwen3-4b-data (private), licence CC BY 4.0 on the card (HF commit 48748904) | YAML; COORD Dean s247 VERIFIED |
| Hardware | one NVIDIA RTX PRO 6000 Blackwell Server Edition (`run.hardware` "RTX 6000 PRO") | YAML; FACTS (log FA line 1) |
| run.minutes | null: not timed on an RTX 6000 PRO (waits for a read-only org HF token) | YAML; COORD Dean s289 |
| partner_tracks, builds_on | [] both (builds_on: Pope decision, Dec 6) | YAML; FACTS |
| final_review | false | YAML |

## Headline

Pass rate (share of specs whose SVG passes every verifier constraint, no stray shape), all 8 families, eval sets 7, 8,
9 (600 specs, 25 per family per set), greedy, scored once after the freeze. Source: YAML `result`; COORD Dean s60 / s61
VERIFIED (logs 1203T171233-dean, 1203T172816-dean); rows kept as final-rows-fa61ccfb.

| Item | Value |
|---|---|
| Base | 0.152 (passes 35 / 35 / 21 on sets 7 / 8 / 9 = 91 of 600; Dean s98) |
| Trained, mean of 3 seeds | 0.670 (seed 0 0.675, seed 1 0.655, seed 2 0.680) |
| Gain, all 8 families | +0.5183, 95% +0.4750 to +0.5617 (paired bootstrap over 600 specs, Random(0), 2,000 draws; commit 8af791a7) |
| Gain, held-out families | -0.0800, 95% -0.1356 to -0.0289, wholly below 0 (same commit) |
| 600-step reference W600 | 0.585 (sets 7-9), 0.597 (sets 0-2) (COORD Dean s61) |

Repeats: 3 = three trainings (`--seed` 0, 1, 2); `result.seed` 0 names the first (YAML conditions).

## Evidence cells

Pass rate, trained = mean of three seeds; intervals are mean minus base, paired 95% (FACTS from logs FA/FB, COORD
Dean s60/s61). Sets 0-2 were read during development; sets 7-9 are the headline.

| Cell | n (7-9 / 0-2) | base 7-9 | trained 7-9 | diff 7-9 | base 0-2 | trained 0-2 | diff 0-2 |
|---|---|---|---|---|---|---|---|
| all 8 families | 600 / 600 | .152 | .670 | +.5183 [+.4750,+.5617] | .162 | .665 (.665/.668/.662) | Not measured |
| trained families, seen canvases | 375 / 364 | .136 | .849 | +.713 [+.672,+.754] | .173 | .850 | +.677 [+.627,+.723] |
| trained families, held canvas 250x400 | 75 / 86 | .133 | .876 | +.742 [+.644,+.831] | .093 | .876 | +.783 [+.702,+.861] |
| held families symmetry + grid | 150 / 150 | .200 | .120 | -.080 [-.136,-.029] | .173 | .096 | -.078 [-.136,-.020] |

Per seed, held families 7-9: s0 .140, s1 .060, s2 .160 (passes 21 / 9 / 24 of 150; base 30); per seed minus base
s0 -.060 [-.133,+.013], s1 -.140 [-.207,-.073], s2 -.040 [-.100,+.013] (FACTS, FA lines 275-283).

Per family, sets 7-9, passes of 75, s0 / s1 / s2 (base) (FACTS): absolute 73 73 74 (5), composition 74 74 74 (11),
count 40 40 42 (12), relative 68 67 67 (17), row 54 55 52 (6), z_order 75 75 75 (10), grid 9 2 15 (18), symmetry
12 7 9 (12). Count is the weakest trained family; grid and symmetry fall below the base.

Mean of three minus W600, sets 7-9: seen +.094 [+.057,+.133], 250x400 +.236 [+.138,+.329], held families -.013
[-.060,+.031] (FACTS). Verifier faults 0 on every model and set (COORD Dean s60, s61).

## Reproducibility

| Check | Result | Source |
|---|---|---|
| Base rescored twice more (Dec 4, sandbox made anew), seed 0 once more | all 600 rows equal each time by sha256 of [id, prompt, answer text, verdict] | commit 0710466e; log 1204T083200-dean |
| Teammate cold rerun of run.command, fresh clone, one H100 80GB, halo:hopper-1.3.0, exit 0 | base 0.1467; seeds 0.6767 / 0.6483 / 0.6783 (mean 0.6678); held families 52 of 450 (ours 54); 39.4 min wall | commit ddf8340c; COORD 17:04Z Dec 7 (relayed from the teammate's issue, no log on our side) |
| Same teammate, seed 0 only, earlier | .6767 (406/600) vs ours .675 (405/600), held .140 | COORD 22:37Z Dec 6 (relayed; not stated as verified) |
| Teammate's note | same GPU type byte-identical across their runs; another type moves a few rows | COORD 17:04Z Dec 7 |

## vLLM path (not used for any reported number)

vLLM 0.32.0 in its own venv on the same card, launch line in SUB. vLLM minus in-image, 600 specs, paired 95%.

| Sets | Model | in-image | vLLM | diff | rows equal | verdicts differ | Source |
|---|---|---|---|---|---|---|---|
| 0-2 | base | .162 (.1617) | .157 (.1567) | -.005 [-.013,+.002] | 475 | 5 (+1 / -4) | c99169df; log 1204T141804-dean; Dean s104 VERIFIED |
| 0-2 | seed 0 | .665 | .672 (.6717) | +.007 [-.008,+.022] | 436 | 20 (+12 / -8) | same |
| 7-9 | base | .152 (.1517) | .157 (.1567) | +.005 [-.003,+.013] | 439 answers | 7 | 68a8aa4e; log 1206T093121-tok; Dean s197 VERIFIED |
| 7-9 | seed 0 | .675 | .678 (.6783) | +.003 [-.013,+.020] | 443 answers | 26 | same |

Seeds 1 and 2 not run through vLLM. Sets 0-2 vLLM answer files not kept, so the differing answers were not read.

## What it is and why it works

- Task: from a plain-language layout spec (shapes, colours, counts, positions, sizes, relations on a canvas) the
  model writes one SVG. `generator.py` draws seeded specs from a gold scene, so each spec has checkable constraints
  and one gold SVG that meets them by construction.
- Scoring: `svg_subset.py` parses the answer's SVG subset (never raises; foreign elements become stray shapes);
  `verifier.py` gates, grades each constraint within a canvas-scaled pixel tolerance, and counts strays. A pass =
  every constraint met and no stray shape. No judge model. `eval.py` prints pass rate first, then mean reward, text
  outside the SVG, verifier faults and the per-family table; greedy, max 1,024 new tokens, batch 32.
- Splits (generator.py): 6 trained families (count, absolute, relative, row, z_order, composition), 2 held-out
  families (symmetry, grid), 5 base canvases + 4 train-only canvases in `train-wide` (9 trained sizes), held canvas
  250x400 (and no train canvas is its transpose). Eval set N = `eval_specs(N, 25)`, 200 specs. Three train-only
  families (diagonal, nested, ordered) exist for dev sets 10, 11 and are not in the recipe's draw.
- Recipe: SFT only, Halo `scripts/training/sft.py` driven by `rounds.py --rounds 0`. LoRA r 32, alpha 64, dropout 0,
  q/k/v/o/gate/up/down_proj; LR 5e-5 cosine, 5 warmup steps; batch 8 x grad accum 2 (16 answers a step); max_length
  2048; 2,400 steps (recipe yaml; YAML `finetune.command`).
- Data: 38,393 / 38,394 / 38,395 gold rows for seeds 0 / 1 / 2; train.jsonl sha256 4d8c3c0c / 677fb687 / 8f400048;
  published warmup.jsonl f30b7e2f / c0f731e8 / 2231db11 (FACTS; COORD Dean s62 VERIFIED). Train time 1,610 / 1,650 /
  1,632 s; train_loss seed 1 .0874, seed 2 .0869, seed 0 Not found. Adapters sha256 1f043e22 / 6c960622 / 54be19f1.
- Why held-out sets are clean: `rounds.py` keeps sets 0-2, 7-9, dev 3 and dev 10-11 out of training;
  `build_dataset.py` fails on an exact or near match (`overlap.py`: task sentences equal once numbers are masked and
  each number within the tolerance). Overlap with sets 0 1 2 3 7 8 9, raw / loose / canonical: 0 on every seed
  (COORD Dean s62 VERIFIED).
- Why it works (measured, not a mechanism claim): gold answers teach the trained families' layouts and carry to the
  unseen canvas (.876 on 250x400); they do not carry to the mirror and lattice relations of the held families.
- Code: seed 0 trained at d86cd79c on a training file fa61ccfb writes byte for byte; seeds 1, 2 at fa61ccfb (SUB).

## General-capability guard

`general_check.py`, adapter minus base, paired 95%; areas math GSM8K 300, knowledge MMLU 400, instructions IFEval 446,
tools BFCL 300; base .913 / .657 / .836 / .927. Rule: no area's interval wholly below 0. Source: FACTS; COORD Dean
s59 / s60 VERIFIED.

| Adapter | math | knowledge | instructions | tools | Log |
|---|---|---|---|---|---|
| seed 0 | -.010 [-.033,+.013] | +.007 [-.015,+.030] | -.007 [-.031,+.018] | +.003 [-.017,+.023] | 1203T144102-dean |
| seed 1 | -.013 [-.040,+.010] | -.022 [-.048,+.003] | -.007 [-.034,+.018] | +.007 [-.010,+.023] | 1203T161856-dean |
| seed 2 | +.003 [-.020,+.027] | +.020 [-.003,+.043] | +.009 [-.016,+.034] | +.007 [-.010,+.023] | 1203T165705-dean |

## Tried and dropped

| Idea | Result (dev set 3 unless named) | Source |
|---|---|---|
| Offline GRPO rounds from W600 (arms grpo, imitation, no-gold) | grpo seen +.016 [-.040,+.072], held +.040 [.000,+.093]; imitation -.008 / -.027; no-gold +.016 / .000; mark missed | FACTS (Dean s53) |
| Hard-mix GRPO, 5 rounds | collapse stop at round 3; best r0 seen +.032 [-.016,+.080]; missed | COORD sft s60 (log 1203T104338) |
| On-policy micro-rounds, 100 updates (branch sft/svg-lane ffcd1d5e) | greedy seen .848 -> .872 +.024 [-.040,+.080]; T=1 .744 -> .784 +.040 [-.040,+.136]; marks +.04 / +.06 with interval above 0: missed | YAML notes; SUB |
| Same, larger read (eval seed 21, 600 + 200 specs) | greedy trained +.020 [-.007,+.045]; count +.27 [+.18,+.36] but absolute -.05, relative -.06 | FACTS (log 1203T212945-sft) |
| Wider golds on W600 (WG) | held +.013 [-.040,+.067], seen -.008; missed | COORD sft s60 |
| Three extra train families (FAM) | held reward -.086 [-.138,-.040]; missed; generator work ended | COORD sft s62 |
| 1,200-step mid-schedule (CW1200) | +.032 [-.048,+.112]; missed | COORD sft s65 |
| W600 (600 steps) as recipe | replaced: CW2400 - W600 seen +.088 [+.024,+.160] | COORD Dean s59 VERIFIED |

## Disclosures

- Held-out families fall: sets 7-9 .200 -> .120, -0.0800 [-0.1356,-0.0289], wholly below 0; sets 0-2 .173 -> .096.
- Own generator and verifier; measures this task only.
- Sets 0-2 read in development; dev 3 chose the recipe; sets 7-9 scored once after the freeze.
- Set 4 (dev, scored once on seed 0 and W600): 3 of its 200 count specs are in seed 0's training rows under another
  wording; seeds 1, 2 none; not reported (SUB Limits; COORD Dean s62).
- Verifier colour tolerance: nearest palette colour within RGB distance 130, so lime passes as green, maroon as
  brown, silver and light gray as pink; decides no reported pass (6,000 kept final answers: every fill a palette name
  or white). Too strict once: same-colour shape on a shape is graded by document order; 8 of 319 reordered golds
  (sets 0, 5) fail (68a8aa4e; Dean s194 / s199 VERIFIED).
- No reported number came through vLLM; every one is in-image transformers.
- run.minutes not measured on the named card; 39.4 min is the teammate's H100 time.
- Repos are private: the rules judge a private model or dataset as missing; they must be public by the final.
- Training sandbox (halo-gpu) is a Daytona sandbox (COORD Dean s289); no partner platform is in this entry.

## Reproduce

`run.command` (YAML): `hf download tech-cosmos-halo/halo-svg-qwen3-4b-lora --local-dir /tmp/svg/adapters`, then
`eval.py` on sets 7, 8, 9 for the base and `--model /tmp/svg/adapters/seed{0,1,2}`. Training:
`python competition/svg/rounds.py --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0
--eval-sets`. Dataset: `build_dataset.py --publish <empty dir>` with the same arguments.

## Open fields (the participant's call)

title, description, run.config, run.minutes, finetune.post, writeup, trajectories, agents, artifacts, SUB "Branch of
the public fork", "Best-use tracks", "What it builds on" (builds_on is []), final_review.

## Outline of SUBMISSION.md (sections the file already has)

1. Track: track, model with revision, team lead, public-fork branch, best-use tracks.
2. What changed and why: task, generator, verifier, the SFT recipe; RL tried three ways and dropped.
3. Result: headline .152 -> .670, both intervals, the four-cell table, repeatability.
4. How to reproduce: run.command, training, eval, dataset build, vLLM pair, teammate's H100 rerun.
5. What it builds on.
6. Limits: from Disclosures.
7. Acknowledgment (filled: @tech-cosmos, 2026-12-01).
