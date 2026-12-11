# Writeup facts: ft-gemma tornado entry (Gemma 4 26B-A4B detects tornadoes on TorNet radar)

This is a facts sheet to write SUBMISSION.md and the writeup from. It is not prose for the entry, and the entry stays Dan's:
his eval (`competition/tornado/eval.py`, `metrics.py`, `render.py`, `tornet.py`, `test_tornado.py`, commit fd8262c1) is
unchanged here. Every number names its source. Branch `ft/tornado-gemma`; all times are Dec 10, 2026 (UTC).

Source keys:
- HF = the private model repo `tech-cosmos-halo/tornado-runs`, written as folder @ revision. Every file below was read back
  from HF at 1a212d32 for this sheet, and its sha256 (first 16 hex) is given.
- COORD = .conclave/COORD.md. "Pope HH:MMZ" is a line in Pope's decisions, "Dean sNNN" a Dean line there; "sft sNNN" also
  points at state/sft/NOTES-sft.md.

## 1. Entry

| Field | Value | Source |
|---|---|---|
| Track | ft-gemma | Pope 01:55Z |
| Model | google/gemma-4-26B-A4B-it, revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 | eval.py `REVISION`; sft-lora.yaml |
| Data | TorNet, HF dataset jakeryderv/tornet at a48b6534f7c2275cbb2430738ae788a219abf895 (Dan's pinned mirror), CC BY 4.0 per PREREG; catalog.parquet sha256 e150bdd2aba70cf3 | tornet.py `REPO`/`REVISION`; sft s430 |
| base_commit | e4048dd7cbbfbc71dacf58281fa0f9063675af9f, the Halo `competition` commit Dan's branch starts from | `git merge-base HEAD halo/competition` |
| Diff vs base | 14 files, +1,319 / -0, all new files under competition/tornado/ plus this sheet and the manifest. Dan's 5 files (+635) and 9 of ours: train_draw.py, test_train_draw.py, sft-lora.yaml, val_score.py, PREREG-train.md, guard.sh, guard_gemma.py, gemma_calls.py, test_gemma_calls.py. Nothing under halo/ | `git diff --stat e4048dd7 HEAD` (before this commit); csi.py and test_csi.py (CSI, 4a) added Dec 11 |
| Pre-registration | competition/tornado/PREREG-train.md: draw, recipe, smoke, the read's rule; amendments 10:50Z (H100 read, same-GPU base) and 11:25Z (guard port), each committed before any row it governs | commits 7afc947e/8fd650bb (Dean s485 OK 09:24Z), 6fa08419, 93753d76, 83a93af8 |

## 2. Training data (`train_draw.py plan`, seed 0)

- TRAIN partition only. The 25 storm episodes that hold samples in both partitions are left out of training and
  validation (plan.json `excluded_test_episodes: 25`).
- Validation: train episodes with `sha256(str(episode_id)) % 20 == 0` (pool TOR 453, WRN 2,887, NUL 4,937); 200 rows
  (67 TOR, 67 WRN, 66 NUL) over 138 episodes. Read during development, never used to pick anything.
- Train: 8,000 each of TOR, WRN, NUL (pool 11,348 / 50,855 / 100,890), seeded-shuffle prefix: 24,000 rows over 7,209 episodes.
- Overlap, checked for this sheet against the catalog and the test prediction rows: 0 train or validation episodes among
  the 1,780 test episodes, 0 shared between train and validation, every drawn file from the train partition.
- plan.json sha256 ac21121f316e1191 (HF train/plan.json; equal on hq and the sandbox, sft s432).
- The rows as files: private HF dataset tech-cosmos-halo/tornado-gemma-sft @939cef07 (sft s443). The training machine's
  files were not kept, so they were rendered again at 64693d0f into the same path: plan.json and config.yaml equal the
  copies in HF train/ byte for byte, 300 pictures rendered twice matched, and the re-download matched every file's sha256.
  train.jsonl sha256 a0d82f3171d57309, val.jsonl a05a7f7915416da0, PNG-SHA256SUMS 0c2536c295136337.
- Row: Dan's rendered picture (lossless PNG of the uint8 RGB render) and his PROMPT as the user turn; the assistant turn is
  `{"tornado": true|false}`, the training form `eval.py --prompt-form training` reads. Halo's render of a row equals
  eval.py's training-form prompt byte for byte (rowcheck, HF smoke/rowcheck.log). The loss covers 9 tokens a row: the
  model-turn marker, the answer and the closer; only ` true`/` false` carries information (sft s432; PREREG unchanged).
- No model generated any row: labels are TorNet's.

## 3. Recipe and training

| Field | Value | Source |
|---|---|---|
| Recipe | competition/tornado/sft-lora.yaml; `train_draw.py rows` writes the run's config.yaml from it (HF train/config.yaml sha256 dec624be1a41839e) | |
| LoRA | r 16, alpha 32, dropout 0.05 on q_proj, k_proj, v_proj, o_proj of the language model only: 11,489,280 trainable parameters, 230 tensors, no vision-tower, projector, expert or router module | sft s432 adapter check; bake STEP 0 (COORD 09:17Z) |
| Optimizer | 8 x 4 = 32 rows a step, 750 steps (one epoch), lr 1e-4 cosine, 20 warm-up, bf16, sdpa, gradient checkpointing (non-reentrant), max_length 1,024, no packing, seed 0 | config.yaml |
| Command | `python competition/tornado/train_draw.py plan <dir> && python competition/tornado/train_draw.py rows <dir> --workers 20 && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py <dir>/config.yaml`, one GPU, commit 36ec9bff. The allocator setting was in the launch, not the recipe | sft s432 scripts |
| Hardware | NVIDIA H100 80GB HBM3, image halo:blackwell-1.3.0 | HF train/gpu.txt |
| Time | train_runtime 1,523 s, 15.76 rows/s, 0.492 steps/s; 216,000 trained tokens | HF train/full-train.log |
| Loss | mean per 50 steps 2.190, .065, .058, .063, .058, .055, .056, .053, .050, .053, .051, .055, .051, .050, .051; train_loss .1974 | sft s432; full-train.log |
| Version | v1, frozen (Pope 03:30Z Dec 11); replaced as the entry by v2 (Pope 09:20Z Dec 11) after v2 beat it by the PREREG v2 rule (section 4c) and passed the guard (section 6b) | manifest `extra.adapter_version` |
| v2 draw (run: section 4c) | Pope 03:55Z Dec 11, option B: 96,000 rows, TOR 11,348 (the whole usable pool) / WRN 28,370 / NUL 56,282 (pool ratio), TOR 11.8%. Not balanced as Dan asked: the usable TOR pool (11,348) caps a balanced draw at 11,328 a category, 33,984 rows (1.42x v1). Rule: v2 replaces v1 only if paired v2 minus v1 all-AUC CI lo > 0 on the same read and GPU type | competition/tornado/PREREG-train.md, v2 section |
| Adapter read | train/checkpoint-750 (the final one; no checkpoint chosen on a score): adapter_model.safetensors sha256 60da85e619a4ec80, adapter_config.json 7c295054b4855405 | HF train/ @cbd3bcdf |
| Smoke | 50 steps, 2.24 s/step; loss steps 1-10 mean 7.6706 -> 41-50 .0705; projected 28 min for the epoch, under the 3.0 h time rule, so no cut | HF smoke/ @9364e3ef |

## 4. The read (full test, once, PREREG rule)

Commands: `eval.py --prompt-form training --batch-size 16 --out <dir>` for the base and with `--adapter checkpoint-750`
for the tuned side, commit 6fa08419, one job on the H100 (base 10:55:03-11:28:40Z, tuned 11:28:40-12:05:22Z).
Rule: `metrics.compare(base, tuned, seed=0)` all-AUC difference, episode-bootstrap 95% interval lower bound > 0.

| Subset | n positives / negatives | Base AUC | Tuned AUC | Paired difference [95%] |
|---|---|---|---|---|
| all (TOR vs WRN+NUL) | 1,991 / 29,476 | .62558 [.60001, .65135] | .83917 [.81539, .86073] | +.21359 [.19304, .23429] |
| vs_warned (TOR vs WRN) | 1,991 / 10,703 | .58189 | .72801 | +.14612 [.11490, .17226] |
| vs_random (TOR vs NUL) | 1,991 / 18,773 | .65049 | .90254 | +.25205 [.23391, .27203] |
| PR AUC all | | .12951 | .35024 | +.22073 [.17457, .26390] |
| PR AUC vs_warned | | .22900 | .39247 | +.16347 |
| PR AUC vs_random | | .21403 | .65561 | +.44158 |

Verdict: PASS. Dean s495 reproduced +.2136 [.1930, .2343] from the rows (COORD Results 12:11Z). The point AUCs were
recomputed again for this sheet from the prediction rows with a plain rank AUC (all .6256 / .8392, vs_warned .5819 /
.7280, vs_random .6505 / .9025). Mean answer mass (the probability on `true` plus `false`): base .99999988, tuned .99995589.

Files (HF read-h100/ @44b7a6ba): base-training/predictions.jsonl 10f0bb71e5916cbf, summary.json 0ab887d67e900e1c;
tuned-training/predictions.jsonl 765afdbe75bce1e0, summary.json 8e62d3005b82468e; read.txt bc21ebfdd21b436e.

Validation slice (200 rows, reported only): base all AUC .6484 [.5602, .7303] (HF smoke/val-base, 7878247fcae8a244),
tuned .7969 [.7069, .8696] (HF train/val-final, 3753993916ffbdcf).

## 4a. CSI next to the TorNet paper (Pope 03:30Z Dec 11; computed after the read, not pre-registered)

CSI = hits / (hits + false alarms + misses) of tornado against every other sample, the paper's threshold score.
`competition/tornado/csi.py` (stdlib only) picks each side's threshold by max CSI on its own 200 validation rows
(HF smoke/val-base and train/val-final above; a tie keeps the higher threshold), applies it to the same full-test rows
as section 4, and resamples the 1,780 test episodes (1,000 draws, seed 0). The interval leaves out the threshold's own
uncertainty from 200 rows. sha256 of its printed JSON on the four files: 6de8aff7d5e35d1d.

| Threshold picked on | Side | Threshold | Val CSI | Test CSI [95%] | Hits / false alarms / misses |
|---|---|---|---|---|---|
| val rows (the rule asked for) | base | .000007 | .3741 | .0737 [.0615, .0882] | 1,562 / 19,208 / 429 |
| | tuned | .4378 | .5119 | .2185 [.1837, .2576] | 1,231 / 3,644 / 760 |
| | difference | | | +.1448 [+.1187, +.1735] | |
| val rows weighted to the train pool's class mix (TOR 7.0%, WRN 31.2%, NUL 61.9%; no test information) | base | .000123 | .1436 | .0968 [.0784, .1167] | 580 / 4,002 / 1,411 |
| | tuned | .5927 | .3403 | .2380 [.1982, .2805] | 929 / 1,913 / 1,062 |
| | difference | | | +.1412 [+.1127, +.1688] | |

- The TorNet paper's CNN baseline: CSI .3380 (Table 2, view "Confirmed vs All", mean of 5 seeds, sd 6.3e-3; read at
  arxiv.org/html/2401.16437 on Dec 11; not rerun here, its threshold rule not checked).
  The tuned model is below it on either rule. A ceiling that picks the threshold on the test rows themselves (not a
  result) gives tuned .2401 and base .0991, also below .338.
- Why the two rules differ: validation is balanced (67 TOR of 200, 33.5%) while the test split holds 6.3% tornadoes,
  so a threshold tuned on the balanced rows flags too many test samples (the base flags 20,770 of 31,467).
- Rerun: `python competition/tornado/csi.py <val-base> <val-tuned> <test-base> <test-tuned>` on the four
  predictions.jsonl files (HF smoke/val-base, train/val-final, read-h100/base-training, read-h100/tuned-training @1a212d32).

## 4b. Yardstick and sources (Pope 04:00Z Dec 11, from Dan's review; each read at the source on Dec 11)

| View (paper's name) | CNN ROC AUC | CNN CSI | Adapter ROC AUC (section 4) |
|---|---|---|---|
| all (Confirmed vs All) | .8742 | .3380 | .83917 |
| vs_warned (Confirmed vs Warnings) | .7928 | .3548 | .72801 |
| vs_random (Confirmed vs Random) | .9206 | .5244 | .90254 |

- CNN numbers: the paper's Table 2, mean over 5 seeds (sd 5.9e-3 to 1.7e-2), arxiv.org/html/2401.16437. The adapter is
  below the CNN on every view; the manifest quotes only the CSI for "all".
- Paper: M. S. Veillette, J. M. Kurdzo, P. M. Stepanian, J. Y. N. Cho, S. Samsi, J. McDonald, "A Benchmark Dataset for
  Tornado Detection and Prediction using Full-Resolution Polarimetric Weather Radar Data" (arXiv 2401.16437), MIT
  Lincoln Laboratory, doi 10.1175/AIES-D-24-0006.1.
- Licences: Zenodo record 12636522 ("TorNet 2013 (and catalog)", M. Veillette, MIT Lincoln Laboratory) lists
  "Creative Commons Attribution 4.0 International" (the page also lists "MIT License"); github.com/mit-ll/tornet code
  is "MIT license" and states no dataset licence; the mirror jakeryderv/tornet card: `cc-by-4.0`, "This repackaging
  changes the container format only". google/gemma-4-26B-A4B-it: apache-2.0.
- Read determinism, for `repeats`: H100 vs H200 base reads differ by at most .00117 per sample (section 5).
  Repeats (Pope 04:00Z item 1): three reads a side on H200s: base three on the second H200 sandbox (all AUC 0.62558 / 0.62558 / 0.62558, identical); v2 the chain's read on the first H200 sandbox, since lost, and two on the second (0.86668 / 0.86668 / 0.86668, identical; the same GPU type, not the same machine); HF tornado-runs repeats/ @720e0a90. AUCs here are the read script's 5-place values, spreads rounded up; inference only, one training seed (0).

## 4c. v2: 96,000 rows (Pope 03:55Z Dec 11, option B; PREREG v2 56f20cf0)

Draw: every usable TOR sample of the train pool (11,348) and WRN 28,370 / NUL 56,282 in the pool's ratio, the same 200
validation rows, the 25 test-shared episodes left out; plan.json f873388411481ce6, train.jsonl 387d622419b5999e, val.jsonl
d283fd0a39502cc9. Recipe unchanged but for the steps: 3,000 (one epoch), on an NVIDIA H200: train_runtime 5,716 s,
16.8 rows/s, train_loss .06349. Adapter v2/train/checkpoint-3000 (the final one), adapter_model.safetensors sha256
35d63ee626574f15 (HF tornado-runs v2/train @5267cf25; released alone, with its card, as private HF tech-cosmos-halo/tornado-gemma-v2 @a4294e90,
files equal to the run's). Rows as trained: private HF dataset tech-cosmos-halo/tornado-gemma-sft @dd062c95, folder v2/ (plan.json and config.yaml equal
to the run's copies, no picture written after training started; the LFS oids of all 57 v2/ files equal v2/SHA256SUMS,
checked on HF by the Dean, s570, since the sandbox was lost before the re-download check). Validation slice: all AUC .80108 [.70919, .86989] (v1 .79693).

Rule (PREREG v2): v2 replaces v1 only if the paired v2 minus v1 all-AUC interval's lower bound is above 0 on the same
full-test training-form read and GPU type. Both adapters read at commit 696dbebd on one H200 (v2 06:50:12-07:24:39Z,
v1 07:24:39-08:00:12Z), n 31,467, the same ids. Result: V2 REPLACES V1.

| Subset | v1 (H200) | v2 (H200) | Paired v2 minus v1 [95%] |
|---|---|---|---|
| all AUC | .83916 | .86668 | +.02751 [+.02114, +.03465] |
| vs_warned AUC | .72800 | .75964 | +.03164 [+.02278, +.04109] |
| vs_random AUC | .90254 | .92770 | +.02516 [+.01838, +.03215] |
| PR AUC all | .35023 | .40965 | +.05942 [+.03677, +.08073] |

v1's H200 read gives all AUC .83916, the same as its H100 read (.83916). Beside the rule, v2 minus
the H200 base read (HF base-training @6a7a7994, the same GPU type; a separate job, Dec 10): all AUC +.24110
[+.22085, +.26050]; against the H100 base rows (mixed GPU types) +.24110 [+.22084, +.26050] (section 4d).
CSI by 4a's rule (csi.py on smoke/val-base, v2 val-final, read-h100/base-training, v2 tuned-v2-training): v2 threshold
.2227, val CSI .4939, test CSI .2584 [.2154, .3023] (1,190 / 2,614 / 801); minus base
+.1847 [+.1514, +.2199]. Still below the CNN's .338.
Files (sha256, 16): v2 predictions dde5bdf811b0205e, summary 7d79ba836c60c525;
v1 H200 summary 371b49620b4b6737; rule.txt c87654c6f783997e; v2 val-final predictions
4f81bbc596cc6e7d; csi.py output c4e69112538daceb.
Regression guard on v2: PASS (section 6b). Repeats: base 0.62558 / 0.62558 / 0.62558, v2 0.86668 / 0.86668 / 0.86668 (section 4b).

## 4d. How to read the v2 claim (Pope 08:25Z Dec 11, from an outside review; $0, computed on hq from the HF rows)

- What the rule shows: the v2 recipe and checkpoint beat v1 on the same read. v2 differs from v1 in more than the row
  count: 4x the rows (96,000 against 24,000), 3,000 steps against 750, 11.8% tornado rows against 33%. One training seed
  (0) each. It does not show that more data alone helps, and the spread across training seeds is untested: the
  repeats are re-reads of the same adapters, not retrains.
- Against the TorNet paper's CNN: v2's all AUC .86668 [.84494, .88503] is below the CNN's .8742, and .8742 lies inside
  v2's interval. The inputs differ (one rendered picture of one radar view against the CNN's full radar tensors). Neither
  parity nor a win over the CNN is claimed. By view: vs_warned v2 .75964 [.72293, .79224], the CNN's .7928 above the
  interval (below the CNN); vs_random v2 .92770 [.91466, .93926], above the CNN's .9206 point but with .9206 inside the
  interval (no win claimed). On CSI v2 is below it (.2584 against .338, section 4c).
- v2 minus base on one GPU type: the H200 base read (Dan's eval at fd8262c1 = eval.py at 6fa08419, a separate job on
  Dec 10, predictions 632c5a492c44a5f7) against the v2 H200 read, same 31,467 ids in the same order, `metrics.compare`
  seed 0: all AUC +.24110 [+.22085, +.26050]; vs_warned +.17776 [+.14864, +.20480]; vs_random +.27721 [+.25709, +.29717];
  all AUC-PR +.28016 [+.22248, +.33290]. The H100 base rows give all AUC +.24110 [+.22084, +.26050] (mixed GPU types).
  Values floored at 5 places. Computed with numpy and a rank-AUC / step-AP stand-in for sklearn.metrics that reproduces
  rule.txt's v2 minus v1 to every printed digit.
- Base points of the manifest's table: the H200 base read (base-training @6a7a7994, predictions 632c5a492c44a5f7),
  half-up at 5 places (sft s508, Dean s581): all AUC .62558, vs_warned .58188, vs_random .65049; PR AUC all .12949,
  vs_warned .22895, vs_random .21403. The H100 base rows (section 4) give .58189, .12951 and .22900 for the same three.
- Every test-split read so far (training form, full test, n 31,467 unless said): base H200 (Dec 10, also the generation
  form); base H100 2,000-row check, then base H100 full and v1 H100 (Dec 10, one job); v1 H200 and v2 H200 (Dec 11, one
  job). v2 was planned after v1's test result was known (Pope 03:30Z Dec 11, about 15 h after v1's read); its rule was
  fixed before any v2 row was trained or read (PREREG 56f20cf0).
- Same-radar time overlap (optional check): a test scan counts as near when a training row's scan comes from the same
  radar site with its last frame within 24 h of the test scan's last frame (catalog.parquet e150bdd2aba70cf3, plan.json
  of each run). Dropping the near scans and recomputing on the rest, `metrics.compare` seed 0:

| Test scans dropped: near ... | Dropped | Kept (TOR) | v2 minus v1 all AUC [95%] | v2 minus H200 base all AUC [95%] |
|---|---|---|---|---|
| nothing (the rule) | 0 | 31,467 (1,991) | +.02751 [+.02114, +.03465] | +.24110 [+.22085, +.26050] |
| v1's rows | 2,283 | 29,184 (1,871) | +.02688 [+.02025, +.03411] | +.24153 [+.22091, +.26340] |
| v2's rows (also v1 or v2) | 2,600 | 28,867 (1,850) | +.02751 [+.02065, +.03460] | +.24060 [+.22111, +.26285] |
| any train-partition scan | 2,692 | 28,775 (1,849) | +.02748 [+.02074, +.03423] | +.24033 [+.21984, +.26149] |

  The review counted 2,634 such scans by its own definition, not given; none of these counts matches it. The difference
  does not move outside the rule's interval on any of them. Values floored at 5 places; output sha256 4553dca87793fe5d.

## 5. H100 against H200

- The verified base reference is the H200 run of Dan's eval at fd8262c1 (sft s428, Dean s483): training form all AUC
  .6256 [.6000, .6513], generation form .6393 [.6127, .6648]; HF base-training @6a7a7994 (predictions 632c5a492c44a5f7,
  summary ff1b6dd14f2ed6ae) and base-generation @71da4a7d (9dc68f0ad3f6d2fc, 43a6de5a563bcaac).
- The sandbox for training came up as an H100, so the read ran there with a same-GPU base rerun (Pope 10:25Z, PREREG
  amendment 10:50Z). The H200 base stays the number reported to Dan.
- 2,000-row check (`--limit 2000 --seed 0`, pinned by Dean s487 before it ran): max per-sample |p diff| .00077, subset
  all AUC H100 .6243 vs H200 .6240 (+.0003): PASS against the marks < .01 and <= .002 (HF read-h100/check2000-base,
  predictions 77f2db3c185a5f54).
- Full test: H100 base vs H200 base max |p diff| .00117, mean 3.9e-8; all AUC .62558 on both. Tuned vs H200 base gives
  +.21359 [.19304, .23429], equal to the same-GPU pair to 5 decimals (read.txt).

## 6. Regression guard (the ASM entry's guard, ported to Gemma 4)

Code: guard.sh runs competition/svg @3603ca15 and the ASM guard.py @7205ca62 unchanged, through guard_gemma.py (Gemma 4
model, hub chat template at 4d7ae498, eval.py's loader with the adapter checked tensor for tensor, and a reader turning
Gemma 4's `<|tool_call>` calls into the `<tool_call>{json}</tool_call>` form the pinned scorer reads; both sides use it).
Reviewed by Dean s492; PREREG amendment 11:25Z before any row. Commit 83a93af8, H100, 12:11:07-13:35:52Z.
Rule: FAIL if any area's paired 95% interval, or pooled knowledge's, lies wholly below 0.

| Area | n | Base | Adapter | Difference [95%] | Items (id sha) |
|---|---|---|---|---|---|
| math (GSM8K) | 300 | .9733 | .9767 | +.0033 [-.0100, +.0167] | 703401ba |
| knowledge (MMLU) | 400 | .8250 | .8325 | +.0075 [-.0150, +.0300] | bab65c4f |
| instructions (IFEval) | 446 | .8991 | .8991 | .0000 [-.0157, +.0157] | 763787b9 |
| tools (BFCL: 120 simple, 80 multiple, 60 irrelevance) | 260 | .7962 | .8346 | +.0385 [+.0154, +.0654] | 3e4c2f06 |
| pooled knowledge (MMLU 400 + 1,500) | 1,900 | .8084 | .8147 | +.0063 [-.0037, +.0163] | ext b6b35a55 |

Verdict: PASS. Dean s499 reproduced every interval from the rows (COORD Results 13:44Z). HF guard/ @1a212d32,
guard-summary.json c594b03c9bce6fa2. Seconds per side (base / adapter): math 544 / 556, knowledge 42 / 9, instructions
1,517 / 1,521, tools 247 / 268, ext 175 / 137.

### 6b. Regression guard on v2 (Pope 08:15Z Dec 11 order; Dean s566 OK'd the chain)

The same guard.sh / guard_gemma.py at commit 696dbebd, same items and rule, adapter v2/train/checkpoint-3000 (sha256
35d63ee6, all 230 tensors checked live against the file), base re-read in the same job on one H200, 08:08:35-09:17:50Z.

| Area | n | Base | Adapter v2 | Difference [95%] | Items (id sha) |
|---|---|---|---|---|---|
| math (GSM8K) | 300 | .9733 | .9800 | +.0067 [-.0067, +.0200] | 703401ba |
| knowledge (MMLU) | 400 | .8250 | .8275 | +.0025 [-.0175, +.0250] | bab65c4f |
| instructions (IFEval) | 446 | .8946 | .9036 | +.0090 [-.0067, +.0269] | 763787b9 |
| tools (BFCL: 120 simple, 80 multiple, 60 irrelevance) | 260 | .8000 | .8231 | +.0231 [.0000, +.0462] | 3e4c2f06 |
| pooled knowledge (MMLU 400 + 1,500) | 1,900 | .8084 | .8084 | .0000 [-.0105, +.0100] | ext b6b35a55 |

Four places, rounded as guard.py prints them; the exact fractions are in guard-summary.json.
Verdict: PASS (guard-summary.json rule "PASS"; no area's interval, and not pooled knowledge's, wholly below 0). HF
tornado-runs v2/guard @81ee46f6, guard-summary.json cfc45392f9456164. Seconds per side (base / adapter): math 474 / 451,
knowledge 35 / 16, instructions 1,218 / 1,212, tools 194 / 200, ext 139 / 138. The base's math, knowledge and ext rows
give the same accuracy as v1's H100 guard; instructions (.8946 against .8991) and tools (.8000 against .7962) differ
on this GPU type, which is why each guard pairs its adapter with a base read on its own GPU.

## 7. Compute and image

- Training, read and guard: one H100 80GB sandbox (Daytona), 09:27:35Z to 13:38:34Z, about 4.2 GPU-hours of the entry's
  8 (Pope 09:20Z). The H200 base eval before it ran 07:37Z to 08:49:35Z (sft s428).
- Image: halo:blackwell-1.3.0 for every run (torch 2.11.0+cu130, transformers 5.24.1, peft 0.22.0). Dan's posted command
  named the hopper image; on Hopper the blackwell image carries FA2 and no FA3. eval.py requests no attention backend, so
  both reads use transformers' default; training used sdpa (recipe).
- eval.py's own progress lines did not reach its log, so rates come from row counts: about 15 samples/s on both GPUs.

## 8. What is NOT claimed

- One training seed (0): no seed-to-seed spread was measured, and `repeats: 3` in the manifest counts reads of the same adapter.
- Only the training prompt form was read with the adapter; the generation form was read on the base only (.6393).
- No detector was run here beside the model: the CNN comparison in 4a uses the paper's published CSI.
- Ranking (AUC) is the pre-registered claim. The CSI in 4a was computed afterwards from the same rows; no calibration
  of `p_tornado` is claimed, and the tuned CSI is below the paper's CNN.
- The tools gain (+.0385) is a guard reading, not a goal of the training, and is not claimed as a skill.
- No claim beyond TorNet's test split and its renderer (one radar view, last frame, lowest sweep).

## 9. Open for the user

- Publish the adapter (private HF tech-cosmos-halo/tornado-gemma-v2 @a4294e90, apache-2.0 card) and the rows (private HF dataset
  tech-cosmos-halo/tornado-gemma-sft @dd062c95, cc-by-4.0 card); the manifest already points at both.
- title, description, notes, limitations: DRAFTS in the manifest (Dec 11), marked for Dan's and the user's review.
  builds_on filled from the sources in 4b. Still open: writeup, post, team lead, fork branch, final_review.
- `run.command` reads the full test twice (about 70 min on the H100), over the few minutes the rerun budget asks for.
