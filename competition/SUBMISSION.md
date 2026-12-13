# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): none, post-training track
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: TODO(user)

## What changed and why

A LoRA adapter on Gemma 4 26B-A4B was trained with Halo's own SFT script to say whether a storm on a weather-radar
picture holds a tornado. Each training row is one TorNet sample from the TRAIN partition, rendered as a picture with a fixed prompt,
and the answer is `{"tornado": true|false}`. The run trains a LoRA adapter on the language model's attention
projections on 96,000 rows (every tornado sample of the train pool, 11,348, and warned and random storms in
the pool's ratio), one epoch, one GPU, seed 0, with the recipe in `competition/tornado/sft-lora.yaml`.

Nothing under `halo/` changed. The work is new files under `competition/tornado/`: the row draw and render, the
recipe, the eval and its scoring, a regression guard and tests. The base model ranks tornado storms only a little better than chance,
and the adapter is scored by the model's probability of `true`, so the result is a ranking of every test sample.

## Result

v2 is the entry: it beat v1 by the rule below and its regression guard passed. v1, the earlier frozen adapter, stays in
the table as the result v2 replaced.

ROC AUC of the probability of `true`, training prompt form, of tornado samples against every other sample, on the full TorNet test
split of 31,467 samples: 0.62558 for the base model, 0.86668 with the v2 adapter. Gain +0.24110, 95% interval +0.22085
to +0.26050, from a paired bootstrap over storm episodes with seed 0; base and adapter were each read on an H200, in
separate jobs. Adapter `v2/train/checkpoint-3000` (HuggingFace `tech-cosmos-halo/tornado-gemma-v2` at `a4294e90`): the last checkpoint, not one chosen on a score.
AUC and CSI figures on this page are truncated, never rounded up: +0.02751 stands for +0.027517, and an upper bound
may read one unit of the last place low. The exception is the base column of the table's first six rows (the H200 base read), rounded half-up at 5 places. The guard's figures are four places as the guard prints them.

v2 replaced the first adapter, v1, by a rule written down before any v2 row was trained or read: on the same H200 read,
v2 minus v1 all-samples ROC AUC with its interval's lower bound above 0. It gave +0.02751, 95% interval +0.02114 to
+0.03465. v2 was planned after v1's test result was known. The two differ in more than the row count. v1 trained on
24,000 rows for 750 steps with 33% tornado rows. v2 trained on 96,000 rows for 3,000 steps with 11.8%. Each had one training
seed. So the result says the v2 recipe and checkpoint beat v1's; it does not say that more data alone helps.

| Point | Base | Adapter v2 |
|---|---|---|
| all samples, ROC AUC, the headline | 0.62558 | 0.86668 |
| tornado vs warned storms, ROC AUC | 0.58188 | 0.75964 |
| tornado vs random storms, ROC AUC | 0.65049 | 0.92770 |
| all samples, PR AUC | 0.12949 | 0.40965 |
| tornado vs warned storms, PR AUC | 0.22895 | 0.44683 |
| tornado vs random storms, PR AUC | 0.21403 | 0.71695 |
| all samples, ROC AUC, adapter v1 (baseline column) against v2, same H200 read | 0.83916 | 0.86668 |
| validation slice: 200 held-out train-partition samples, never selected on | 0.64842 | 0.80108 |
| all samples, CSI, threshold picked on each side's validation rows, computed after the read | 0.0737 | 0.2584 |

The training data holds no test storm episode. Dropping the 2,600 test scans whose radar site has a v2 training scan
within 24 hours leaves v2 minus v1 at +0.02751 (95% interval +0.02065 to +0.03460). The read is deterministic up to
0.0012 per sample across GPU types: the base read on an H100 and on an H200 differ by at most 0.00117 per sample and give
the same AUC.

Yardstick: the TorNet paper's CNN (its Table 2, not rerun here) reads ROC AUC 0.8742 for all samples, 0.7928 for
warned storms and 0.9206 for random ones; v2 reads 0.86668, 0.75964 and 0.92770. The CNN's 0.8742 lies inside v2's
interval, 0.84494 to 0.88503, and the inputs differ: one rendered picture of one radar view against the CNN's full radar
tensors. So neither parity nor a win over the CNN is claimed. CSI was computed after the read from the same rows. Each
side's threshold was picked by max CSI on its own 200 validation rows: 0.2584 (95% interval 0.2154 to 0.3023) with v2,
0.0737 for the base and 0.338 for the CNN.

Regression guard, base against adapter v2 on one H200, paired 95% intervals: math (GSM8K, 300) +0.0067 [-0.0067,
+0.0200], knowledge (MMLU, 400) +0.0025 [-0.0175, +0.0250], instructions (IFEval, 446) +0.0090 [-0.0067, +0.0269],
tools (BFCL, 260) +0.0231 [0.0000, +0.0462], pooled knowledge (1,900) 0.0000 [-0.0105, +0.0100]. The rule fails the
adapter if any interval lies wholly below 0; none does, so the guard passes.

## How to reproduce

```bash
# run.command in submission.yaml: downloads the adapter, reads the base and the adapter, prints the comparison
python competition/tornado/eval.py --prompt-form training --out <dir> [--adapter <adapter directory>]
```

One GPU. On the H200 the full command takes about 69 minutes: it reads the whole test split twice. Training is
`finetune.command` in submission.yaml: draw, render, then `scripts/training/sft.py`.

## What it builds on

The base model google/gemma-4-26B-A4B-it and TorNet: M. S. Veillette, J. M. Kurdzo, P. M. Stepanian, J. Y. N. Cho,
S. Samsi and J. McDonald, "A Benchmark Dataset for Tornado Detection and Prediction using Full-Resolution Polarimetric
Weather Radar Data", MIT Lincoln Laboratory, <https://doi.org/10.1175/AIES-D-24-0006.1>. The data's Zenodo record
(<https://doi.org/10.5281/zenodo.12636522>) carries Creative Commons Attribution 4.0 International; the code at
<https://github.com/mit-ll/tornet> is under the MIT license. The rows were read from the parquet mirror HF
jakeryderv/tornet at a48b6534, which changes the container format only.

## Limits

- Below the TorNet paper's CNN on CSI (0.2584 against 0.338) and on warned storms (ROC AUC 0.75964 against 0.7928).
  On all samples the CNN's 0.8742 lies inside v2's interval: no parity and no win is claimed.
- One training seed per recipe: the spread across training seeds is untested. The repeats, three reads each
  of base and v2, re-read the same adapters and gave identical values each side; they do not retrain.
- Only the training prompt form was read with the adapter.
- The claim is ranking (AUC). No calibration of the probability is claimed, and the model was not compared with a
  radar detector run on the same samples.
- Nothing is claimed beyond TorNet's test split and its renderer: one radar view, the last frame, the lowest sweep.
- The adapter (`tech-cosmos-halo/tornado-gemma-v2`) and the training rows (`tech-cosmos-halo/tornado-gemma-sft`, v2's under `v2/`) are on private HuggingFace
  repositories until the user publishes them.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
- Rules read and accepted by: @rrrozhd, 2026-12-11
