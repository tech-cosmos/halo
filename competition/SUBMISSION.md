# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): none, post-training track
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: TODO(user)
- Branch of the public fork that holds the final code: TODO(user)

## What changed and why

A LoRA adapter on Gemma 4 26B-A4B was trained with Halo's own SFT script to say whether a storm on a weather-radar
picture holds a tornado. Each training row is one TorNet sample from the TRAIN partition, rendered as a picture with a fixed prompt,
and the answer is `{"tornado": true|false}`. The run trains a LoRA adapter on the language model's attention
projections, one epoch, one GPU, seed 0, with the recipe in `competition/tornado/sft-lora.yaml`.

Nothing under `halo/` changed. The work is new files under `competition/tornado/`: the row draw and render, the
recipe, the eval and its scoring, a regression guard and tests. The base model ranks tornado storms only a little better than chance,
and the adapter is scored by the model's probability of `true`, so the result is a ranking of every test sample.

## Result

ROC AUC of the probability of `true`, training prompt form, of tornado samples against every other sample, on the full TorNet test
split of 31,467 samples, read once after training: 0.62558 for the base model, 0.83916 with the adapter. Gain +0.21358,
95% interval +0.19303 to +0.23428, from a paired bootstrap over storm episodes with seed 0. One H100 80GB, base and adapter
read in the same job, batch 16, adapter `train/checkpoint-750`: the last checkpoint, not one chosen on a score. This adapter is frozen as v1 and stays
the entry unless a v2 beats it on the same read.

| Point | Base | Adapter |
|---|---|---|
| all samples, ROC AUC, the headline | 0.62558 | 0.83916 |
| tornado vs warned storms, ROC AUC | 0.58189 | 0.728 |
| tornado vs random storms, ROC AUC | 0.65049 | 0.90254 |
| all samples, PR AUC | 0.12952 | 0.35024 |
| tornado vs warned storms, PR AUC | 0.229 | 0.39247 |
| tornado vs random storms, PR AUC | 0.21403 | 0.65561 |
| all samples, ROC AUC, base read on an H200, adapter on the H100 | 0.62558 | 0.83916 |
| validation slice: 200 held-out train-partition samples, never selected on | 0.64842 | 0.79693 |
| all samples, CSI, threshold picked on each side's validation rows, computed after the read | 0.0737 | 0.2185 |

The pass rule was written down before the read: the interval's lower bound above 0. The training data holds no test
storm episode. The read is deterministic up to 0.0012 per sample across GPU types: the base read on the H100 and on an
H200 differ by at most 0.00117 per sample and give the same AUC.

Yardstick: the TorNet paper's CNN (its Table 2, not rerun here) reads ROC AUC 0.8742 for all samples, 0.7928 for
warned storms and 0.9206 for random ones; the adapter reads 0.83916, 0.72801 and 0.90254. CSI was computed after the
read from the same rows, with each side's threshold picked by max CSI on its own 200 validation rows: 0.2185 (95%
interval 0.1837 to 0.2576) with the adapter, 0.0737 for the base and 0.338 for the CNN.

## How to reproduce

```bash
# run.command in submission.yaml: downloads the adapter, reads the base and the adapter, prints the comparison
python competition/tornado/eval.py --prompt-form training --out <dir> [--adapter <adapter directory>]
```

One GPU. On the H100 the full command takes about 70 minutes: it reads the whole test split twice. Training is
`finetune.command` in submission.yaml: draw, render, then `scripts/training/sft.py`.

## What it builds on

The base model google/gemma-4-26B-A4B-it and TorNet: M. S. Veillette, J. M. Kurdzo, P. M. Stepanian, J. Y. N. Cho,
S. Samsi and J. McDonald, "A Benchmark Dataset for Tornado Detection and Prediction using Full-Resolution Polarimetric
Weather Radar Data", MIT Lincoln Laboratory, <https://doi.org/10.1175/AIES-D-24-0006.1>. The data's Zenodo record
(<https://doi.org/10.5281/zenodo.12636522>) carries Creative Commons Attribution 4.0 International; the code at
<https://github.com/mit-ll/tornet> is under the MIT license. The rows were read from the parquet mirror HF
jakeryderv/tornet at a48b6534, which changes the container format only.

## Limits

- Below the TorNet paper's CNN: on CSI (0.2185 against 0.338) and on ROC AUC (0.83916 against 0.8742).
- One training seed and one read a side; no spread across seeds was measured.
- Only the training prompt form was read with the adapter.
- The claim is ranking (AUC). No calibration of the probability is claimed, and the model was not compared with a
  radar detector run on the same samples.
- Nothing is claimed beyond TorNet's test split and its renderer: one radar view, the last frame, the lowest sweep.
- The adapter and the training rows are on private HuggingFace repositories until the user publishes them.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
