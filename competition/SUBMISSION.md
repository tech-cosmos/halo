# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @tech-cosmos
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Qwen3-4B-Instruct-2507 learns to write an SVG drawing from a plain-language layout spec (shapes, colours, counts,
positions, sizes and relations on a given canvas). A seeded procedural generator (`competition/svg/generator.py`)
draws each spec with machine-readable constraints and one gold SVG. A pure-Python verifier (`verifier.py`) parses the
answer's SVG subset and checks every constraint, so the score needs no judge model. The recipe is one SFT run of
Halo's `scripts/training/sft.py`: a rank-32 LoRA on gold answers to specs of six trained families on nine canvas
sizes (`examples/sft/qwen3/qwen3-4b-svg-warmup-lora.yaml`, driven by `rounds.py`). Two families (symmetry, grid)
and one canvas size (250x400) never appear in training, so the eval can show what carries over.

Reinforcement learning on top of the SFT adapter was tried three ways and none met its mark, so it is not in the
recipe: offline GRPO in rounds, twice (`rounds.py` without `--rounds 0`), then on-policy micro-rounds (branch
`sft/svg-lane` at ffcd1d5e, not in this tree): 100 updates from the seed-0 adapter, each on 16 kept groups of 8
samples at temperature 1, LR 2e-5, KL 0.02 to the hub base. On dev set 3, trained families on seen canvases, greedy
pass went 0.848 -> 0.872 (+0.024, 95% interval -0.040 to +0.080) and one sample at temperature 1 0.744 -> 0.784
(+0.040, -0.040 to +0.136); the marks were +0.04 and +0.06 with the interval above 0.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Pass rate over all eight families (the share of specs whose SVG passes every constraint, what `eval.py` prints
first), eval sets 7, 8 and 9, 600 specs, greedy decoding, scored once after the recipe was fixed, one RTX 6000 PRO:
**0.152** for the base model, **0.670** for the mean of the three adapters (seeds 0, 1, 2: 0.675, 0.655, 0.680).
Over all eight families the gain is +0.5183 (95% interval +0.4750 to +0.5617; mean of the three seeds minus the base,
bootstrap over the 600 specs, paired). On the two held-out families it is -0.0800 (-0.1356 to -0.0289): the interval
is wholly below 0.

The base model was scored three times, the second and third on a sandbox created anew from the same image, and the
seed-0 adapter twice: all 600 rows came back equal each time (id, prompt, answer text and verdict, compared by hash).
The three on the trained side are three trainings, `--seed` 0, 1 and 2. Sets 0, 1 and 2 were scored the same way at the same commit, but
they were read during development, so they stand beside the headline, not in it: 0.162 for the base, 0.665 for the mean of the three
adapters (0.665, 0.668, 0.662).

| Pass rate (trained = mean of three seeds) | base, sets 7-9 | trained, sets 7-9 | base, sets 0-2 | trained, sets 0-2 |
|---|---|---|---|---|
| all eight families (600 specs a column pair) | 0.152 | 0.670 | 0.162 | 0.665 |
| trained families, seen canvases (375 / 364 specs) | 0.136 | 0.849 | 0.173 | 0.850 |
| trained families, held-out canvas 250x400 (75 / 86 specs) | 0.133 | 0.876 | 0.093 | 0.876 |
| held-out families symmetry and grid (150 / 150 specs) | 0.200 | 0.120 | 0.173 | 0.096 |

The gain is on the six trained families, on the held-out canvas too; on the two held-out families the adapters
pass less often than the base.

## How to reproduce

```bash
hf download tech-cosmos-halo/halo-svg-qwen3-4b-lora --local-dir /tmp/svg/adapters &&
for s in 7 8 9; do
  python competition/svg/eval.py --seed $s --out /tmp/svg/eval/base-$s
  for k in 0 1 2; do
    python competition/svg/eval.py --model /tmp/svg/adapters/seed$k --seed $s --out /tmp/svg/eval/seed$k-$s
  done
done
```

That loop is `run.command`. It downloads the three adapters from the checkpoint repository, in the folders
`seed0`, `seed1` and `seed2`, and scores the base model and each adapter on eval sets 7, 8 and 9. `eval.py` prints
the pass rate of each set first. The headline baseline is the base model's mean over the three sets, and the value
is the mean over the three sets and the three adapters. The adapters are in
[tech-cosmos-halo/halo-svg-qwen3-4b-lora](https://huggingface.co/tech-cosmos-halo/halo-svg-qwen3-4b-lora) and the training
data in [tech-cosmos-halo/halo-svg-qwen3-4b-data](https://huggingface.co/datasets/tech-cosmos-halo/halo-svg-qwen3-4b-data).
Both are private until the final submission, so until then `hf download` needs a token that can read them.

Train (one GPU; seeds 0, 1 and 2 differ only in `--seed`), score a model on one eval set, and rebuild the training
dataset with its overlap check against every eval and dev set:

```bash
python competition/svg/rounds.py --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
python competition/svg/eval.py --model <hub id or adapter directory> --seed <N>
python competition/svg/build_dataset.py --publish <empty dir> --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
```

The eval specs are generated on the fly: `eval_specs(N, 25)` gives 25 specs for each of the eight families per
seed. Decoding is greedy. The seed-0 adapter was trained at commit d86cd79c on a training file this tree's
`rounds.py` writes byte for byte; seeds 1 and 2 were trained at fa61ccfb.

With `VLLM_SERVER_URL` set, `eval.py` takes its answers from that vLLM server instead of loading the model
(`--served-name` names a LoRA module; without the variable nothing changes). Every reported number was generated
in the image, not through a server. The server path was run once, on vLLM 0.32.0 installed in its own venv on the
same card:

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --dtype bfloat16 \
    --max-model-len 4096 --enable-lora --max-lora-rank 32 --lora-modules svg=<adapter directory> \
    --gpu-memory-utilization 0.85 --port 8011
VLLM_SERVER_URL=http://127.0.0.1:8011 python competition/svg/eval.py --seed <N>                                           # base
VLLM_SERVER_URL=http://127.0.0.1:8011 python competition/svg/eval.py --model <adapter directory> --served-name svg --seed <N>
```

On sets 0, 1 and 2 (600 specs) against the in-image scoring of the same sets, row by row: the base model passes
0.157 through vLLM and 0.162 in the image (-0.005, 95% interval -0.013 to +0.002; 475 of 600 rows equal by the same
hash, 5 verdicts differ); the seed-0 adapter 0.672 and 0.665 (+0.007, -0.008 to +0.022; 436 rows equal, 20 verdicts
differ, 12 of them to a pass).

On the final sets 7, 8 and 9, with the same launch line and card: the base model passes 0.157 through vLLM and
0.152 in the image (+0.005, -0.003 to +0.013; 439 of 600 answers equal, 7 verdicts differ); the seed-0 adapter
0.678 and 0.675 (+0.003, -0.013 to +0.020; 443 answers equal, 26 verdicts differ). Seeds 1 and 2 were not run
through vLLM.

One GPU. Every reported number was measured on an RTX 6000 PRO. How long `run.command` takes from an empty
cache was not measured, so `run.minutes` is empty.

A teammate reran `run.command` as written, from a fresh clone and a cold cache, on one H100 80GB in the
halo:hopper-1.3.0 image: base 0.1467, seeds 0.6767, 0.6483 and 0.6783 (mean 0.6678), held-out families 52 of 450,
in 39.4 minutes there.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- On the two held-out families the trained adapters pass less often than the base model: the training teaches the
  six trained families and does not carry to the unseen mirror and lattice relations. On sets 7-9 that change is
  -0.0800 (95% interval -0.1356 to -0.0289), wholly below 0.
- The eval is our own generator and verifier and measures this task only. A separate check
  on math, knowledge, instruction following and tool calls looked for regressions against the base.
- Eval sets 0, 1 and 2 were scored during development, dev set 3 chose between recipes, and sets 7, 8 and 9 were
  scored once, after the recipe was fixed.
- Eval set 4 was scored once in development, on the seed-0 adapter and the 600-step reference. It was not on the
  never-train list, so three of its 200 specs (count family) are also in seed 0's training rows under another
  wording; seeds 1 and 2 hold none. Set 4 is not a reported set.
- The verifier reads a colour as the nearest palette colour within an RGB distance of 130, so some wrong named
  colours pass: lime as green, maroon as brown, silver and light gray as pink. That decides no reported pass: in
  the 6,000 kept answers of the final scoring every fill is a palette name or white. It is too strict in one case: a
  shape on or inside a shape of the same colour is graded by document order. Of the 319 gold answers of eval sets
  0 and 5 whose picture stays the same when the whole document is reordered, 8 fail after the reorder.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
