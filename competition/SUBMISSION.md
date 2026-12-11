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

The warm-up also holds anchor rows: the base model's own greedy replies to general prompts (tool calls, short
answers, chat and math; `anchors.py`), 4,353 rows, 10.2% of the warm-up's 42,753. Without them the adapters fell
below the base on the held-out families. The anchor rows, the eval sets, the pass rule and the list of eval specs
near a training spec were registered before any read (`competition/svg/PREREG-anchors.md`).

Reinforcement learning on top of the SFT adapter was tried three ways and none met its mark, so it is not in the
recipe: offline GRPO in rounds, twice (`rounds.py` without `--rounds 0`), then on-policy micro-rounds (code at
commit ffcd1d5e, not in this tree): 100 updates from the seed-0 adapter, each on 16 kept groups of 8
samples at temperature 1, LR 2e-5, KL 0.02 to the hub base. On dev set 3, trained families on seen canvases, greedy
pass went 0.848 -> 0.872 (+0.024, 95% interval -0.040 to +0.080) and one sample at temperature 1 0.744 -> 0.784
(+0.040, -0.040 to +0.136); the marks were +0.04 and +0.06 with the interval above 0.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

The headline is the pass rate over all eight families: the share of specs whose SVG passes every constraint, the
number `eval.py` prints first. On eval sets 70, 71 and 72, read once after the three adapters existed, greedy, on one
H200, the base model passes **0.199** and the three adapters **0.750** on average (seeds 0, 1, 2: 0.745, 0.749,
0.757). The headline counts the 593 specs that are not near any training spec. The other 7 are 4 count and 3
relative specs; on all 600 the numbers are 0.205 and 0.752.

The gain over the base is +0.5514, with a 95% interval of +0.5098 to +0.5964 (paired bootstrap over the 593 specs,
seed mean minus base). The earlier adapters, trained without anchor rows, were read in the same queue, and the anchor
adapters beat them by +0.0877 (+0.0663 to +0.1085). On the two held-out families the anchor adapters pass about as
often as the base, +0.0244 (-0.0400 to +0.0933). The earlier adapters fell there: -0.1311 (-0.1956 to -0.0667).

| Pass rate, sets 70-72, one H200 (adapters = mean of three seeds) | base | earlier adapters | anchor adapters |
|---|---|---|---|
| all eight families (593 specs) | 0.199 | 0.663 | 0.750 |
| trained families, seen canvases (378 specs) | 0.209 | 0.864 | 0.925 |
| trained families, held-out canvas 250x400 (72 specs) | 0.194 | 0.866 | 0.940 |
| held-out families symmetry and grid (150 specs) | 0.200 | 0.069 | 0.224 |

Each anchor adapter also took a check on general skills against the base on the same items: GSM8K 300, MMLU 400,
IFEval 446 and BFCL 300, paired 95%. No interval lies wholly below 0, and the smallest difference is +0.004.

The earlier adapters were scored on sets 7, 8 and 9 once their recipe was fixed, on one RTX 6000 PRO. The base
passed 0.152 and the adapters 0.670 on average (0.675, 0.655, 0.680), a gain of +0.5183 (+0.4750 to +0.5617), and
the held-out families fell by 0.0800 (-0.1356 to -0.0289). Adding the anchor rows changed the recipe after that read, so the headline
moved to sets no model had seen. Sets 0, 1 and 2 were read during development: 0.162 and 0.665.

| Earlier adapters, one RTX 6000 PRO | base, sets 7-9 | adapters, sets 7-9 | base, sets 0-2 | adapters, sets 0-2 |
|---|---|---|---|---|
| all eight families (600 specs a column pair) | 0.152 | 0.670 | 0.162 | 0.665 |
| trained families, seen canvases (375 / 364 specs) | 0.136 | 0.849 | 0.173 | 0.850 |
| trained families, held-out canvas 250x400 (75 / 86 specs) | 0.133 | 0.876 | 0.093 | 0.876 |
| held-out families symmetry and grid (150 / 150 specs) | 0.200 | 0.120 | 0.173 | 0.096 |

## How to reproduce

```bash
hf download tech-cosmos-halo/halo-svg-qwen3-4b-runs --include 'train/anchor-s*/adapter_*' --local-dir /tmp/svg/runs &&
for s in 70 71 72; do
  python competition/svg/eval.py --seed $s --out /tmp/svg/eval/base-$s
  for k in 0 1 2; do
    python competition/svg/eval.py --model /tmp/svg/runs/train/anchor-s$k --seed $s --out /tmp/svg/eval/anchor$k-$s
  done
done
```

That loop is `run.command`. It downloads the three anchor adapters from the runs repository, in the folders
`train/anchor-s0`, `-s1` and `-s2`, and scores the base model and each adapter on eval sets 70, 71 and 72.
`eval.py` prints the pass rate of each set first. It scores all 600 specs, so it gives the all-600 numbers (0.205 and
0.752); the headline drops the 7 specs listed in `competition/svg/overlap-70-72.jsonl`. The runs repository
[tech-cosmos-halo/halo-svg-qwen3-4b-runs](https://huggingface.co/tech-cosmos-halo/halo-svg-qwen3-4b-runs) also holds
the anchor rows, every read and every guard; the earlier adapters are in
[tech-cosmos-halo/halo-svg-qwen3-4b-lora](https://huggingface.co/tech-cosmos-halo/halo-svg-qwen3-4b-lora) and the SVG
training data in [tech-cosmos-halo/halo-svg-qwen3-4b-data](https://huggingface.co/datasets/tech-cosmos-halo/halo-svg-qwen3-4b-data).
All three are private until the final submission, so until then `hf download` needs a token that can read them.

Build the anchor rows (once, on the GPU), train (one GPU; seeds 0, 1 and 2 differ only in `--seed`), score a model
on one eval set, and rebuild the SVG training dataset with its overlap check against every eval and dev set:

```bash
python competition/svg/anchors.py --out <anchor dir> --seed 0
python competition/svg/rounds.py --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets --anchors <anchor dir>/anchors.jsonl
python competition/svg/eval.py --model <hub id or adapter directory> --seed <N>
python competition/svg/build_dataset.py --publish <empty dir> --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
```

The eval specs are generated on the fly: `eval_specs(N, 25)` gives 25 specs for each of the eight families per
seed. Decoding is greedy. The anchor adapters were trained at 834f7f8c; each run checked that its SVG rows hash to the
earlier recipe's (the earlier seed-0 adapter was trained at d86cd79c, seeds 1 and 2 at fa61ccfb).

With `VLLM_SERVER_URL` set, `eval.py` takes its answers from that vLLM server instead of loading the model
(`--served-name` names a LoRA module; without the variable nothing changes). Every reported number was generated
in the image, not through a server. The server path was run once, on the earlier adapters, on vLLM 0.32.0 installed in its own venv on the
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

One GPU. The headline was measured on an H200, the earlier results on an RTX 6000 PRO. How long `run.command` takes from an empty
cache was not measured, so `run.minutes` is empty.

A teammate reran the earlier `run.command` (sets 7-9, earlier adapters) as written, from a fresh clone and a cold cache, on one H100 80GB in the
halo:hopper-1.3.0 image: base 0.1467, seeds 0.6767, 0.6483 and 0.6783 (mean 0.6678), held-out families 52 of 450,
in 39.4 minutes there.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- On the two held-out families the anchor adapters pass about as often as the base (+0.0244, 95% interval -0.0400
  to +0.0933): the training does not carry to the unseen mirror and lattice relations. Without the anchor rows the
  adapters fell there (sets 70-72: -0.1311, -0.1956 to -0.0667).
- The headline moved from sets 7-9 on an RTX 6000 PRO to sets 70-72 on an H200: the anchor rows changed the recipe
  after sets 7-9 had been read. The base model was scored once on sets 70-72.
- The eval is our own generator and verifier and measures this task only. A separate check
  on math, knowledge, instruction following and tool calls looked for regressions against the base.
- Eval sets 0, 1 and 2 were scored during development, dev set 3 chose between recipes, sets 7, 8 and 9 were
  scored once, after the earlier recipe was fixed, and sets 70, 71 and 72 once, after the anchor adapters existed.
- Eval set 4 was scored once in development, on the seed-0 adapter and the 600-step reference. It was not on the
  never-train list, so three of its 200 specs (count family) are also in seed 0's training rows under another
  wording; seeds 1 and 2 hold none. Set 4 is not a reported set.
- The verifier reads a colour as the nearest palette colour within an RGB distance of 130, so some wrong named
  colours pass: lime as green, maroon as brown, silver and light gray as pink. That decides no reported pass: in
  the 6,000 kept answers of the earlier final scoring every fill is a palette name or white. It is too strict in one case: a
  shape on or inside a shape of the same colour is graded by document order. Of the 319 gold answers of eval sets
  0 and 5 whose picture stays the same when the whole document is reordered, 8 fail after the reorder.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
