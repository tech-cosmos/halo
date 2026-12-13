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

The score is the pass rate over all eight families: the share of specs whose SVG passes every constraint, the
number `eval.py` prints first. The claim is the paired gain of the anchor recipe over the earlier recipe, both read
in one queue on eval sets 70, 71 and 72, once, after the three anchor adapters existed, greedy, on one H200. The
anchor adapters pass **0.750** on average (seeds 0, 1, 2: 0.745, 0.749, 0.757) and the earlier adapters, trained
without anchor rows, **0.663**: **+0.088**, 95% interval +0.066 to +0.108 (paired bootstrap over the specs, mean of
three seeds a side).
The two sides also trained on different cards. The anchor adapters trained on the H200, where the gradient norm passed the clip of 1.0 on 0.3 to 0.4% of the 2,400 steps. The earlier adapters trained on the RTX 6000 PRO, where it passed on 36%, 62% and 54%. So the +0.088 changes the recipe and the training card together, and we have not separated the two effects.

The base model passes 0.199, and the anchor adapters beat it by +0.551 (+0.510 to +0.596).
These numbers count the 593 specs that are not near any training spec; the other 7 (4 count, 3 relative) were listed
before the read. On all 600 specs: anchor 0.752, earlier 0.666, base 0.205, a gain of +0.086 (+0.066 to +0.108).

Registered rule 2 asks only that the anchor adapters' interval against the base on the two held-out families not
lie wholly below 0, and it does not: +0.024 (-0.040 to +0.093). The interval shows no gain, and the result splits by family. Symmetry falls
below the base on all three anchor seeds (0.164 against 0.200; 0.160, 0.173, 0.160) and grid rises (0.284 against
0.200; 0.253, 0.253, 0.347). The earlier adapters fell on both: -0.131 (-0.196 to -0.067).

| Pass rate, sets 70-72, one H200 (adapters = mean of three seeds) | base | earlier adapters | anchor adapters |
|---|---|---|---|
| all eight families (593 specs) | 0.199 | 0.663 | 0.750 |
| trained families, seen canvases (378 specs) | 0.209 | 0.864 | 0.925 |
| trained families, held-out canvas 250x400 (72 specs) | 0.194 | 0.866 | 0.940 |
| held-out families symmetry and grid (150 specs) | 0.200 | 0.069 | 0.224 |
| held-out family symmetry (75 specs) | 0.200 | 0.076 | 0.164 |
| held-out family grid (75 specs) | 0.200 | 0.062 | 0.284 |

Each anchor adapter also took a check on general skills against the base on the same items (`general_check.py`,
adapter minus base, paired 95%). No interval lies wholly below 0:

| Guard, adapter minus base | GSM8K (300) | MMLU (400) | IFEval (446) | BFCL (300) |
|---|---|---|---|---|
| anchor seed 0 | +0.010 (-0.007, +0.027) | +0.010 (-0.007, +0.028) | +0.013 (-0.007, +0.036) | +0.013 (+0.003, +0.027) |
| anchor seed 1 | +0.010 (-0.007, +0.027) | +0.020 (+0.007, +0.035) | +0.007 (-0.016, +0.031) | +0.007 (-0.010, +0.023) |
| anchor seed 2 | +0.013 (-0.007, +0.033) | +0.018 (+0.003, +0.035) | +0.004 (-0.016, +0.025) | +0.010 (-0.003, +0.027) |

The earlier adapters were scored on sets 7, 8 and 9 once their recipe was fixed, on one RTX 6000 PRO. The base
passed 0.152 and the adapters 0.670 on average (0.675, 0.655, 0.680), a gain of +0.5183 (+0.4750 to +0.5617), and
the held-out families fell by 0.0800 (-0.1356 to -0.0289). Adding the anchor rows changed the recipe after that read, so the reported
sets moved to sets no model had seen. 0.670 on sets 7-9 and 0.750 on sets 70-72 come from different sets and GPUs
and are not a gain; the paired +0.088 above is. Sets 0, 1 and 2 were read during development: 0.162 and 0.665.

| Earlier adapters, one RTX 6000 PRO | base, sets 7-9 | adapters, sets 7-9 | base, sets 0-2 | adapters, sets 0-2 |
|---|---|---|---|---|
| all eight families (600 specs a column pair) | 0.152 | 0.670 | 0.162 | 0.665 |
| trained families, seen canvases (375 / 364 specs) | 0.136 | 0.849 | 0.173 | 0.850 |
| trained families, held-out canvas 250x400 (75 / 86 specs) | 0.133 | 0.876 | 0.093 | 0.876 |
| held-out families symmetry and grid (150 / 150 specs) | 0.200 | 0.120 | 0.173 | 0.096 |

## How to reproduce

```bash
hf download tech-cosmos-halo/halo-svg-qwen3-4b-runs --revision d2d80f4178d1614e255492213831e6597bd41faf --include 'train/anchor-s*/adapter_*' --local-dir /tmp/svg/runs &&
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

Fetch the anchor rows and check their hash, train (one GPU; seeds 0, 1 and 2 differ only in `--seed`), score a model
on one eval set, and rebuild the SVG training dataset with its overlap check against every eval and dev set:

```bash
hf download tech-cosmos-halo/halo-svg-qwen3-4b-runs anchors/anchors.jsonl --revision d2d80f4178d1614e255492213831e6597bd41faf --local-dir <runs dir>
echo "697b14cf60aed3e8812f99191cd069ba0fac655d990469126106192a7500a919  <runs dir>/anchors/anchors.jsonl" | sha256sum -c
python competition/svg/rounds.py --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets --anchors <runs dir>/anchors/anchors.jsonl
python competition/svg/eval.py --model <hub id or adapter directory> --seed <N>
python competition/svg/build_dataset.py --publish <empty dir> --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
```

The eval specs are generated on the fly: `eval_specs(N, 25)` gives 25 specs for each of the eight families per
seed. Decoding is greedy. The anchor rows are the file `anchors.py --out <dir> --seed 0` wrote once on the H200
before training. We ship that file instead of a regeneration step because greedy generation is not bit-reproducible
across GPU types. The anchor adapters were trained at 834f7f8c; each run checked that its SVG rows hash to the
earlier recipe's (the earlier seed-0 adapter was trained at d86cd79c, seeds 1 and 2 at fa61ccfb).

`competition/svg/anchor-run/` holds the anchor run as it ran: the queue on the GPU host (`s521-q-anchors.sh`,
sha256 a409204c, with its 5-hour budget line), the overlap list builder (`s521-overlap70.py`, 0954e85c; run it with
`PYTHONPATH=competition/svg`), the registered rule (`s521-rule.py`, 0e5b2964) and the rule's output on the reads
(`s544-rule.out`, e7eff065).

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

One GPU. The headline was measured on an H200, the earlier results on an RTX 6000 PRO. `run.command` took 1,495.7 seconds
from a fresh clone on one H200 node with 24 CPUs, so `run.minutes` is 25. The base model was already in the HF cache and
the runs repository was downloaded fresh. The `--revision` pin on the download was added after that timing.

A teammate reran the earlier `run.command` (sets 7-9, earlier adapters) as written, from a fresh clone and a cold cache, on one H100 80GB in the
halo:hopper-1.3.0 image: base 0.1467, seeds 0.6767, 0.6483 and 0.6783 (mean 0.6678), held-out families 52 of 450,
in 39.4 minutes there.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

The training data and the chat template reuse four published works, listed in `builds_on`. Each licence is the one
its card states at the pinned revision:

- ARC train questions, [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc) at 210d026f: the
  multiple-choice anchor prompts. CC BY-SA 4.0.
- Dolly 15k requests, [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
  at bdd27f4d: the request anchor prompts. CC BY-SA 3.0.
- GSM8K train problems, [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) at 740312ad: the worked
  arithmetic anchor prompts. MIT.
- The chat template of [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer_config.json)
  at cdbee75f, in its `tokenizer_config.json`, used unedited. Apache 2.0.

## Limits

- On the two held-out families the anchor adapters' interval against the base is not wholly below 0 (+0.024, 95%
  interval -0.040 to +0.093), which is all registered rule 2 asks; it shows no gain there. Symmetry falls below the
  base on all three anchor seeds (0.164 against 0.200) while grid rises (0.284 against 0.200). Without the anchor
  rows the adapters fell on both (sets 70-72: -0.131, -0.196 to -0.067).
- The headline moved from sets 7-9 on an RTX 6000 PRO to sets 70-72 on an H200: the anchor rows changed the recipe
  after sets 7-9 had been read. The base model was scored once on sets 70-72. The registered budget was 5
  H200-hours; it was raised to 6 before any read (commit 89b18c78), and the queue took 4.96.
- The order of events is fixed by the git commit times and the HF upload times. The time labels on our internal
  coordination board ran about 15 to 20 minutes ahead of the clock.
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
