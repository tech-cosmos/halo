# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16 (revision fb3313d2)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @tech-cosmos
- Status: recipe v2, trained on one H200 on three seeds, each passing the regression check, scored once on final
  sets 90-92 that no model of this project had read. These adapters replaced the ones filed first (recipe v2 trained
  on an RTX 6000 PRO, entry head 3bda2834), after a pre-registered comparison (`competition/svg/PREREG-H200.md`).
  Adapters and dataset are on Hugging Face, private for now; the writeup is not published yet.
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Ministral-3-8B-Instruct-2512 learns to write an SVG drawing from a plain-language layout spec (shapes, colours,
counts, positions, sizes and relations on a given canvas). A seeded procedural generator (`competition/svg/generator.py`)
draws each spec with machine-readable constraints and one gold SVG. A pure-Python verifier (`verifier.py`) parses the
answer's SVG subset and checks every constraint, so the score needs no judge model. The recipe is one SFT run of
Halo's `scripts/training/sft.py`, driven by `rounds.py`: a rank-32 LoRA on the language model's projections. It
trains on gold answers to specs of six trained families on nine canvas sizes. Anchor rows join them: the base
model's own greedy replies to general prompts (tool calls, short answer formats, chat with format constraints, worked arithmetic),
built by `anchors.py`, about 10 percent of the rows. They hold the adapter to answering off-task as the base does.
Its config is `examples/sft/ministral3/ministral3-8b-svg-warmup-lora.yaml`. Two families (symmetry, grid) and one
canvas size (250x400) never appear in training.

Generator, verifier, eval and the SVG part of the recipe are those of our ft-hf entry on Qwen3-4B-Instruct-2507,
unchanged. For this
model, `textgen.py` loads the image-text composite for text-only chats. Training, anchors and eval all render prompts with
`jinja-templates/ministral3/ministral3-fixed-date.jinja`, Mistral's hub template with one edit: the default system
prompt no longer states the day it renders, so a prompt reads the same on any day. On dev set 3 the base
model passes 0.300 with the hub template and 0.280 with the edited one; every number here uses the edited one.

Why the anchors: the first recipe (v1) trained on SVG answers only. Two of its three seeds kept the base model's
general skills, but seed 2, trained the same way, lost them off-task: no tool calls, multiple-choice answers in prose,
repeated phrases. Data of SVG answers alone puts no constraint on those replies. Recipe v2 adds the anchor rows and
changes nothing else.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

The headline is the pass rate over all eight families, what `eval.py` prints first: the share of specs whose SVG
passes every constraint. On eval sets 90, 91 and 92, greedy decoding on one H200, it is **0.2943** for the base model
and **0.8885** for the mean of the three adapters, trained with `--seed` 0, 1 and 2: 0.8813, 0.8946, 0.8896. The gain,
mean minus base, is +0.594, with a paired bootstrap 95% interval of +0.555 to +0.635. The headline reads the 598 clean
specs of the 600. The other 2 match a spec the adapters trained on, and the last table row puts them back.

| Pass rate (trained = mean of three seeds), sets 90-92 | base | trained |
|---|---|---|
| all eight families, clean (598 specs) | 0.2943 | 0.8885 |
| trained families, seen canvases (368 specs) | 0.2962 | 0.9683 |
| trained families, held-out canvas 250x400 (80 specs) | 0.4250 | 0.9542 |
| held-out families symmetry and grid (150 specs) | 0.2200 | 0.6578 |
| all eight families, all 600 specs | 0.2950 | 0.8889 |

On the held-out families the gain is +0.438, interval +0.360 to +0.516.

How we got here. We first filed the same recipe trained on an RTX 6000 PRO (adapters at revision e1b82e65, entry head
3bda2834): 0.7822 on sets 34-36 on that card. Then we found that on that card the gradient norm passed the clip of 1.0
on 54 to 66% of training steps, against under 1% on Hopper cards. A 4,800-step continuation, tried on Dec 12, failed
the regression check on seed 2 and was dropped. We then pre-registered a retrain of the filed recipe on one H200, with
its gates, and read the base, the three filed adapters and the three H200 adapters once each, in one queue on the H200,
on sets 90-92. Every gate passed, and we replaced the filed adapters. The pre-registration was written and amended
before any guard result or read. Its amended text was approved at 17:32Z, 14 minutes after training launched.

| Sets 90-92, one queue on one H200 | base | filed (RTX-trained) | H200-trained |
|---|---|---|---|
| all eight families, clean (598) | 0.2943 | 0.7832 | 0.8885 |
| all eight families, all 600 | 0.2950 | 0.7839 | 0.8889 |

H200 minus filed is +0.105 (+0.085 to +0.127), and each seed pair is +0.100 to +0.112 with its interval above 0. On the
held-out families it is +0.222 (+0.162 to +0.280), and on the held-out canvas +0.037 (+0.008 to +0.075). The two groups
also trained differently in another way: the H200 seeds ran in one piece, while the filed seeds ran in chunks resumed
from checkpoints. We claim no cause for the gap. The filed 0.7822 is a score on other specs, read on another card, and
we never compare it with a number from sets 90-92.

The regression check compares each adapter with the base on math, knowledge (MMLU), instruction following and tool
calls, on the H200. A seed fails when any area's 95% interval lies wholly below 0. No seed fails. That means the check
detected no drop, not that there is none:

| adapter minus base | math | knowledge | instructions | tool calls |
|---|---|---|---|---|
| H200 seed 0 | -0.013 (-0.033 to +0.003) | -0.010 (-0.028 to +0.007) | +0.043 (+0.002 to +0.083) | +0.013 (-0.010 to +0.040) |
| H200 seed 1 | -0.003 (-0.017 to +0.010) | -0.003 (-0.015 to +0.010) | +0.027 (-0.013 to +0.067) | +0.007 (-0.013 to +0.027) |
| H200 seed 2 | -0.017 (-0.037 to +0.003) | -0.013 (-0.033 to +0.005) | +0.029 (-0.011 to +0.070) | +0.017 (-0.007 to +0.040) |
| H200 mean | -0.011 (-0.026 to +0.002) | -0.008 (-0.022 to +0.004) | +0.033 (-0.001 to +0.067) | +0.012 (-0.007 to +0.032) |
| filed seed 2 | -0.003 (-0.017 to +0.010) | -0.022 (-0.045 to +0.000) | +0.004 (-0.038 to +0.049) | +0.020 (-0.007 to +0.047) |

All three H200 seeds sit slightly below the base on math and knowledge. Filed seeds 0 and 1 are in `notes`. Filed
seed 2's knowledge interval reaches 0 only after rounding. On the RTX card that seed failed the check's first rule,
and we changed the rule after reading it. The H200 checks use the first rule.

Per-seed tables, the training card of all six seeds and the earlier records (sets 34-36, v1, seed 3) are in `notes`
and in `competition/svg/PREREG-H200.md`.

## How to reproduce

```bash
hf download tech-cosmos-halo/halo-svg-ministral-3-8b-lora --revision f1dd72cc6e4cc11f1641343b3094b47ef6c51b59 \
    --include 'h200-seed*/*' --local-dir /tmp/svg/adapters &&
for s in 90 91 92; do
  python competition/svg/eval.py --seed $s --out /tmp/svg/eval/base-$s
  for k in 0 1 2; do
    python competition/svg/eval.py --model /tmp/svg/adapters/h200-seed$k --seed $s --out /tmp/svg/eval/h200-seed$k-$s
  done
done
```

That loop is `run.command`. It downloads the three H200 adapters, in the folders `h200-seed0`, `h200-seed1` and
`h200-seed2`, and scores the base model and each adapter on eval sets 90, 91 and 92. `eval.py` prints the pass rate of
each set first. The headline drops eval-9000145 and eval-9100104, listed with every spec's verdict in
`competition/svg/overlap-80-92.jsonl`. The adapters are in
[tech-cosmos-halo/halo-svg-ministral-3-8b-lora](https://huggingface.co/tech-cosmos-halo/halo-svg-ministral-3-8b-lora) and the training
data in [tech-cosmos-halo/halo-svg-ministral-3-8b-data](https://huggingface.co/datasets/tech-cosmos-halo/halo-svg-ministral-3-8b-data/tree/82020be8ee35128126fdd898e1ba3643f1e31eb6)
at revision `82020be8ee35128126fdd898e1ba3643f1e31eb6`.
Both are private until the final submission, so until then `hf download` needs a token that can read them.
The filed RTX adapters stay in the folders `seed0` to `seed2`.

Fetch the anchor rows and check their hash, train on one GPU, score a model on one eval set, and rebuild the training dataset with its overlap check; seeds 0,
1 and 2 differ only in `--seed`:

```bash
hf download tech-cosmos-halo/halo-svg-ministral-3-8b-data anchors/anchors.jsonl --repo-type dataset --revision 82020be8ee35128126fdd898e1ba3643f1e31eb6 --local-dir <data dir>
echo "f19cc44dc2f3301706b6bb5ec2b837be25b27c897de7ee5ecdae7512b9d2cc9e  <data dir>/anchors/anchors.jsonl" | sha256sum -c
python competition/svg/rounds.py --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets --anchors <data dir>/anchors/anchors.jsonl
python competition/svg/eval.py --model <hub id or adapter directory> --seed <N>
python competition/svg/build_dataset.py --publish <empty dir> --out <run dir> --seed 0 --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets
```

The eval specs are generated on the fly: `eval_specs(N, 25)` gives 25 specs for each of the eight families per
seed. `rounds.py` writes the training config and runs Halo's `scripts/training/sft.py` once, for 2,400 steps, saving
once at the end. The H200 adapters were trained that way, each in one piece of about 76 minutes, in the
halo:blackwell-1.3.0 image (torch 2.11.0+cu130), with `flash_attention_2` (flash-attn 2.7.4.post1) as the training log
states. There the gradient norm passed the clip of 1.0 on 0.4 to 0.7% of steps. On the RTX 6000 PRO the same recipe
clipped on 54 to 66% of steps and scored 0.7832 on sets 90-92. A rerun on a card or stack that clips that often should
be expected near that score, not 0.889. `build_dataset.py` rebuilds the SVG rows; the anchor rows are the pinned file
above. `anchors.py --out <dir>` generated it on an RTX PRO 6000 and rebuilds it byte for byte on that card. We ship
the file instead of a regeneration step because greedy generation is not bit-reproducible across GPU types: on an
H200, `anchors.py` gave a different file of 4,263 rows.

With `VLLM_SERVER_URL` set, `eval.py` takes its answers from that vLLM server instead of loading the model
(`--served-name` names a LoRA module). Every reported number was generated in the image, not through a server. The
server path was run once, with a filed adapter on the RTX 6000 PRO; its launch line and numbers are in `notes`.

One GPU, an H200; every number of sets 90-92 was measured on it. `run.command` took 26 minutes there
(1,522 s) from a fresh clone with an empty Hugging Face cache, and its 2,400 answers equal the final read's.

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
- The chat template of [Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/blob/fb3313d27dd71163eb24636a1845883489b542f2/chat_template.jinja)
  at fb3313d2, edited into `ministral3-fixed-date.jinja`. Apache 2.0.

`anchors.jsonl` republishes ARC and Dolly prompts, so the dataset that carries it must be share-alike: CC BY-SA 4.0,
ARC's own licence and a later version that CC BY-SA 3.0 allows for Dolly's material. GSM8K's MIT licence allows it.

The regression check reads four eval sets and republishes none of them: GSM8K test (MIT),
[cais/mmlu](https://huggingface.co/datasets/cais/mmlu) test (MIT), [google/IFEval](https://huggingface.co/datasets/google/IFEval)
(Apache 2.0) and the [Berkeley Function Calling Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard)
(Apache 2.0). They are not in `builds_on`. The generator, verifier, eval and SVG recipe are our own, from our ft-hf entry.

## Limits

- The training teaches the six trained families; the gain on the two held-out families is well under theirs.
- The eval is our own generator and verifier and measures this task only.
- The regression check detects no drop, which is not a proof of none. All three adapters sit slightly below the base
  on math and knowledge, and the mean's intervals reach -0.026 and -0.022.
- The score depends on how the recipe trains. On the RTX 6000 PRO, where the gradient norm passed the clip on most
  steps and training ran in resumed chunks, the same recipe and data scored 0.7832 on these sets. We claim no cause.
- One v1 seed in three lost the base model's off-task habits. No v2 training has, four on the RTX card and three on
  the H200, which does not prove that none can.
- A variant with 8,608 anchor rows (v3) fell below the SVG mark fixed before training, so it was not taken. RL stage
  B was tried (issue #8), stopped at round 0; not used.
- The verifier reads a colour as the nearest palette colour within an RGB distance of 130, so some wrong named
  colours pass: lime as green, maroon as brown, silver and light gray as pink. On sets 34-36 no adapter pass rested on
  that and 4 of the base model's did; sets 90-92 were not checked for it. The verifier is too strict in one case: a
  shape on or inside a shape of the same colour is graded by document order. Of the 319 gold answers of eval sets 0
  and 5 whose picture stays the same when the whole document is reordered, 8 fail after the reorder.
- transformers warns at load that this tokenizer's regex pattern is incorrect. The `tokenizer.json` at fb3313d2
  already holds the corrected pattern that `fix_mistral_regex=True` installs: with it forced in, every token of
  the 38,400 specs of the seed-0 training draw (its 38,393 training rows among them), the 4,262 anchor rows and the prompts of eval sets 34-36 stays the same.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
