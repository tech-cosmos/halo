# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (revision a9904d24)
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @tech-cosmos
- Status: recipe V2, trained with three seeds on one H200. The named adapter, V2 seed 0, was fixed before the final
  sets 7, 8 and 9 were read, and those sets were read once. Adapters and training data are on Hugging Face, private
  for now; the writeup is not published yet.
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Nemotron 3.5 Lightning learns to write an x86-64 assembly function from its C source. A seeded generator
(`competition/asm/generator.py`) draws each task from one of 10 families of small C functions, with a C reference and
12 hidden tests. The checker (`competition/asm/checker.py`) assembles and links the answer and runs it against those
tests inside bubblewrap, with no network, resource limits and a filter that refuses forks. It refuses an answer that
calls libc or the reference, makes a system call or includes a file, so the score needs no judge model. Seven
families are trained. Three (string, struct, recursion) never appear in training.

The recipe is one LoRA SFT run of Halo's `scripts/training/sft.py` with
`examples/sft/nemotron_h/nemotron-3.5-lightning-asm-lora.yaml`, driven by `competition/asm/train/run_seed.sh`. Its rows
are the seed's training tasks with `gcc -O2` output as the gold answer (`competition/asm/sft.py`), plus instruction
replay rows: the base model's own greedy replies to Dolly 15k requests and Tulu 3 persona instruction-following
requests. The first recipe, without replay, lost instruction following on the regression check. The replay rows hold
the adapter to answering off-task as the base does. Every prompt, in training and in every read, holds the same one
worked example; decoding uses Nemotron's chat template with thinking off
(`jinja-templates/nemotron-h/nemotron-3.5-lightning-no-thinking.jinja`).

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

The score is the pass rate: the share of tasks whose answer assembles, links and passes all 12 hidden tests. On eval
sets 7, 8 and 9 (300 tasks, 10 a family), greedy decoding with at most 2,048 new tokens, base and adapters read on one
H200, the base model passes **0.003** (1 of 300) and the named adapter **0.293** (88 of 300): a gain of +0.290, paired
bootstrap 95% interval +0.240 to +0.343. Three trainings with `--seed` 0, 1 and 2 pass 0.293, 0.290 and 0.317, mean
0.300, a gain of +0.297 (+0.250 to +0.344).

| Pass rate, sets 7-9, one H200 | base | named seed 0 | mean of 3 seeds |
|---|---|---|---|
| all 10 families (300 tasks) | 0.003 | 0.293 | 0.300 |
| 7 trained families (210 tasks) | 0.005 | 0.419 | 0.424 |
| 3 held-out families (90 tasks) | 0.000 | 0.000 | 0.011 |
| dev set 3 (100 tasks, used to pick V2); base read on an RTX PRO 6000 | 0.010 | 0.320 | |

The gain is confined to the trained families. On the held-out families the named adapter passes none, and the mean
gain is +0.011 (+0.000 to +0.030). Within the trained families it is confined to trained templates with new
constants: many eval tasks share their C source, with constants masked, with a training task. The template split and
a pre-registered template holdout are in `competition/WRITEUP-FACTS.md`.

The regression check (`competition/asm/train/guard.sh`) compares the named adapter with the base on math, knowledge,
instruction following and tool calls, on the H200, and fails an adapter when any area's 95% interval lies wholly below
0. The named adapter passes it; every area sits slightly below the base, none significantly. Seeds 1 and 2 had no
check.

## How to reproduce

```bash
hf download tech-cosmos-halo/asm-nemotron-runs --revision 315ca70f36685a40ff0ec803808a2cae9f041c17 \
    --include 'V2/seed*/adapter/*' --local-dir /tmp/asm &&
for s in 7 8 9; do
  python competition/asm/base.py --split eval --set $s --per-family 10 --examples 0 --out /tmp/asm/eval/base-$s.jsonl
  for k in 0 1 2; do
    python competition/asm/base.py --split eval --set $s --per-family 10 --examples 0 \
        --adapter /tmp/asm/V2/seed$k/adapter --against /tmp/asm/eval/base-$s.jsonl --out /tmp/asm/eval/seed$k-$s.jsonl
  done
done
```

That loop is `run.command`. It downloads the three V2 adapters and scores the base model and each adapter on eval sets
7, 8 and 9; `--against` prints each adapter's paired gain over the base. It took 4,911.3 seconds (82 minutes) from a
fresh clone on one H200 node, with neither the base model nor the runs repository cached. The `--revision` pin was
added after that timing. The rows of the reported reads are in the runs repository under `final79/`.

The checker needs `gcc` and `binutils` on the host. `base.py` checks every answer inside bubblewrap (no network, no
host files) and refuses to start where bubblewrap cannot isolate it (`apt-get install -y bubblewrap`). On a host you
trust, `--unsafe-no-sandbox` checks without it and gives the same pass verdicts (checked by rescoring the base model's
dev-3 rows both ways).

Train one seed on one GPU inside the Halo image (seeds 1 and 2 differ only in the first argument), and score a model
on one eval set:

```bash
OUT_DIR=<dir> HF_HOME=<cache> bash competition/asm/train/run_seed.sh 0 V2
python competition/asm/base.py --split eval --set <N> --per-family 10 --examples 0 [--adapter <adapter directory>]
```

`run_seed.sh` builds the seed's training rows with `competition/asm/sft.py` and refuses seed 0 unless its draw hashes
to the recorded one, then trains, reads dev set 3 and runs the regression check. Its last step uploads to Hugging
Face and stops with a refusal when `HF_TOKEN` is unset, after every result is written; `PUSH=0` skips it. The replay rows are the shipped file
`competition/asm/train/replay.jsonl.gz`. `competition/asm/train/README.md` lists its steps and switches. The
adapters are in [tech-cosmos-halo/asm-nemotron-runs](https://huggingface.co/tech-cosmos-halo/asm-nemotron-runs) and
the training rows in [tech-cosmos-halo/asm-nemotron-sft](https://huggingface.co/datasets/tech-cosmos-halo/asm-nemotron-sft).
Both are private until the final submission, so until then `hf download` needs a token that can read them.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

The replay rows reuse two published datasets, listed in `builds_on`; the replies are the base model's own:

- [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), train at
  bdd27f4d: 1,271 requests. CC BY-SA 3.0.
- [allenai/tulu-3-sft-personas-instruction-following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following),
  train at fe0c7d35: 1,165 requests. ODC-BY.

The regression check reads GSM8K test, MMLU test, IFEval and the Berkeley Function Calling Leaderboard and
republishes none of them. The generator, checker, eval and recipe are our own.

## Limits

- The eval is our own generator and checker and measures this task only. The gain is confined to the trained
  families and, within them, to trained templates with new constants; the held-out families gain almost nothing.
- Part of the replay rows are IFEval-style constraint prompts, the same task type as the check's instruction area,
  and they were added after a read of that area, so the recipe choice is not blind to it. On IFEval the named adapter
  lost 38 items and won 28; what is left is count and length instructions (0.725 -> 0.679; others 0.844 -> 0.849).
- Seeds 1 and 2 had no regression check; they measure variance only.
- Dev set 3's base rows come from the RTX PRO 6000, and the adapter reads paired with them ran on the H200. Sets 7-9
  read the base and the adapters on the same H200. Whether the two cards agree on the base is not measured on this
  eval; the check's base sides differ by card (math 0.940 against 0.9433, knowledge 0.775 against 0.7650,
  instructions 0.749 against 0.7422, tool calls 0.731 against 0.7538).
- The answer binary is static and not position-independent, so an indirect call to a hard-coded libc address is not
  blocked. We judge it implausible.
- The checker's toolchain and bubblewrap come from the host's packages and are not pinned; the timed run of
  `run.command` had gcc 13.3.0 and binutils 2.42.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tech-cosmos, 2026-12-01
