# ASM SFT seeds on a Slurm cluster (H200 and H100 nodes)

`run_seed.sh SEED VARIANT` trains one seed of one recipe variant of the Nemotron 3.5 Lightning assembly entry on one
GPU, inside the Halo image, reads it on dev set 3 and runs the original guard on it. It runs from the repository root
of a clean clone. The commit you run it at is the one it records and uploads.

| Variant | Change from the seed-0 recipe (V0) | Steps | Adapter read |
|---|---|---|---|
| V0 | none: 9,600 ASM rows, learning rate 5e-5 | 600 | checkpoint-600 |
| V1 | none in training; the read and the guard take the halfway checkpoint | 600 | checkpoint-300 |
| V2 | + 2,400 instruction-replay rows (a fifth of the mix), every ASM row still seen once | 750 | checkpoint-750 |
| V3 | learning rate 2.5e-5 | 600 | checkpoint-600 |
| V4 | V2 and V3 together | 750 | checkpoint-750 |
| V2H | V2 with a fifth of the templates held out of the draw (ablation, below) | 750 | checkpoint-750 |
| V2O1 | V2 with gcc -O1 gold answers, bits immediates in hex (post-hoc ablation, below) | 750 | checkpoint-750 |

Seed 0's halo-gpu checkpoints did not survive the sandbox (two were kept, 550 and 600), so V1 retrains seed 0 and
keeps every checkpoint. Its train draw is V0's (`6adba733…` for seed 0), so it also repeats V0 on the cluster's GPU.

## Template holdout (V2H)

A template is an item's C source with integer constants masked and whitespace collapsed (`generator.template_key`).
V2H draws its 9,600 ASM rows with `sft.py --hold-templates`: no item whose template key is 0 modulo 5. Its replay and
schedule are V2's. The ablation's eval set is `base.py --split holdout --set 10 --per-family 25`: 200 items of map,
search, reduce and loop, 25 a family whose template V2H never trained and 25 whose template it did, none sharing a
reference or stdin key with either seed-0 draw, a dev or final set or the worked example. Rows carry
`held_template`; the summary and the paired change report `held_template` and `trained_template`. Read the base,
V2H and V2 seed 0 on it, each adapter paired against the base rows. Map has one held template, so its held half
repeats one template.

## Gold at -O1 (V2O1)

V2O1 draws V2's 9,600 items with `sft.py --gold-opt O1 --hex-bits`: each answer is the item's gcc -O1 output, a bits
answer with its immediates in hex like the C constants (same machine code), while the prompt, worked example (-O2)
included, stays V2's. Its replay and schedule are V2's. It is read after the named adapter was
fixed, on `base.py --split fresh --set 13 --families arith,bits`: arith and bits items of set 13 and up, none sharing
a reference or stdin key with the seed-0 draw, a dev or final set or the worked example. Read the base, V2 seed 0 and
V2O1 on it; V2O1 pairs against V2 seed 0.

## Instruction replay (V2, V4, V2O1, V2H)

`replay.jsonl.gz` holds 2,436 rows: the base model's own greedy replies (revision `a9904d24`, the no-thinking
template `f1b747df…` that training and the eval use, at most 1,024 new tokens, replies cut at the cap dropped) to two
families of general prompts. They are the `chat` and `format` families of the Lightning anchor set `b9b23b1a`, built by
`competition/svg/anchors.py` at commit 3603ca15 on halo-gpu:

- `chat`: 1,271 requests from Dolly 15k (`databricks/databricks-dolly-15k` train, revision `bdd27f4d`, CC BY-SA 3.0),
  three in four followed by a stated format constraint.
- `format`: 1,165 requests from Tulu 3's persona instruction-following set (`allenai/tulu-3-sft-personas-instruction-following`
  train, revision `fe0c7d35`, ODC-BY), each with one to three format constraints.

Dedup against the guard: a row is dropped when its prompt or its reply shares a 10-word run with any text of the
guard's source files, whole files and not only the drawn items: GSM8K test, MMLU test (all subjects), IFEval (all 541
prompts) and BFCL v3 simple, multiple and irrelevance (16,742 texts, `anchors.GuardOverlap`). The anchor build
dropped 17 format prompts this way; one more format row, whose reply matched, was dropped for this file. Checked on hq:
0 of the 2,436 rows overlap. Each V2/V4 job draws its 2,400 rows with seed `replay:<SEED>` and checks them again
(step `overlap`) before training. The format family was added to the anchors after a guard read of the same 446
IFEval items (the SVG entry's), so the recipe choice is not blind to the guard.

## The guard

`guard.sh ADAPTER OUT` runs the original guard with the guard code of commit 3603ca15 (`git archive` from this clone,
so the clone needs that commit: a plain `git clone` has it) through `guard.py`: math 300 (GSM8K test), knowledge 400
(MMLU), instructions 446 (IFEval), tools 260 (BFCL), plus 1,500 more MMLU items for the pooled 1,900-item knowledge
read. Item lists are asserted equal to the seed-0 guard's (s373). Base and adapter are scored in one process on the
same GPU (the base with the adapter switched off), so the paired intervals carry no cross-card noise. Rule: FAIL if any
area's 95% paired interval, or the pooled knowledge interval, lies wholly below 0. `OUT/guard-summary.json` holds every
area's base, adapter, difference and interval and the rule. `guard.py compare` on the seed-0 records reproduces the
seed-0 table (instructions -.040 [-.076, -.004], FAIL). `GUARD_BASE=<dir>` reuses `base-*.json` records scored on
the same GPU type; `GUARD_BATCH` (default 64) sets the generation batch.

| Step | What it runs | Seed 0 on one RTX PRO 6000 (97 GB) |
|---|---|---|
| preflight | gcc/binutils and bubblewrap isolation check, `pytest competition/asm` | 71 s of tests |
| data | `competition/asm/sft.py --seed N --rows 9600` (train items of that seed only, gcc -O2 gold) | 543 s on 16 CPUs |
| train | `scripts/training/sft.py`: LoRA r32, 600 steps of 16 rows, checkpoint every 50 steps | 2,017 s, 67.9 GiB peak |
| read | `competition/asm/base.py --per-family 10 --adapter checkpoint-600 --against base-dev3-pf10.jsonl` | ~9 min, 70.0 GiB peak |
| guard | `guard.sh checkpoint-<read> <run>/guard`: both sides, 2,906 items each | ~53 min a side (seed 0) |
| upload | adapter, rows, summaries and logs to `tech-cosmos-halo/asm-nemotron-runs` under `<variant>/seed<N>/` (private) | |

V2 and V4 train 750 steps, about 2,520 s at seed 0's rate. The read uses the eval setting of
every ASM number: dev set 3, 10 items a family, greedy, 2,048 new tokens, with the worked example in each prompt.
`base-dev3-pf10.jsonl` holds the untrained model's rows in that setting (sha256 `c288fb1e…`, run e4867716). The script
checks that sha and prints the paired pass change against it on the cluster. No step is left for hq.

## Run

```bash
git clone -b ft/asm-nemotron <repo> halo && cd halo
export OUT_DIR=/path/to/large/dir HF_HOME=/path/to/hf-cache HF_TOKEN=...   # the model is ~60 GB in HF_HOME
apptainer exec --nv --bind "$PWD","$OUT_DIR","$HF_HOME" --pwd "$PWD" docker://public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
    bash competition/asm/train/run_seed.sh 0 V2
```

Slurm: one GPU, 16 CPUs (the data step and the checker use every CPU), 128 GB host RAM (the bf16 weights are ~60 GB),
`--time=08:00:00`. Each (variant, seed) is its own job; jobs may share `OUT_DIR`, since each writes
`$OUT_DIR/<variant>/seed<N>`. Training and the read fit on an H100 80 GB too. The 70.0 GiB peak of the read leaves
about 9 GiB; if the guard runs out of memory there, rerun with `GUARD_BATCH=32` (it resumes batch by batch).

- `--dry-run` prints each step and runs nothing.
- `STOP_AFTER=preflight|data|train|read|guard` ends after that step. `STOP_AFTER=data bash run_seed.sh 0 V2` is a
  smoke test: seed 0 must reproduce train.jsonl `6adba733…`, or the script refuses, and the replay rows must pass the
  overlap check.
- `PUSH=0` keeps the results in `$OUT_DIR/<variant>/seed<N>` and skips the upload. With `PUSH=1` (the default) it refuses to
  start the upload without `HF_TOKEN`. The token is read by `huggingface_hub` and never printed.
- Rerunning the same command resumes. A finished step leaves a marker (`TESTS.ok`, `DRAW.sha256`, `VARIANT.sha256`,
  the final checkpoint, `summary.json`, `guard/guard-summary.json`, `UPLOADED`), training continues from the newest
  checkpoint that has `trainer_state.json`, and the guard from its last finished batch. A run started at another
  commit, or a draw or mix that changed on disk, is refused.
- Every step runs under `timeout`: tests 1,200 s, data 3,600 s, train 14,400 s, read 3,600 s, guard 28,800 s,
  upload 1,800 s. Override them with `TEST_TIMEOUT`, `DATA_TIMEOUT`, `TRAIN_TIMEOUT`, `READ_TIMEOUT`, `GUARD_TIMEOUT`
  and `UPLOAD_TIMEOUT`.

## Output

`$OUT_DIR/<variant>/seed<N>/summary.json` holds the variant, the checkpoint read, the commit, the draw's and the
mix's sha256, train seconds, peak GPU MiB, the dev-3 summary (pass all/seen/held and per family, stages, speed) and
the paired change against the base rows, with 95% bootstrap intervals; `guard/guard-summary.json` holds the guard.
The same files go to `<variant>/seed<N>/` in the HF repo: `adapter/` (weights, config and trainer state of the
checkpoint read), `dev3-pf10.jsonl`, `train.jsonl`, `replay.jsonl` (V2, V4), `config-variant.yaml`, `DRAW.sha256`,
`VARIANT.sha256`, `COMMIT`, `train.log`, `read.log`, `summary.json`, `guard.log` and `guard/` (every scored item of
both sides and the summary).

Seed 0 for comparison: dev 3 pass .32 (seen .457, held 0/30), paired against the base +.31 [.21, .41], seen +.443
[.314, .571]. A Hopper GPU does not repeat the RTX PRO 6000's arithmetic bit for bit. Seeds 1 and 2 are new draws, not
replays, so their numbers vary with the seed and the card.
