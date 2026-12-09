# ASM SFT seeds on JARVIS

`run_seed.sh SEED` reruns the seed-0 recipe of the Nemotron 3.5 Lightning assembly entry for another seed, on one GPU,
inside the Halo image. It runs from the repository root of a clean clone. The commit you run it at is the one it
records and uploads.

| Step | What it runs | Seed 0 on one RTX PRO 6000 (97 GB) |
|---|---|---|
| preflight | gcc/binutils and bubblewrap isolation check, `pytest competition/asm` | 71 s of tests |
| data | `competition/asm/sft.py --seed N --rows 9600` (train items of that seed only, gcc -O2 gold) | 543 s on 16 CPUs |
| train | `scripts/training/sft.py`: LoRA r32, 600 steps of 16 rows, checkpoint every 50 steps | 2,017 s, 67.9 GiB peak |
| read | `competition/asm/base.py --per-family 10 --adapter checkpoint-600 --against base-dev3-pf10.jsonl` | ~9 min, 70.0 GiB peak |
| upload | adapter, rows, summary and logs to `tech-cosmos-halo/asm-nemotron-runs` under `seed<N>/` (private) | |

The adapter read is always `checkpoint-600`, the last step, the same rule as seed 0. The read uses the eval setting of
every ASM number: dev set 3, 10 items a family, greedy, 2,048 new tokens, with the worked example in each prompt.
`base-dev3-pf10.jsonl` holds the untrained model's rows in that setting (sha256 `c288fb1e…`, run e4867716). The script
checks that sha and prints the paired pass change against it on JARVIS. No step is left for hq.

## Run

```bash
git clone -b ft/asm-nemotron <repo> halo && cd halo
export OUT_DIR=/path/to/large/dir HF_HOME=/path/to/hf-cache HF_TOKEN=...   # the model is ~60 GB in HF_HOME
apptainer exec --nv --bind "$PWD","$OUT_DIR","$HF_HOME" --pwd "$PWD" docker://public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
    bash competition/asm/jarvis/run_seed.sh 1
```

Slurm: one GPU, 16 CPUs (the data step and the checker use every CPU), 128 GB host RAM (the bf16 weights are ~60 GB), `--time=06:00:00`. Seeds 1
and 2 are two separate jobs with the same `OUT_DIR`, since each writes `$OUT_DIR/seed<N>`. Training and the read fit on an H100 80 GB
too. The 70.0 GiB peak of the read leaves about 9 GiB.

- `--dry-run` prints each step and runs nothing.
- `STOP_AFTER=preflight|data|train|read` ends after that step. `STOP_AFTER=data bash run_seed.sh 0` is a smoke test
  on CPU: seed 0 must reproduce train.jsonl `6adba733…`, or the script refuses.
- `PUSH=0` keeps the results in `$OUT_DIR/seed<N>` and skips the upload. With `PUSH=1` (the default) it refuses to
  start the upload without `HF_TOKEN`. The token is read by `huggingface_hub` and never printed.
- Rerunning the same command resumes. A finished step leaves a marker (`TESTS.ok`, `DRAW.sha256`, the final
  checkpoint, `summary.json`, `UPLOADED`), and training continues from the newest checkpoint that has
  `trainer_state.json`. A run started at another commit, or a draw that changed on disk, is refused.
- Every step runs under `timeout`: tests 1,200 s, data 3,600 s, train 14,400 s, read 3,600 s, upload 1,800 s.
  Override them with `TEST_TIMEOUT`, `DATA_TIMEOUT`, `TRAIN_TIMEOUT`, `READ_TIMEOUT` and `UPLOAD_TIMEOUT`.

## Output

`$OUT_DIR/seed<N>/summary.json` holds the commit, the draw's sha256, train seconds, peak GPU MiB, the dev-3 summary
(pass all/seen/held and per family, stages, speed) and the paired change against the base rows, with 95% bootstrap
intervals. The same files go to `seed<N>/` in the HF repo: `adapter/` (adapter weights, config, trainer state),
`dev3-pf10.jsonl`, `train.jsonl`, `config.yaml`, `DRAW.sha256`, `COMMIT`, `train.log`, `read.log`, `summary.json`.

Seed 0 for comparison: dev 3 pass .32 (seen .457, held 0/30), paired against the base +.31 [.21, .41], seen +.443
[.314, .571]. A Hopper GPU does not repeat the RTX PRO 6000's arithmetic bit for bit. Seeds 1 and 2 are new draws, not
replays, so their numbers vary with the seed and the card.
