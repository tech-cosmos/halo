#!/bin/bash
# One ASM SFT seed on one GPU, inside the Halo image, from a clean clone: the seed-0 recipe end to end.
# Steps: preflight -> data (competition/asm/sft.py) -> LoRA SFT (scripts/training/sft.py, 600 steps, resumes from the
# last complete checkpoint) -> dev-3 read of checkpoint-600 in the eval setting, paired against the base rows here ->
# upload to a private HF repo. Each finished step leaves a marker in $OUT_DIR/seed<N>, so a rerun picks up where it
# stopped. Usage: OUT_DIR=... HF_HOME=... [HF_TOKEN=...] bash competition/asm/jarvis/run_seed.sh SEED [--dry-run]
set -euo pipefail

SEED=${1:?usage: run_seed.sh SEED [--dry-run]}
DRY=0
[ "${2:-}" = --dry-run ] && DRY=1
[[ $SEED =~ ^[0-9]+$ ]] || { echo "SEED must be a non-negative integer, got '$SEED'" >&2; exit 2; }
: "${OUT_DIR:?set OUT_DIR to a large writable directory}" "${HF_HOME:?set HF_HOME to the model cache directory}"

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
ROWS=9600
STEPS=600  # ROWS / 16 rows a step; the adapter read is checkpoint-$STEPS, as for seed 0
BASE_ROWS=competition/asm/jarvis/base-dev3-pf10.jsonl
BASE_ROWS_SHA=c288fb1e44120a43f9ffd0bbcf23a6b022c30c869181fa315dff3b5da62673d7
SEED0_TRAIN_SHA=6adba733dcb09b787f81cff53c969ff05adcde5d7d936d8942e83e04269eec5f
HF_REPO=${HF_REPO:-tech-cosmos-halo/asm-nemotron-runs}
PUSH=${PUSH:-1}
STOP_AFTER=${STOP_AFTER:-}  # preflight | data | train | read: end the run after that step (smoke tests)
TEST_TIMEOUT=${TEST_TIMEOUT:-1200}
DATA_TIMEOUT=${DATA_TIMEOUT:-3600}
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-14400}
READ_TIMEOUT=${READ_TIMEOUT:-3600}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-1800}
W=$OUT_DIR/seed$SEED
FINAL=$W/train/checkpoint-$STEPS
export HF_HOME PYTHONPATH=$ROOT TMPDIR=${TMPDIR:-$OUT_DIR/tmp}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "[$(date -u +%FT%TZ)] seed$SEED: $*"; }
step() {  # step NAME TIMEOUT CMD...: print, then run under `timeout` unless --dry-run
    local name=$1 limit=$2
    shift 2
    say "STEP $name (timeout ${limit}s): $*"
    [ $DRY = 1 ] && return 0
    timeout --kill-after=60 "$limit" "$@" || { say "STEP $name FAILED rc=$?"; exit 1; }
}
stop_after() { [ "$STOP_AFTER" = "$1" ] && { say "STOP_AFTER=$1: done"; exit 0; }; return 0; }
latest_checkpoint() {  # newest checkpoint holding both the adapter and trainer_state.json (published last)
    local d
    for d in $(ls -d "$W"/train/checkpoint-* 2>/dev/null | awk -F- '{print $NF "\t" $0}' | sort -n -r | cut -f2); do
        [ -f "$d/trainer_state.json" ] && [ -f "$d/adapter_model.safetensors" ] && { echo "$d"; return 0; }
    done
    return 0
}

say "repo $ROOT, out $W, rows $ROWS, steps $STEPS, push $PUSH ${STOP_AFTER:+stop after $STOP_AFTER}"
mkdir -p "$W" "$TMPDIR"

# --- 1. preflight: a clean tree at one commit, the base rows, gcc + binutils, bubblewrap isolation, the tests ---
COMMIT=$(git -c safe.directory='*' rev-parse HEAD)
git -c safe.directory='*' diff --quiet HEAD || { say "REFUSED: tracked files differ from $COMMIT"; exit 3; }
[ -f "$W/COMMIT" ] && [ "$(cat "$W/COMMIT")" != "$COMMIT" ] && {
    say "REFUSED: $W was started at $(cat "$W/COMMIT"), this clone is at $COMMIT"; exit 3; }
echo "$BASE_ROWS_SHA  $BASE_ROWS" | sha256sum -c --quiet || { say "REFUSED: $BASE_ROWS changed"; exit 3; }
if [ $DRY = 0 ]; then
    echo "$COMMIT" > "$W/COMMIT"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
    df -h "$OUT_DIR" "$HF_HOME" | tail -n +2
    python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'gpus', torch.cuda.device_count())"
fi
step toolchain 120 python -c "import json, sys; sys.path.insert(0, 'competition/asm'); from checker import verify_toolchain
t = verify_toolchain(); print(json.dumps(t)); sys.exit(0 if t['bubblewrap_isolation'] else 'bubblewrap cannot isolate answers in this container')"
[ -f "$W/TESTS.ok" ] || {
    step tests "$TEST_TIMEOUT" python -m pytest -q -p no:cacheprovider competition/asm
    [ $DRY = 1 ] || touch "$W/TESTS.ok"
}
stop_after preflight

# --- 2. data: this seed's train items (disjoint from dev, final and the worked example) with gcc -O2 gold ---
if [ ! -f "$W/DRAW.sha256" ]; then
    step data "$DATA_TIMEOUT" python competition/asm/sft.py --out "$W" --seed "$SEED" --rows "$ROWS"
    [ $DRY = 1 ] || (cd "$W" && sha256sum train.jsonl config.yaml > DRAW.sha256)
fi
if [ $DRY = 0 ]; then
    (cd "$W" && sha256sum -c --quiet DRAW.sha256) || { say "REFUSED: train.jsonl or config.yaml changed after the draw"; exit 3; }
    cat "$W/DRAW.sha256"
    if [ "$SEED" = 0 ] && ! grep -q "^$SEED0_TRAIN_SHA  train.jsonl" "$W/DRAW.sha256"; then
        say "REFUSED: seed 0 must reproduce train.jsonl $SEED0_TRAIN_SHA"; exit 3
    fi
fi
stop_after data

# --- 3. LoRA SFT: seed 0's run config (checkpoint every 50 steps with optimizer state, two kept) ---
if [ ! -f "$FINAL/trainer_state.json" ]; then
    FROM=$(latest_checkpoint)
    say "training from ${FROM:-the start}"
    step chunk-config 60 python - "$W" "${FROM:-}" <<'PY'
import sys
from pathlib import Path

import yaml

run, last = Path(sys.argv[1]), sys.argv[2]
config = yaml.safe_load((run / "config.yaml").read_text())
config.update(save_steps=50, save_only_model=False, save_total_limit=2, report_to="none")
if last:
    config["resume_from_checkpoint"] = last
(run / "config-chunk.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
print({k: config[k] for k in ("max_steps", "learning_rate", "per_device_train_batch_size", "max_length", "seed")})
PY
    if [ $DRY = 0 ]; then
        GPU=${CUDA_VISIBLE_DEVICES:-0}
        (while true; do nvidia-smi -i "${GPU%%,*}" --query-gpu=memory.used --format=csv,noheader,nounits; sleep 5; done) \
            >> "$W/gpu-mem-mib.log" 2>/dev/null &
        SAMPLER=$!
        trap 'kill $SAMPLER 2>/dev/null' EXIT
        echo "=== $(date -u +%FT%TZ) from ${FROM:-start}" >> "$W/train.log"
        started=$(date +%s)
    fi
    step train "$TRAIN_TIMEOUT" bash -c "python scripts/training/sft.py '$W/config-chunk.yaml' >> '$W/train.log' 2>&1"
    if [ $DRY = 0 ]; then
        kill $SAMPLER 2>/dev/null || true
        echo $(( $(date +%s) - started )) >> "$W/train-seconds"
        [ -f "$FINAL/trainer_state.json" ] || { say "REFUSED: training ended without $FINAL"; exit 1; }
    fi
fi
[ $DRY = 1 ] || say "trained: $(awk '{s += $1} END {print s}' "$W/train-seconds" 2>/dev/null) s in total, peak $(sort -n "$W/gpu-mem-mib.log" 2>/dev/null | tail -1) MiB"
stop_after train

# --- 4. dev-3 read: 10 items a family, greedy, cap 2,048 tokens, the worked example in every prompt ---
if [ ! -f "$W/summary.json" ]; then
    step read "$READ_TIMEOUT" bash -c "python competition/asm/base.py --per-family 10 --adapter '$FINAL' --examples 0 \
        --against '$BASE_ROWS' --out '$W/dev3-pf10.jsonl' > '$W/read.log' 2>&1"
    [ $DRY = 1 ] || python - "$W" "$SEED" "$COMMIT" <<'PY'
import json, sys
from pathlib import Path

run, seed, commit = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
lines = (run / "read.log").read_text().splitlines()
tagged = {line.split(" ", 1)[0]: json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith(("SUMMARY ", "PAIRED "))}
seconds = sum(int(s) for s in (run / "train-seconds").read_text().split())
memory = [int(m) for m in (run / "gpu-mem-mib.log").read_text().split() if m.isdigit()]
summary = {
    "seed": seed, "commit": commit, "draw": (run / "DRAW.sha256").read_text().split(),
    "train_seconds": seconds, "train_peak_mib": max(memory, default=None),
    "dev3": tagged["SUMMARY"], "paired_vs_base": tagged["PAIRED"],
}  # fmt: skip
(run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print("SUMMARY", json.dumps(summary))
PY
fi
[ $DRY = 1 ] || grep -h '^PAIRED' "$W/read.log"
stop_after read

# --- 5. upload: adapter + rows + summary + logs to $HF_REPO under seed<N>/ (HF_TOKEN from the environment) ---
if [ "$PUSH" = 1 ] && [ ! -f "$W/UPLOADED" ]; then
    [ $DRY = 1 ] || [ -n "${HF_TOKEN:-}" ] || { say "REFUSED: PUSH=1 needs HF_TOKEN (or PUSH=0 to keep results in $W)"; exit 4; }
    step upload "$UPLOAD_TIMEOUT" python - "$W" "$FINAL" "$HF_REPO" "seed$SEED" "$COMMIT" <<'PY'
import shutil, sys
from pathlib import Path

from huggingface_hub import HfApi

run, final, repo, folder, commit = Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]
stage = run / "upload"
shutil.rmtree(stage, ignore_errors=True)
(stage / "adapter").mkdir(parents=True)
for name in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
    shutil.copy2(final / name, stage / "adapter" / name)
for name in ("COMMIT", "DRAW.sha256", "config.yaml", "train.jsonl", "train.log", "read.log", "dev3-pf10.jsonl", "summary.json"):
    shutil.copy2(run / name, stage / name)
api = HfApi()
api.create_repo(repo, private=True, exist_ok=True)
info = api.upload_folder(repo_id=repo, folder_path=stage, path_in_repo=folder, commit_message=f"{folder} at {commit}")
print("UPLOADED", repo, folder, info.oid)
PY
    [ $DRY = 1 ] || touch "$W/UPLOADED"
fi
say "DONE: results in $W"
