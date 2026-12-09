#!/bin/bash
# One ASM SFT seed of one recipe variant on one GPU, inside the Halo image, from a clean clone, end to end.
# Steps: preflight -> data (competition/asm/sft.py, plus instruction replay for V2/V4) -> LoRA SFT
# (scripts/training/sft.py, resumes from the last complete checkpoint) -> dev-3 read of the variant's checkpoint in the
# eval setting, paired against the base rows here -> the original guard (guard.sh) -> upload to a private HF repo.
# Each finished step leaves a marker in $OUT_DIR/<variant>/seed<N>, so a rerun picks up where it stopped.
# Usage: OUT_DIR=... HF_HOME=... [HF_TOKEN=...] bash competition/asm/jarvis/run_seed.sh SEED VARIANT [--dry-run]
set -euo pipefail

USAGE="usage: run_seed.sh SEED V0|V1|V2|V3|V4|V2H|V2O1 [--dry-run]"
SEED=${1:?$USAGE}
VARIANT=${2:?$USAGE}
DRY=0
[ "${3:-}" = --dry-run ] && DRY=1
[[ $SEED =~ ^[0-9]+$ ]] || { echo "SEED must be a non-negative integer, got '$SEED'" >&2; exit 2; }
# variant: optimizer steps, the checkpoint read, learning-rate factor, replay rows (a quarter of the ASM rows = a fifth
# of the mix, so the ASM rows are seen once as in V0). V0 is the seed-0 recipe; the others change one or two things.
DRAW=  # extra sft.py arguments of a variant whose draw differs from the full -O2 one
case $VARIANT in
    V0) STEPS=600 READ_STEP=600 LR_SCALE=1 REPLAY=0 ;;
    V1) STEPS=600 READ_STEP=300 LR_SCALE=1 REPLAY=0 ;;     # V0's run, read halfway through its schedule
    V2) STEPS=750 READ_STEP=750 LR_SCALE=1 REPLAY=2400 ;;  # + base Lightning's own replies to general instructions
    V3) STEPS=600 READ_STEP=600 LR_SCALE=0.5 REPLAY=0 ;;   # half the learning rate
    V4) STEPS=750 READ_STEP=750 LR_SCALE=0.5 REPLAY=2400 ;;  # V2 and V3 together
    V2H) STEPS=750 READ_STEP=750 LR_SCALE=1 REPLAY=2400 DRAW=--hold-templates ;;  # V2, a fifth of templates held out
    V2O1) STEPS=750 READ_STEP=750 LR_SCALE=1 REPLAY=2400 DRAW="--gold-opt O1 --hex-bits" ;;  # V2, gold at -O1, bits hex (post hoc)
    *) echo "$USAGE" >&2; exit 2 ;;
esac
: "${OUT_DIR:?set OUT_DIR to a large writable directory}" "${HF_HOME:?set HF_HOME to the model cache directory}"

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
ROWS=9600  # ASM rows, 16 a step
BASE_ROWS=competition/asm/jarvis/base-dev3-pf10.jsonl
BASE_ROWS_SHA=c288fb1e44120a43f9ffd0bbcf23a6b022c30c869181fa315dff3b5da62673d7
SEED0_TRAIN_SHA=6adba733dcb09b787f81cff53c969ff05adcde5d7d936d8942e83e04269eec5f
REPLAY_ROWS=competition/asm/jarvis/replay.jsonl.gz
REPLAY_SHA=67a7367da09a499bfcdefdfe1d0a49003aded213aed5f41070a636735cdc83b8  # of the uncompressed rows
HF_REPO=${HF_REPO:-tech-cosmos-halo/asm-nemotron-runs}
PUSH=${PUSH:-1}
GUARD=${GUARD:-1}  # 0: no guard (seeds after the pick; the guard reads the final adapter), the upload still runs
STOP_AFTER=${STOP_AFTER:-}  # preflight | data | train | read | guard: end the run after that step (smoke tests)
TEST_TIMEOUT=${TEST_TIMEOUT:-1200}
DATA_TIMEOUT=${DATA_TIMEOUT:-3600}
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-14400}
READ_TIMEOUT=${READ_TIMEOUT:-3600}
export GUARD_TIMEOUT=${GUARD_TIMEOUT:-28800}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-1800}
W=$OUT_DIR/$VARIANT/seed$SEED
FINAL=$W/train/checkpoint-$STEPS
READ=$W/train/checkpoint-$READ_STEP
export HF_HOME PYTHONPATH=$ROOT TMPDIR=${TMPDIR:-$OUT_DIR/tmp}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "[$(date -u +%FT%TZ)] $VARIANT seed$SEED: $*"; }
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

say "repo $ROOT, out $W, rows $ROWS + replay $REPLAY, steps $STEPS, read $READ_STEP, lr x$LR_SCALE, push $PUSH ${STOP_AFTER:+stop after $STOP_AFTER}"
mkdir -p "$W" "$TMPDIR"

# --- 1. preflight: a clean tree at one commit, the base rows, gcc + binutils, bubblewrap isolation, the tests ---
COMMIT=$(git -c safe.directory='*' rev-parse HEAD)
git -c safe.directory='*' diff --quiet HEAD || { say "REFUSED: tracked files differ from $COMMIT"; exit 3; }
[ -f "$W/COMMIT" ] && [ "$(cat "$W/COMMIT")" != "$COMMIT" ] && {
    say "REFUSED: $W was started at $(cat "$W/COMMIT"), this clone is at $COMMIT"; exit 3; }
echo "$BASE_ROWS_SHA  $BASE_ROWS" | sha256sum -c --quiet || { say "REFUSED: $BASE_ROWS changed"; exit 3; }
[ "$(gzip -dc "$REPLAY_ROWS" | sha256sum | cut -d' ' -f1)" = "$REPLAY_SHA" ] || { say "REFUSED: $REPLAY_ROWS changed"; exit 3; }
GUARD_COMMIT=$(sed -n 's/^GUARD_COMMIT=//p' competition/asm/jarvis/guard.sh)
git -c safe.directory='*' cat-file -e "$GUARD_COMMIT^{commit}" 2>/dev/null || {
    say "REFUSED: guard code $GUARD_COMMIT is not in this clone (a --single-branch clone): git fetch origin ft/svg-nemotron"; exit 3; }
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
    step data "$DATA_TIMEOUT" python competition/asm/sft.py --out "$W" --seed "$SEED" --rows "$ROWS" $DRAW
    [ $DRY = 1 ] || (cd "$W" && sha256sum train.jsonl config.yaml > DRAW.sha256)
fi
if [ $DRY = 0 ]; then
    (cd "$W" && sha256sum -c --quiet DRAW.sha256) || { say "REFUSED: train.jsonl or config.yaml changed after the draw"; exit 3; }
    cat "$W/DRAW.sha256"
    if [ "$SEED" = 0 ] && [ -z "$DRAW" ] && ! grep -q "^$SEED0_TRAIN_SHA  train.jsonl" "$W/DRAW.sha256"; then
        say "REFUSED: seed 0 must reproduce train.jsonl $SEED0_TRAIN_SHA"; exit 3
    fi
fi
if [ ! -f "$W/VARIANT.sha256" ]; then
    step variant 120 python - "$W" "$SEED" "$REPLAY_ROWS" "$REPLAY" "$LR_SCALE" "$STEPS" <<'PY'
import gzip, json, random, sys
from pathlib import Path

import yaml

run, seed, replay_rows, replay, lr_scale, steps = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], *map(float, sys.argv[4:])
config = yaml.safe_load((run / "config.yaml").read_text())
if replay:
    rng = random.Random(f"replay:{seed}")
    picked = rng.sample(gzip.open(replay_rows, "rt").read().splitlines(), int(replay))
    picked = [json.dumps({"messages": json.loads(row)["messages"]}) + "\n" for row in picked]
    (run / "replay.jsonl").write_text("".join(picked))
    mix = (run / "train.jsonl").read_text().splitlines(keepends=True) + picked
    rng.shuffle(mix)
    (run / "train-mix.jsonl").write_text("".join(mix))
    config["dataset"] = [str(run / "train-mix.jsonl")]
    config["max_steps"] = len(mix) // 16
config["learning_rate"] *= lr_scale
if config["max_steps"] != steps:
    raise SystemExit(f"the variant trains {config['max_steps']} steps, not {steps:g}")
(run / "config-variant.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
print({k: config[k] for k in ("dataset", "max_steps", "learning_rate")})
PY
    [ "$REPLAY" = 0 ] || step overlap 2400 bash competition/asm/jarvis/guard.sh --overlap "$W/replay.jsonl" "$W/guard"
    [ $DRY = 1 ] || (cd "$W" && sha256sum config-variant.yaml $([ "$REPLAY" = 0 ] || echo replay.jsonl train-mix.jsonl) > VARIANT.sha256)
fi
[ $DRY = 1 ] || { (cd "$W" && sha256sum -c --quiet VARIANT.sha256) || { say "REFUSED: the variant's files changed"; exit 3; }; }
stop_after data

# --- 3. LoRA SFT: the variant's config, a checkpoint every 50 steps with optimizer state, all kept ---
if [ ! -f "$FINAL/trainer_state.json" ]; then
    FROM=$(latest_checkpoint)
    say "training from ${FROM:-the start}"
    step chunk-config 60 python - "$W" "${FROM:-}" <<'PY'
import sys
from pathlib import Path

import yaml

run, last = Path(sys.argv[1]), sys.argv[2]
config = yaml.safe_load((run / "config-variant.yaml").read_text())
config.update(save_steps=50, save_only_model=False, save_total_limit=None, report_to="none")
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
        trap 'kill $SAMPLER 2>/dev/null || true' EXIT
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

# --- 4. dev-3 read of checkpoint-$READ_STEP: 10 items a family, greedy, cap 2,048 tokens, the worked example ---
if [ ! -f "$W/summary.json" ]; then
    step read "$READ_TIMEOUT" bash -c "python competition/asm/base.py --per-family 10 --adapter '$READ' --examples 0 \
        --against '$BASE_ROWS' --out '$W/dev3-pf10.jsonl' > '$W/read.log' 2>&1"
    [ $DRY = 1 ] || python - "$W" "$SEED" "$COMMIT" "$VARIANT" "$READ_STEP" <<'PY'
import json, sys
from pathlib import Path

run, seed, commit, variant, read_step = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
lines = (run / "read.log").read_text().splitlines()
tagged = {line.split(" ", 1)[0]: json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith(("SUMMARY ", "PAIRED "))}
seconds = sum(int(s) for s in (run / "train-seconds").read_text().split())
memory = [int(m) for m in (run / "gpu-mem-mib.log").read_text().split() if m.isdigit()]
summary = {
    "variant": variant, "seed": seed, "commit": commit, "read_checkpoint": read_step,
    "draw": (run / "DRAW.sha256").read_text().split(), "variant_files": (run / "VARIANT.sha256").read_text().split(),
    "train_seconds": seconds, "train_peak_mib": max(memory, default=None),
    "dev3": tagged["SUMMARY"], "paired_vs_base": tagged["PAIRED"],
}  # fmt: skip
(run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print("SUMMARY", json.dumps(summary))
PY
fi
[ $DRY = 1 ] || grep -h '^PAIRED' "$W/read.log"
stop_after read

# --- 5. the original guard on checkpoint-$READ_STEP: base and adapter on this GPU, rule PASS or FAIL ---
if [ "$GUARD" = 0 ]; then
    say "guard skipped (GUARD=0)"
elif [ ! -f "$W/guard/guard-summary.json" ]; then
    step guard $((GUARD_TIMEOUT + 900)) bash -c "bash competition/asm/jarvis/guard.sh '$READ' '$W/guard' > '$W/guard.log' 2>&1"
fi
[ $DRY = 1 ] || [ "$GUARD" = 0 ] || grep -h '^RULE' "$W/guard.log"
stop_after guard

# --- 6. upload: adapter + rows + summaries + logs to $HF_REPO under <variant>/seed<N>/ (HF_TOKEN from the env) ---
if [ "$PUSH" = 1 ] && [ ! -f "$W/UPLOADED" ]; then
    [ $DRY = 1 ] || [ -n "${HF_TOKEN:-}" ] || { say "REFUSED: PUSH=1 needs HF_TOKEN (or PUSH=0 to keep results in $W)"; exit 4; }
    step upload "$UPLOAD_TIMEOUT" python - "$W" "$READ" "$HF_REPO" "$VARIANT/seed$SEED" "$COMMIT" <<'PY'
import glob, shutil, sys
from pathlib import Path

from huggingface_hub import HfApi

run, final, repo, folder, commit = Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]
stage = run / "upload"
shutil.rmtree(stage, ignore_errors=True)
(stage / "adapter").mkdir(parents=True)
for name in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
    shutil.copy2(final / name, stage / "adapter" / name)
names = ["COMMIT", "DRAW.sha256", "VARIANT.sha256", "config-variant.yaml", "train.jsonl", "train.log", "read.log",
         "dev3-pf10.jsonl", "summary.json", "guard.log", "replay.jsonl"]  # fmt: skip
for name in names:
    if (run / name).is_file():
        shutil.copy2(run / name, stage / name)
(stage / "guard").mkdir()
for path in glob.glob(str(run / "guard" / "*.json")):
    shutil.copy2(path, stage / "guard")
api = HfApi()
api.create_repo(repo, private=True, exist_ok=True)
info = api.upload_folder(repo_id=repo, folder_path=stage, path_in_repo=folder, commit_message=f"{folder} at {commit}")
print("UPLOADED", repo, folder, info.oid)
PY
    [ $DRY = 1 ] || touch "$W/UPLOADED"
fi
say "DONE: results in $W"
