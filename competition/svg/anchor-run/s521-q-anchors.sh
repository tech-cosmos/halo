#!/usr/bin/env bash
# s521: ft-hf ANCHOR queue (PREREG competition/svg/PREREG-anchors.md on ft/svg-qwen-anchors), detached on halo-gpu.
# Order: gates (env, eval-side files == ee3ce308, overlap list committed, tests) -> anchors (built once, sha frozen,
# uploaded; copied back from HF if lost, never rebuilt) -> 3 trainings (draw sha 4d8c3c0c/677fb687/8f400048) ->
# current adapters @cba10aed (sha 1f043e22/6c960622/54be19f1) -> 7 models x sets 70-72 -> guard per anchor seed.
# Every result goes to PRIVATE HF tech-cosmos-halo/halo-svg-qwen3-4b-runs as it lands. Resumable: a finished stage
# (marker file) is skipped. Markers in /scratch/svg/qa/queue.out: QA_DONE / QA_FAILED <why> / QA_BUDGET_STOP <step>.
set -u
cd /scratch/wt/834f7f8cecc5
export HF_HOME=/scratch/hf HF_DATASETS_CACHE=/scratch/hf/datasets HALO_DATA_ROOT=/scratch TMPDIR=/scratch/tmp PYTHONPATH=$PWD
[ -s $HOME/.halo-hf-token ] || { echo "QA_FAILED no ~/.halo-hf-token"; exit 1; }
export HF_TOKEN=$(cat $HOME/.halo-hf-token)
Q=/scratch/svg/qa; A=$Q/anchors; L=$Q/logs; mkdir -p $Q $A $L /scratch/tmp
REPO=tech-cosmos-halo/halo-svg-qwen3-4b-runs
T0=${QA_T0:-$(cat $Q/t0 2>/dev/null || date +%s)}; echo $T0 > $Q/t0   # budget clock survives a relaunch
BUDGET=18000                                   # 5 H200-hours (PREREG), counted from the first launch
READ_STOP=$(date -d 2026-12-13T06:00:00Z +%s)  # no read starts after this
stage() { echo "$1 $(date -u +%TZ) elapsed $(( $(date +%s) - T0 )) s $(df -h /scratch | tail -1 | awk '{print "disk avail",$4}')"; }
fail() { stage "QA_FAILED $1"; exit 1; }
budget() {  # step name, projected seconds: stop before a step that would cross 5 h
  [ $(( $(date +%s) - T0 + $2 )) -le $BUDGET ] || { stage "QA_BUDGET_STOP before $1 (projected +$2 s)"; exit 3; }
}
upload() {  # local dir, path in repo
  HF_HUB_OFFLINE=0 timeout 1800 python - "$1" "$2" <<'PY' || echo "UPLOAD of $2 FAILED"
import sys
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("tech-cosmos-halo/halo-svg-qwen3-4b-runs", private=True, exist_ok=True)
assert api.repo_info("tech-cosmos-halo/halo-svg-qwen3-4b-runs").private, "results repo is not private"
c = api.upload_folder(repo_id="tech-cosmos-halo/halo-svg-qwen3-4b-runs", folder_path=sys.argv[1],
                      path_in_repo=sys.argv[2], commit_message="ft-hf anchors " + sys.argv[2])
print("UPLOADED", sys.argv[2], c.oid, flush=True)
PY
}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
stage "QA start commit $(git rev-parse HEAD) $GPU"

# Gates
! python -c "import vllm" 2>/dev/null || fail "ENV POLLUTED (vllm importable)"
for f in eval.py verifier.py svg_subset.py general_check.py general_tasks.py generator.py sample.py textgen.py; do
  git diff --quiet ee3ce308 HEAD -- competition/svg/$f || fail "competition/svg/$f differs from ee3ce308"
done
echo "GATE eval-side files byte-equal to ee3ce308"
grep -q 'no spec is removed' competition/svg/PREREG-anchors.md && fail 'PREREG text fix missing'
echo "GATE PREREG text fix present"
OVL=competition/svg/overlap-70-72.jsonl
[ "$(sha256sum $OVL | cut -c1-64)" = "c199b1e181b32145409f733fcc89a2282bc49caf837b0431956fb818631a6fe4" ] || fail "$OVL is not the committed overlap list c199b1e181b32145409f733fcc89a2282bc49caf837b0431956fb818631a6fe4"
echo "GATE overlap list $(wc -l < $OVL) specs, not clean $(grep -c '"clean": false' $OVL)"
if [ ! -f $Q/tests.ok ]; then
  ( export CUDA_VISIBLE_DEVICES=; ruff check competition/svg && ruff format --check competition/svg \
    && cd competition/svg && timeout 1800 nice pytest -q -p no:cacheprovider test_anchors.py test_rounds.py test_build_dataset.py test_general_check.py test_overlap.py ) > $L/tests.log 2>&1 &
  TP=$!
fi

# Anchors: built once; a lost file is copied back from HF, never rebuilt
if [ ! -s $A/anchors.json ]; then
  HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; s('$REPO', allow_patterns=['anchors/*'], local_dir='$Q/hf')" >/dev/null 2>&1 \
    && [ -s $Q/hf/anchors/anchors.json ] && cp $Q/hf/anchors/* $A/ && echo "ANCHORS copied back from HF"
fi
if [ ! -s $A/anchors.json ]; then
  budget anchors 2400
  stage "ANCHORS start"
  (cd competition/svg && timeout 5400 python anchors.py --out $A --seed 0) > $L/anchors.log 2>&1 \
    || { tail -20 $L/anchors.log | cut -c1-300; fail "anchors build"; }
  grep -v Warning $L/anchors.log | tail -6 | cut -c1-600
  cp $L/anchors.log $A/; upload $A anchors
fi
ASHA=$(python -c "import json; print(json.load(open('$A/anchors.json'))['sha256'])")
[ "$(sha256sum $A/anchors.jsonl | cut -c1-64)" = "$ASHA" ] || fail "anchors.jsonl does not match its recorded sha $ASHA"
python -c "import json; d = json.load(open('$A/anchors.json')); print('ANCHORS', d['rows'], 'rows sha256', d['sha256'], 'template', d['chat_template_sha256'][:16], json.dumps(d['families']))"
stage "ANCHORS ok"

if [ -n "${TP:-}" ]; then
  wait $TP; rc=$?; tail -4 $L/tests.log | cut -c1-300
  [ $rc = 0 ] || fail "ruff/tests rc $rc"; touch $Q/tests.ok
fi

# Three trainings, the entry's command plus --anchors
declare -A DRAW=([0]=4d8c3c0c [1]=677fb687 [2]=8f400048)
for s in 0 1 2; do
  R=$Q/anchor-s$s; CK=$R/warmup/train/checkpoint-2400
  if [ ! -f $R/train.ok ]; then
    budget train-s$s 2700
    stage "TRAIN s$s start"
    RES=""; [ -f $R/rounds.jsonl ] && RES=--resume
    timeout 5400 python competition/svg/rounds.py --out $R --seed $s --train-split train-wide --warmup-steps 2400 \
      --rounds 0 --eval-sets --anchors $A/anchors.jsonl $RES > $L/train-s$s.log 2>&1 \
      || { tail -20 $L/train-s$s.log | cut -c1-300; fail "train s$s"; }
    d=$(sha256sum $R/warmup/train.jsonl | cut -c1-64)
    echo "DRAW s$s train.jsonl sha256 $d"; [ "${d:0:8}" = "${DRAW[$s]}" ] || fail "draw s$s sha ${d:0:8} != ${DRAW[$s]}"
    [ "$(sha256sum $R/warmup/anchors.jsonl | cut -c1-64)" = "$ASHA" ] || fail "s$s trained on other anchors"
    [ -s $CK/adapter_model.safetensors ] || fail "s$s has no checkpoint-2400"
    grep -h '"step": 2400' $R/rounds.jsonl | cut -c1-900
    mkdir -p $R/pub; cp $CK/adapter_config.json $CK/adapter_model.safetensors $R/warmup/config.yaml $R/rounds.jsonl $R/pub/
    cp $L/train-s$s.log $R/pub/train.log; cp $R/warmup/train.log $R/pub/sft.log 2>/dev/null
    (cd $R/pub && sha256sum * > SHA256SUMS); cat $R/pub/SHA256SUMS
    upload $R/pub train/anchor-s$s; touch $R/train.ok
    stage "TRAIN s$s done"
  fi
done

# The entry's adapters, hash-checked
C=$Q/current
HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; print('CURRENT', s('tech-cosmos-halo/halo-svg-qwen3-4b-lora', revision='cba10aed', local_dir='$C'))" || fail "fetch current adapters"
declare -A CUR=([0]=1f043e22 [1]=6c960622 [2]=54be19f1)
for s in 0 1 2; do
  h=$(sha256sum $C/seed$s/adapter_model.safetensors | cut -c1-64); echo "CURRENT s$s adapter sha256 $h"
  [ "${h:0:8}" = "${CUR[$s]}" ] || fail "current seed$s sha ${h:0:8} != ${CUR[$s]}"
done

# Seven models x sets 70-72, each set read once
export HF_HUB_OFFLINE=1
declare -A MODEL=([base]=Qwen/Qwen3-4B-Instruct-2507 [current-s0]=$C/seed0 [current-s1]=$C/seed1 [current-s2]=$C/seed2
  [anchor-s0]=$Q/anchor-s0/warmup/train/checkpoint-2400 [anchor-s1]=$Q/anchor-s1/warmup/train/checkpoint-2400
  [anchor-s2]=$Q/anchor-s2/warmup/train/checkpoint-2400)
for m in base current-s0 current-s1 current-s2 anchor-s0 anchor-s1 anchor-s2; do
  for n in 70 71 72; do
    o=$Q/read/$m-$n
    [ -s $o/eval_summary.json ] && { echo "SKIP read $m-$n (done)"; continue; }
    [ -e $o ] && fail "read $m-$n started before and did not finish: no second read without the Dean"
    [ $(date +%s) -lt $READ_STOP ] || fail "read $m-$n would start after Dec 13 06:00Z"
    budget read-$m-$n 400
    stage "READ $m-$n start"
    timeout 1800 python competition/svg/eval.py --model ${MODEL[$m]} --seed $n --out $o > $L/read-$m-$n.log 2>&1 \
      || { tail -15 $L/read-$m-$n.log | cut -c1-300; fail "read $m-$n"; }
    cp $L/read-$m-$n.log $o/eval.log; echo "$GPU" > $o/gpu.txt; git rev-parse HEAD > $o/COMMIT
    grep -v Warning $L/read-$m-$n.log | tail -2 | cut -c1-300
    upload $o read/$m-$n
  done
done
stage "READS done"

# Guard per anchor seed: base and adapter on the same items in one process
for s in 0 1 2; do
  g=$Q/guard/anchor-s$s
  [ -s $g/adapter.json ] && { echo "SKIP guard s$s (done)"; continue; }
  budget guard-s$s 1800
  stage "GUARD s$s start"
  timeout 5400 python competition/svg/general_check.py run --adapter $Q/anchor-s$s/warmup/train/checkpoint-2400 --out $g > $L/guard-s$s.log 2>&1
  rc=$?; [ -s $g/adapter.json ] || { tail -15 $L/guard-s$s.log | cut -c1-300; fail "guard s$s rc $rc"; }
  echo "GUARD s$s rc $rc (1 = an area dropped)"; grep -A6 '^area' $L/guard-s$s.log
  cp $L/guard-s$s.log $g/guard.log; echo "$GPU" > $g/gpu.txt; git rev-parse HEAD > $g/COMMIT
  upload $g guard/anchor-s$s
done
python - $Q/guard <<'PY'
import json, sys
from pathlib import Path
sides = {p.parent.name: {r["id"]: r["score"] for r in json.load(open(p))["items"]} for p in sorted(Path(sys.argv[1]).glob("*/base.json"))}
first = next(iter(sides.values()))
for name, s in sides.items():
    print("BASE SIDE", name, "differs from", next(iter(sides)), "on", sum(s[i] != first[i] for i in first), "of", len(first), "items")
PY
stage "QA_DONE"
