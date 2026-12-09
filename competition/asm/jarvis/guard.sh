#!/bin/bash
# The original guard (math, knowledge, instructions, tools; pooled knowledge 1,900) on an adapter, inside the Halo
# image from the repository root: guard.py on the guard code of commit GUARD_COMMIT, base and adapter on this GPU.
# Writes OUT/{base,adapter}-<area>.json and OUT/guard-summary.json (rule PASS or FAIL, both exit 0); a rerun resumes.
# `--overlap ROWS OUT` instead checks training rows against every text of the guard's sources (exit 1 on a hit).
# GUARD_AREAS=a,b scores only those areas and prints their paired change (AREA lines), with no rule: a screen.
# Usage: HF_HOME=... [GUARD_BASE=dir of base-*.json] [GUARD_BATCH=64] [GUARD_AREAS=instructions] bash guard.sh ADAPTER OUT
set -euo pipefail

GUARD_COMMIT=3603ca15019ae34cceda4e0201774d0018430a00
GUARD_TIMEOUT=${GUARD_TIMEOUT:-28800}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
OVERLAP=0
[ "${1:-}" = --overlap ] && { OVERLAP=1; shift; }
TARGET=${1:?usage: guard.sh ADAPTER OUT | guard.sh --overlap ROWS OUT}
OUT=${2:?usage: guard.sh ADAPTER OUT | guard.sh --overlap ROWS OUT}
TARGET=$(readlink -f "$TARGET")
mkdir -p "$OUT"
OUT=$(readlink -f "$OUT")
CODE=$OUT/code-${GUARD_COMMIT:0:8}
SVG=$CODE/competition/svg

if [ ! -f "$CODE/EXTRACTED" ]; then
    git -c safe.directory='*' cat-file -e "$GUARD_COMMIT^{commit}" 2>/dev/null || {
        echo "guard code $GUARD_COMMIT is not in this clone: git fetch origin ft/svg-nemotron" >&2; exit 3; }
    rm -rf "$CODE" && mkdir -p "$CODE"
    git -c safe.directory='*' archive "$GUARD_COMMIT" competition/svg jinja-templates/nemotron-h | tar -x -C "$CODE"
    touch "$CODE/EXTRACTED"
fi
guard() { (cd "$SVG" && PYTHONPATH="$SVG:$ROOT" timeout --kill-after=60 "$1" python "$ROOT/competition/asm/jarvis/guard.py" "${@:2}"); }

if [ $OVERLAP = 1 ]; then
    guard 1800 overlap "$TARGET"
    exit
fi
[ -f "$TARGET/adapter_config.json" ] || { echo "no PEFT adapter in $TARGET" >&2; exit 2; }
if [ -n "${GUARD_BASE:-}" ]; then
    for f in "$GUARD_BASE"/base-*.json; do [ -f "$OUT/$(basename "$f")" ] || cp "$f" "$OUT/"; done
fi
guard "$GUARD_TIMEOUT" run "$OUT" "$TARGET" "${GUARD_BATCH:-64}" ${GUARD_AREAS:+"$GUARD_AREAS"}
if [ -n "${GUARD_AREAS:-}" ]; then
    guard 600 areas "$OUT"
    exit
fi
rm -f "$OUT/guard-summary.json"
guard 600 compare "$OUT" || [ -f "$OUT/guard-summary.json" ]
