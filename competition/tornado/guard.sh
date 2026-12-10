#!/bin/bash
# The ASM entry's guard (math, knowledge, instructions, tools; pooled knowledge 1,900) on a Gemma 4 adapter, base and
# adapter on this GPU, inside the Halo image from the repository root. The guard code runs as pinned: competition/svg
# of SVG_COMMIT and guard.py of ASM_COMMIT, ported by guard_gemma.py. Writes OUT/{base,adapter}-<area>.json and
# OUT/guard-summary.json (rule PASS or FAIL, both exit 0); a rerun resumes.
# Usage: HF_HOME=... [GUARD_BATCH=32] [GUARD_AREAS=instructions] bash competition/tornado/guard.sh ADAPTER OUT
set -euo pipefail

SVG_COMMIT=3603ca15019ae34cceda4e0201774d0018430a00
ASM_COMMIT=7205ca629b076359d69c2ed59b570f8e16dc9cd7
GUARD_TIMEOUT=${GUARD_TIMEOUT:-14400}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
ADAPTER=$(readlink -f "${1:?usage: guard.sh ADAPTER OUT}")
mkdir -p "${2:?usage: guard.sh ADAPTER OUT}"
OUT=$(readlink -f "$2")
CODE=$OUT/code-${SVG_COMMIT:0:8}-${ASM_COMMIT:0:8}
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no PEFT adapter in $ADAPTER" >&2; exit 2; }

if [ ! -f "$CODE/EXTRACTED" ]; then
    for c in $SVG_COMMIT $ASM_COMMIT; do
        git -c safe.directory='*' cat-file -e "$c^{commit}" 2>/dev/null || {
            echo "guard code $c is not in this clone: git fetch origin ft/svg-nemotron ft/asm-nemotron" >&2; exit 3; }
    done
    rm -rf "$CODE" && mkdir -p "$CODE"
    git -c safe.directory='*' archive "$SVG_COMMIT" competition/svg | tar -x -C "$CODE"
    git -c safe.directory='*' archive "$ASM_COMMIT" competition/asm/jarvis/guard.py | tar -x -C "$CODE"
    touch "$CODE/EXTRACTED"
fi
# guard_gemma.py's own directory comes first on the path, so `eval` is the tornado entry's and not the SVG one's.
guard() {
    (cd "$CODE/competition/svg" && PYTHONPATH="$CODE/competition/svg:$CODE/competition/asm/jarvis:$ROOT" \
        timeout --kill-after=60 "$1" python "$ROOT/competition/tornado/guard_gemma.py" "${@:2}")
}

guard "$GUARD_TIMEOUT" run "$OUT" "$ADAPTER" "${GUARD_BATCH:-32}" ${GUARD_AREAS:+"$GUARD_AREAS"}
if [ -n "${GUARD_AREAS:-}" ]; then
    guard 600 areas "$OUT"
    exit
fi
rm -f "$OUT/guard-summary.json"
guard 600 compare "$OUT" || [ -f "$OUT/guard-summary.json" ]
