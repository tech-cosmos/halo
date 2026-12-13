#!/usr/bin/env bash
# Score one model on one GPU from the repo root: GSM8K test, the held-out tool calls and the 100 slang questions.
#   bash competition/genz-slang/eval.sh <model: HF repo or local dir> <out.json, relative to the repo root> [seed]
# Serves the model with Halo's published vLLM image (gpt-oss reasoning and tool parsers), then runs replay/eval.py inside it.
# A private model repo needs HF_TOKEN set, or a CLI login under HF_HOME.
set -euo pipefail
MODEL=$1; OUT=$2; SEED=${3:-}
case $OUT in /*) echo "out.json must be relative to the repo root: it is written through the container's /workspace mount"; exit 1;; esac
mkdir -p "$(dirname "$OUT")"
IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1
NAME=genz-eval-$$
HERE=competition/genz-slang
MOUNT=(-v "$(pwd):/workspace" -w /workspace)
[ -d "$MODEL" ] && MOUNT+=(-v "$(realpath "$MODEL"):/model") && MODEL=/model
docker run -d --rm --name "$NAME" --gpus '"device=0"' --ipc=host -e HF_TOKEN -e HF_HOME="${HF_HOME:-/root/.cache/huggingface}" \
  -v "${HF_HOME:-$HOME/.cache/huggingface}:${HF_HOME:-/root/.cache/huggingface}" "${MOUNT[@]}" "$IMAGE" \
  vllm serve "$MODEL" --served-model-name gpt-oss --port 8000 --tensor-parallel-size 1 --moe-backend triton \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-model-len 16384 \
  --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss >/dev/null
trap 'docker stop "$NAME" >/dev/null 2>&1 || true' EXIT
until docker exec "$NAME" python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" 2>/dev/null; do
  docker inspect "$NAME" >/dev/null 2>&1 || { echo "vLLM container exited"; exit 1; }
  sleep 10
done
docker exec -e OSS_SEED="$SEED" -w "/workspace/$HERE/replay" "$NAME" python3 eval.py --base-url http://localhost:8000/v1 --model gpt-oss --out "/workspace/$OUT"
