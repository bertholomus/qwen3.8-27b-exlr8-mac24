#!/usr/bin/env bash
set -euo pipefail

# Launch Qwen3.8-27B EXLR8 bit235 on Apple Silicon via Tessera (tesserax).
# Override defaults with flags or environment variables:
#   MODEL_DIR  local directory holding the bit235 weights
#   HOST       bind host (default: 127.0.0.1)
#   PORT       OpenAI API port (default: 8100)
#   TESSERAX   path to tesserax binary (default: tesserax on PATH, v0.4.16+)
#   Vision is on by default: tesserax loads dense/exlr8-extra-vision.safetensors from MODEL_DIR.
#   --vision-path <file> points at a sidecar stored elsewhere.

MODEL_DIR="${MODEL_DIR:-./models/qwen3.8-27b-exlr8-bit235}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8100}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8-27b}"
TESSERAX="${TESSERAX:-tesserax}"
VISION_PATH="${VISION_PATH:-}"
USE_MTP=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)   MODEL_DIR="$2"; shift 2 ;;
    --host)        HOST="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --vision)      VISION_PATH="${MODEL_DIR}/dense/exlr8-extra-vision.safetensors"; shift ;;
    --vision-path) VISION_PATH="$2"; shift 2 ;;
    --no-mtp)      USE_MTP=0; shift ;;
    -h|--help)
      sed -n '3,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if ! command -v "$TESSERAX" >/dev/null 2>&1; then
  echo "error: '$TESSERAX' not found on PATH. Install from https://github.com/kindlingai/tessera" >&2
  exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "error: model directory '$MODEL_DIR' not found." >&2
  echo "Download weights first:" >&2
  echo "  hf download bertholomus/Qwen3.8-27B-exlr8-bit235 --revision 213f947a61f7406cfea1c11027239fa823d326bf --local-dir '$MODEL_DIR'" >&2
  exit 1
fi

ARGS=(
  --model "$MODEL_DIR"
  serve
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --manifest bit235
  --head-dtype int4_g32
  --kv-dtype fp8
  --max-model-len 262144
  --kv-cache-tokens 262144
  --slots 4
  --max-batch-rows 512
)

if [[ "$USE_MTP" -eq 1 ]]; then
  ARGS+=(--mtp 7 --spec-adaptive)
fi

if [[ -n "$VISION_PATH" ]]; then
  if [[ ! -f "$VISION_PATH" ]]; then
    echo "error: vision weights not found at '$VISION_PATH'" >&2
    exit 1
  fi
  ARGS+=(--vision-path "$VISION_PATH")
fi

exec "$TESSERAX" "${ARGS[@]}"
