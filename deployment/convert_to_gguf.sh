#!/usr/bin/env bash
set -euo pipefail

# Convert merged Hugging Face clinical-note model to GGUF F16 and quantize to Q4_K_M.
# Usage:
#   LLAMA_CPP_DIR=/path/to/llama.cpp ./deployment/convert_to_gguf.sh \
#     artifacts/merged_model artifacts/gguf/clinical-notes

MERGED_DIR="${1:-artifacts/merged_model}"
OUT_PREFIX="${2:-artifacts/gguf/clinical-notes}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-../llama.cpp}"

mkdir -p "$(dirname "$OUT_PREFIX")"

F16_GGUF="${OUT_PREFIX}-f16.gguf"
Q4_GGUF="${OUT_PREFIX}-Q4_K_M.gguf"

echo "Using llama.cpp at: $LLAMA_CPP_DIR"
python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
  "$MERGED_DIR" \
  --outfile "$F16_GGUF" \
  --outtype f16

QUANTIZE_BIN="$LLAMA_CPP_DIR/build/bin/llama-quantize"
if [[ ! -x "$QUANTIZE_BIN" ]]; then
  QUANTIZE_BIN="$(command -v llama-quantize || true)"
fi
if [[ -z "$QUANTIZE_BIN" ]]; then
  echo "Error: llama-quantize binary not found. Build llama.cpp first." >&2
  exit 1
fi

"$QUANTIZE_BIN" "$F16_GGUF" "$Q4_GGUF" Q4_K_M

ls -lh "$F16_GGUF" "$Q4_GGUF"
echo "Done: $Q4_GGUF"
