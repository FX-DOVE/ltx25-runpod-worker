#!/usr/bin/env bash
set -euo pipefail

model_root="${MODEL_ROOT:-/runpod-volume/models}"
mkdir -p "${model_root}/ltx-2.3" "${model_root}/gemma-3-12b"
if ! command -v hf >/dev/null 2>&1; then
  echo "Install the Hugging Face CLI first: python -m pip install 'huggingface_hub[cli]'" >&2
  exit 1
fi

hf download Lightricks/LTX-2.3 \
  ltx-2.3-22b-distilled-1.1.safetensors \
  ltx-2.3-spatial-upscaler-x2-1.1.safetensors \
  --local-dir "${model_root}/ltx-2.3"

gemma_repo="${GEMMA_REPO:-Lightricks/gemma-3-12b-it-qat-q4_0-unquantized}"
hf download "${gemma_repo}" \
  --local-dir "${model_root}/gemma-3-12b"

printf 'Prepared LTX-2.3 models under %s\n' "${model_root}"
