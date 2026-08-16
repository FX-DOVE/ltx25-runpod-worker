#!/usr/bin/env bash
set -euo pipefail

visible_gpus="$(python - <<'PY'
import torch
print(torch.cuda.device_count())
PY
)"
if (( visible_gpus < 1 )); then
  echo "LTX-2.3 requires at least one visible CUDA GPU." >&2
  exit 1
fi

for path in "${LTX_CHECKPOINT_PATH}" "${LTX_SPATIAL_UPSAMPLER_PATH}" "${LTX_GEMMA_ROOT}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Required model path is missing: ${path}" >&2
    exit 1
  fi
done

exec python -u handler.py
