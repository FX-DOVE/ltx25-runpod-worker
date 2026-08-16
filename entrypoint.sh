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

# Auto-resolve model paths if default does not exist
resolve_model_path() {
  local target="$1"
  local var_name="$2"
  if [[ -e "${target}" ]]; then
    return 0
  fi
  for candidate in \
    "/runpod-volume/models/ltx-2.3/$(basename "${target}")" \
    "/runpod-volume/models/ltx-2.5/$(basename "${target}")" \
    "/runpod-volume/models/$(basename "${target}")" \
    "/runpod-volume/$(basename "${target}")" \
    "/models/ltx-2.3/$(basename "${target}")" \
    "/models/$(basename "${target}")"
  do
    if [[ -e "${candidate}" ]]; then
      echo "Auto-discovered ${var_name}: ${candidate}"
      export "${var_name}=${candidate}"
      return 0
    fi
  done
  return 1
}

resolve_model_path "${LTX_CHECKPOINT_PATH:-/models/ltx-2.3/ltx-2.3-22b-distilled-1.1.safetensors}" "LTX_CHECKPOINT_PATH" || true
resolve_model_path "${LTX_SPATIAL_UPSAMPLER_PATH:-/models/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors}" "LTX_SPATIAL_UPSAMPLER_PATH" || true
resolve_model_path "${LTX_GEMMA_ROOT:-/models/gemma-3-12b}" "LTX_GEMMA_ROOT" || true

for path in "${LTX_CHECKPOINT_PATH}" "${LTX_SPATIAL_UPSAMPLER_PATH}" "${LTX_GEMMA_ROOT}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Required model path is missing: ${path}" >&2
    echo "Contents of /runpod-volume:" >&2
    ls -la /runpod-volume 2>/dev/null || true
    echo "Contents of /runpod-volume/models:" >&2
    ls -la /runpod-volume/models 2>/dev/null || true
    exit 1
  fi
done

echo "Starting RunPod worker with:"
echo "  LTX_CHECKPOINT_PATH=${LTX_CHECKPOINT_PATH}"
echo "  LTX_SPATIAL_UPSAMPLER_PATH=${LTX_SPATIAL_UPSAMPLER_PATH}"
echo "  LTX_GEMMA_ROOT=${LTX_GEMMA_ROOT}"

exec python -u handler.py
