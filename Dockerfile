# syntax=docker/dockerfile:1.8
ARG CUDA_IMAGE=nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04
FROM ${CUDA_IMAGE} AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG LTX_COMMIT=d151147788a9284cca791edc6ce898007e727fe6
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST=12.0 \
    CUDA_HOME=/usr/local/cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git python3.12 python3.12-dev python3-pip python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu132
RUN git clone https://github.com/Lightricks/LTX-2.git /opt/LTX-2 \
    && git -C /opt/LTX-2 checkout --detach ${LTX_COMMIT} \
    && test "$(git -C /opt/LTX-2 rev-parse HEAD)" = "${LTX_COMMIT}"
RUN python -m pip install /opt/LTX-2/packages/ltx-core /opt/LTX-2/packages/ltx-pipelines \
    && python -m pip install --no-build-isolation /opt/LTX-2/packages/ltx-kernels

WORKDIR /build
COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install .

FROM ${CUDA_IMAGE} AS runtime
ARG DEBIAN_FRONTEND=noninteractive
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    LTX_MODEL_ROOT=/runpod-volume/models/ltx-2.5 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY src ./src
RUN useradd --create-home --uid 10001 worker \
    && chown -R worker:worker /app
USER worker

# Import checks catch missing compiled kernels/shared libraries before accepting jobs.
RUN python -c "import torch, ltx_core, ltx_pipelines, ltx_kernels; from src.handler import handler; print(torch.__version__)"
CMD ["python", "-m", "src.handler"]
