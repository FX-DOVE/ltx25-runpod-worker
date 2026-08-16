ARG CUDA_IMAGE=nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG LTX_COMMIT=fd4ded7f2d88d3da713abcdd4ad41ecc4a9314ca
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    LTX_CHECKPOINT_PATH=/models/ltx-2.3/ltx-2.3-22b-distilled-1.1.safetensors \
    LTX_SPATIAL_UPSAMPLER_PATH=/models/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors \
    LTX_GEMMA_ROOT=/models/gemma-3-12b \
    LTX_OFFLOAD_MODE=none

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        ffmpeg \
        git \
        wget \
        build-essential \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt
RUN git clone https://github.com/Lightricks/LTX-2.git \
    && cd LTX-2 \
    && git checkout "${LTX_COMMIT}" \
    && python3.12 -m pip install --break-system-packages --no-cache-dir uv \
    && uv sync --no-dev

ENV PATH=/opt/LTX-2/.venv/bin:${PATH}
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY scripts /app/scripts
COPY handler.py entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh /app/scripts/prepare_models.sh

CMD ["/app/entrypoint.sh"]
