# LTX-2.5 NVFP4 Runpod worker

A queue-based Runpod Serverless worker that generates one 5- or 10-second 1280×704, 24 FPS LTX-2.5 clip per job, includes native synchronized audio, uploads the MP4 to Cloudflare R2, and returns a URL instead of media bytes.

## Production constraints

- LTX source is pinned to `v1.2.0` commit `d151147788a9284cca791edc6ce898007e727fe6`.
- The official prequantized NVFP4 distilled transformer requires a Blackwell GPU and `ltx-kernels`.
- The intended Runpod pool is `BLACKWELL_96` with one RTX PRO 6000 GPU per worker.
- Submit each movie shot as a separate Runpod `/run` job. Do not package 200 clips into one handler invocation.
- Model weights are not included in the image. They must exist under `/runpod-volume/models/ltx-2.5`.

## API

See `examples/t2v.json` and `examples/i2v.json`. The worker accepts only:

- `task`: `t2v` or `i2v`
- `prompt`: nonblank text
- `duration_seconds`: `5` or `10`
- `seed`: optional unsigned 32-bit integer
- `image_url`: HTTPS URL required for I2V
- `image_strength`: I2V-only value from 0 through 1 (default `0.8`)

Five seconds maps to 121 frames and ten seconds maps to 241 frames. Dimensions and FPS are fixed server-side.

## Local tests

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
pytest
```

The GPU runtime imports Torch and LTX lazily, so request/storage/security unit tests do not need a GPU.

## Populate the model volume

Create a 100 GB Standard Runpod network volume in `US-NC-1`, then create a dedicated Runpod S3 API key. The access key is normally the Runpod user/S3 access ID; the secret is shown once. Export credentials only for this command:

```bash
export HF_TOKEN='hf_read_token'
export RUNPOD_S3_ACCESS_KEY_ID='user_...'
export RUNPOD_S3_SECRET_ACCESS_KEY='rps_...'
python scripts/download_models.py \
  --volume-id YOUR_VOLUME_ID \
  --datacenter US-NC-1
```

Run `--dry-run` first to list the exact six allowlisted files. The script excludes the BF16 transformer, skips already uploaded objects with the correct size, uses multipart parts below Runpod's 500 MB limit, and verifies uploaded object sizes. Clear all three secrets after completion.

## Build and publish

The Dockerfile uses CUDA 13.2/cuDNN on Ubuntu 24.04, installs PyTorch 2.13.0 from the cu132 index, installs LTX Core/Pipelines from the exact source commit, and compiles `ltx-kernels` for compute capability 12.0.

GitHub Actions requires these repository secrets:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN` (scoped write token, not the account password)

The workflow tests and scans source, builds `linux/amd64`, pushes a commit-derived tag plus controlled tags, and scans the pushed image by digest. Deploy the immutable digest shown by the workflow.

## Endpoint runtime variables

Copy `.env.example` values into the new Runpod endpoint. Required values are:

- `R2_ENDPOINT_URL`
- `R2_BUCKET`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`

Set `R2_PUBLIC_BASE_URL` only when the bucket is intentionally reachable through that public/custom domain. Otherwise the worker returns a short-lived presigned URL. Do not add `HF_TOKEN`, Runpod S3 credentials, or Docker credentials to the endpoint.

Recommended endpoint settings:

- Queue endpoint
- GPU pools: `BLACKWELL_96`
- GPUs per worker: 1
- Workers min/max: 0/2
- Scaler: queue delay, target about 4 seconds
- Execution timeout: 600,000 ms
- FlashBoot: enabled
- Network volume: the new LTX-2.5 volume
- Container disk: at least 20 GB for temporary output and runtime overhead

## Paid validation

Run one 5-second T2V job, then one 5-second I2V job, and only then one 10-second T2V job. Verify each object contains both video and audio streams. Record cold/warm startup, generation, encoding and upload timing plus peak VRAM. Stop before the approved $5 validation cap. The target of $4–$5 for 200 ten-second attempts is unverified until real warm benchmarks average roughly 43 seconds per attempt at $2.09/GPU-hour.

## Security notes

The I2V downloader permits HTTPS on port 443 only, validates every redirect and DNS answer, blocks non-global IPv4/IPv6 destinations, limits size/pixels, and verifies image decoding. Deploy egress filtering as defense in depth because application-level DNS rebinding checks cannot replace network policy. Never log signed input URLs or secrets.
