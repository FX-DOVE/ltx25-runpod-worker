# LTX-2.3 Native Audio-Video on RunPod Serverless

A custom RunPod worker for **Lightricks LTX-2.3 22B Distilled 1.1**. One endpoint supports:

- text-to-video with synchronized native audio (`t2v`);
- first-frame image-to-video animation with synchronized native audio (`i2v`);
- 5- or 10-second MP4 output at 24 FPS;
- landscape, portrait, and square output;
- S3-compatible storage with a presigned download URL.

LTX jointly generates video and audio. This worker passes the model's decoded `Audio` object to the official encoder, which muxes H.264 video and AAC stereo audio into one MP4.

## Performance expectations

The production starting point is **one warm H100 80 GB worker** with the distilled two-stage pipeline, substantially reducing the GPU footprint compared with a large multi-GPU video model.

A ten-second output does not guarantee ten-second generation latency. There is no official reproducible benchmark proving that LTX-2.3 can consistently generate a normal-quality ten-second clip in 5–10 seconds. Benchmark your exact image, resolution, container, and GPU. A practical initial expectation is tens of seconds on a warm H100, plus cold startup if no active worker exists.

The endpoint serializes requests within each worker to prevent two jobs from overcommitting VRAM.

## Model artifacts

Use only matching LTX-2.3 components:

- `Lightricks/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors`
- `Lightricks/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors`
- all files from the public `Lightricks/gemma-3-12b-it-qat-q4_0-unquantized` mirror (override `GEMMA_REPO` if you use the gated Google source)

Do not mix LTX-2.3 and LTX-2.5 components.

RunPod currently supports one Hugging Face model reference per endpoint, while this pipeline uses two repositories. The simplest setup is a network volume prepared once:

Run this once in a temporary RunPod Pod with the network volume mounted (not inside a Serverless request):

```bash
python -m pip install "huggingface_hub[cli]"
export HF_TOKEN=YOUR_HUGGING_FACE_TOKEN  # if the repositories require it
export MODEL_ROOT=/runpod-volume/models
bash scripts/prepare_models.sh
```

Then set:

```text
LTX_CHECKPOINT_PATH=/runpod-volume/models/ltx-2.3/ltx-2.3-22b-distilled-1.1.safetensors
LTX_SPATIAL_UPSAMPLER_PATH=/runpod-volume/models/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors
LTX_GEMMA_ROOT=/runpod-volume/models/gemma-3-12b
```

A dedicated combined private Hugging Face repository is another option if you prefer RunPod model caching. Keep the upstream license files and notices when redistributing weights.

## RunPod MCP

The guided installer is:

```bash
npx @runpod/mcp-server@latest add
```

For Claude Code, the explicit setup is:

```bash
claude mcp add runpod --scope user \
  -e RUNPOD_API_KEY=YOUR_RUNPOD_API_KEY \
  -- npx -y @runpod/mcp-server@latest
```

The MCP server manages RunPod infrastructure. It does not build or push the Docker image.

## Local tests

Use an isolated Python environment:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
```

Tests mock the GPU model, image download, and S3 boundaries.

## Build and push

### Automated with GitHub Actions (Recommended)

A GitHub Actions workflow is provided in [`.github/workflows/docker-build-push.yml`](file:///C:/Users/FXDOVE/Desktop/runpodserverless/.github/workflows/docker-build-push.yml).

1. Push your repository to GitHub.
2. In your GitHub repository settings, go to **Settings > Secrets and variables > Actions** and configure:
   - `DOCKERHUB_USERNAME`: Your Docker Hub username (e.g. `fxdove`).
   - `DOCKERHUB_TOKEN`: Your Docker Hub Personal Access Token (PAT).
   - `DOCKERHUB_IMAGE_NAME` *(optional)*: Defaults to `fxdove/ltx-2.3-runpod`.
3. Every push to `main`/`master` or new tag (e.g. `v0.1.0`) triggers the automated test suite, builds the `linux/amd64` Docker image with Buildx layer caching, and publishes it to Docker Hub.
4. You can also trigger the build manually anytime via the **Actions** tab using the **Run workflow** button (`workflow_dispatch`).

### Manual local build

The image pins the official LTX source at commit `fd4ded7f2d88d3da713abcdd4ad41ecc4a9314ca` and installs its frozen dependency lock.

```bash
docker buildx build \
  --platform linux/amd64 \
  -t YOUR_REGISTRY/ltx-2.3-runpod:0.1.0 \
  --load .

docker login YOUR_REGISTRY
docker push YOUR_REGISTRY/ltx-2.3-runpod:0.1.0
```

The default CUDA base is `nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04`. Pin it by digest before production deployment. The model weights are not included in the image.

## Endpoint settings

Start conservatively:

| Setting | Initial value |
|---|---|
| GPUs per worker | `1` |
| GPU type | H100 80 GB |
| Active workers | `0` for testing; `1` for low latency |
| Max workers | `1` |
| Execution timeout | `1800` seconds |
| FlashBoot | enabled |
| Network volume | volume containing `/runpod-volume/models` |

Use BF16 defaults first:

```text
LTX_QUANTIZATION=
LTX_OFFLOAD_MODE=none
```

`LTX_QUANTIZATION=fp8-cast` is available through the pinned official pipeline, but it must be quality- and memory-tested before production. Do not assume it preserves BF16 output exactly.

## Cloudflare R2 configuration

This worker is preconfigured for the `cineforge` bucket in Western Europe:

```env
S3_ENDPOINT_URL=https://5e3ffff9e6e200b628fd7e28fad77a07.r2.cloudflarestorage.com
S3_REGION=auto
S3_BUCKET=cineforge
```

The endpoint must be the account-level URL shown above—do not append `/cineforge`, because the S3 client supplies the bucket separately.

Add only these credentials as RunPod secrets:

```env
S3_ACCESS_KEY_ID=YOUR_R2_ACCESS_KEY_ID
S3_SECRET_ACCESS_KEY=YOUR_R2_SECRET_ACCESS_KEY
```

| Variable | Required | Purpose |
|---|---:|---|
| `S3_ENDPOINT_URL` | preconfigured | Cloudflare R2 account endpoint |
| `S3_REGION` | preconfigured | `auto` for R2 |
| `S3_BUCKET` | preconfigured | `cineforge` |
| `S3_ACCESS_KEY_ID` | yes, secret | R2 access key ID |
| `S3_SECRET_ACCESS_KEY` | yes, secret | R2 secret access key |
| `S3_KEY_PREFIX` | no | Defaults to `ltx-2.3` |
| `PRESIGNED_URL_TTL_SECONDS` | no | Defaults to 86,400 seconds |

Use least-privilege credentials and configure lifecycle deletion if outputs should expire.

## API

Send requests to RunPod's asynchronous `/run` route.

### Text to video with native audio

```bash
curl -X POST \
  "https://api.runpod.ai/v2/ENDPOINT_ID/run" \
  -H "Authorization: Bearer RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  --data @examples/t2v.json
```

Describe both the visuals and desired sounds in `prompt`. For example, mention dialogue, ambience, sound effects, or music explicitly.

### Animate an image with native audio

```bash
curl -X POST \
  "https://api.runpod.ai/v2/ENDPOINT_ID/run" \
  -H "Authorization: Bearer RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  --data @examples/i2v.json
```

`image_url` must be a public HTTP(S) JPEG, PNG, or WebP. The worker rejects private/link-local addresses, embedded URL credentials, unsafe redirects, oversized downloads, decompression bombs, and invalid image content.

`image_strength` ranges from `0.0` to `1.0` and defaults to `0.8`. Higher values preserve the opening image more strongly; lower values allow more visual change. The image is conditioned at frame index zero.

Poll the job:

```bash
curl \
  "https://api.runpod.ai/v2/ENDPOINT_ID/status/JOB_ID" \
  -H "Authorization: Bearer RUNPOD_API_KEY"
```

Successful output:

```json
{
  "video_url": "https://s3.example/signed-url",
  "object_key": "ltx-2.3/job-id-random.mp4",
  "task": "i2v",
  "model": "Lightricks/LTX-2.3",
  "duration_seconds": 10,
  "width": 1024,
  "height": 576,
  "frame_count": 241,
  "fps": 24.0,
  "native_audio": true,
  "aspect_ratio": "16:9",
  "seed": 42,
  "generation_seconds": 31.2
}
```

### Request schema

| Field | Values | Notes |
|---|---|---|
| `task` | `t2v`, `i2v` | Required |
| `prompt` | non-empty string | Include visual and audio direction |
| `duration_seconds` | `5`, `10` | Defaults to 5 |
| `aspect_ratio` | `16:9`, `9:16`, `1:1` | Defaults to 16:9 |
| `seed` | 0–2,147,483,647 | Defaults to 0 |
| `image_url` | public HTTP(S) URL | Required for I2V; forbidden for T2V |
| `image_strength` | 0.0–1.0 | Defaults to 0.8 |

Output dimensions:

- `16:9`: 1024×576
- `9:16`: 576×1024
- `1:1`: 768×768

Five seconds maps to 121 frames; ten seconds maps to 241 frames. Both satisfy LTX's `8n+1` frame requirement at 24 FPS.

## Production safety checklist

1. Review the exact LTX-2.3 license and AUP with counsel.
2. Add authentication, per-user quotas, abuse reporting, and content moderation.
3. Bind downstream users to the model's use restrictions.
4. Clearly disclose AI-generated media where required.
5. Preserve required copyright and attribution notices.
6. Scan the image and use least-privilege S3/Hugging Face credentials.
7. Begin with active workers `0` and max workers `1`.
8. Run one 5-second T2V and one 5-second I2V smoke test.
9. Verify each MP4 has H.264 video and AAC stereo audio with `ffprobe`.
10. Record cold start, warm latency, peak VRAM, and cost before enabling traffic.

## License warning

This is a technical summary, not legal advice. LTX-2.3 uses the **LTX-2 Community License Agreement dated January 5, 2026**.

The license permits remote API/SaaS access subject to its terms, including binding users to use restrictions. Commercial use is generally permitted below US$10 million in aggregated annual revenue; entities at or above that threshold require a paid commercial agreement. A product or service directly competing with or substituting for Lightricks' offerings requires a separate commercial license. Preserve notices, comply with the AUP, disclose synthetic content where required, and follow sanctions/export restrictions.

## References

- [Official LTX-2 repository](https://github.com/Lightricks/LTX-2)
- [LTX-2.3 model and checkpoints](https://huggingface.co/Lightricks/LTX-2.3)
- [LTX-2.3 checkpoint catalog](https://github.com/Lightricks/LTX-2/blob/main/MODELS-LTX-2.3.md)
- [Official distilled pipeline](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-pipelines/src/ltx_pipelines/distilled.py)
- [LTX-2.3 license](https://huggingface.co/Lightricks/LTX-2.3/blob/main/LICENSE)
- [RunPod Serverless workers](https://docs.runpod.io/serverless/workers/overview)
- [RunPod endpoint settings](https://docs.runpod.io/serverless/endpoints/endpoint-configurations)
- [RunPod MCP setup](https://docs.runpod.io/get-started/mcp-servers)
