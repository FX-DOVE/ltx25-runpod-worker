from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

import httpx
import runpod
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import ValidationError

from src.config import get_settings
from src.ltx_pipeline import LTXGenerationFailed, LTXPipeline
from src.media import UnsafeMediaURL, download_image
from src.schemas import GenerationInput, GenerationResult
from src.storage import S3Storage


settings = get_settings()
ltx = LTXPipeline(settings)
storage = S3Storage(settings)


def process_job(job: dict, *, ltx_pipeline=ltx, object_storage=storage) -> dict:
    job_id = str(job.get("id") or "job")
    try:
        request = GenerationInput.model_validate(job.get("input", {}))
    except ValidationError as exc:
        return {"error": "invalid_input", "details": exc.errors(include_url=False, include_input=False)}

    Path(settings.work_dir).mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="ltx-", dir=settings.work_dir))
    try:
        image_path = None
        if request.image_url:
            image_path = download_image(request.image_url, work_dir / "input-image", settings)

        output = ltx_pipeline.generate(request, image_path, work_dir / "output.mp4")
        object_key, video_url = object_storage.upload_video(output.path, job_id)
        return GenerationResult(
            video_url=video_url,
            object_key=object_key,
            task=request.task,
            duration_seconds=request.duration_seconds,
            width=output.width,
            height=output.height,
            frame_count=output.frame_count,
            aspect_ratio=request.aspect_ratio,
            seed=request.seed,
            generation_seconds=output.generation_seconds,
        ).model_dump()
    except (UnsafeMediaURL, ValueError) as exc:
        return {"error": "invalid_media", "message": str(exc)[:500]}
    except LTXGenerationFailed as exc:
        return {"error": "generation_failed", "message": str(exc)[:500]}
    except httpx.HTTPError:
        return {"error": "upstream_failed", "message": "The input image request failed"}
    except (BotoCoreError, ClientError):
        return {"error": "storage_failed", "message": "The generated video could not be stored"}
    except Exception:
        return {"error": "internal_error", "message": "The worker encountered an unexpected error"}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def handler(job: dict) -> dict:
    return process_job(job)


if __name__ == "__main__":
    ltx.warmup()
    runpod.serverless.start({"handler": handler})
