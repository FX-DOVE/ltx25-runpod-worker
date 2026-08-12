"""Runpod handler: one asynchronous job produces one externally stored clip."""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import ConfigError, Settings
from .image_input import ImageInputError, download_first_frame
from .ltx_runtime import GenerationError, LTXRuntime, RuntimeInitializationError
from .media_validation import MediaValidationError, validate_mp4
from .r2_storage import R2Storage, StorageError, build_object_key
from .schemas import FPS, HEIGHT, WIDTH, RequestValidationError, parse_clip_request

LOGGER = logging.getLogger("ltx25_worker")
_SETTINGS: Settings | None = None
_RUNTIME: LTXRuntime | None = None
_STORAGE: R2Storage | None = None


def configure(
    settings: Settings,
    runtime: LTXRuntime | None = None,
    storage: R2Storage | None = None,
) -> None:
    """Set process-wide dependencies; primarily useful for startup and tests."""
    global _SETTINGS, _RUNTIME, _STORAGE
    _SETTINGS = settings
    _RUNTIME = runtime or LTXRuntime(settings.model_root)
    _STORAGE = storage or R2Storage(settings)


def _dependencies() -> tuple[Settings, LTXRuntime, R2Storage]:
    if _SETTINGS is None or _RUNTIME is None or _STORAGE is None:
        configure(Settings.from_env())
    assert _SETTINGS is not None and _RUNTIME is not None and _STORAGE is not None
    return _SETTINGS, _RUNTIME, _STORAGE


def _error(code: str, message: str, *, retryable: bool = False) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "retryable": retryable}}


def handler(job: Mapping[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    job_id = str(job.get("id") or "job")
    try:
        settings, runtime, storage = _dependencies()
        request = parse_clip_request(job.get("input"), settings.prompt_max_chars)
        with tempfile.TemporaryDirectory(prefix="ltx25-") as directory:
            workdir = Path(directory)
            image_path: Path | None = None
            if request.image_url is not None:
                image_path = download_first_frame(
                    request.image_url,
                    workdir / "first-frame.png",
                    max_bytes=settings.image_max_bytes,
                    max_pixels=settings.image_max_pixels,
                    timeout_seconds=settings.image_timeout_seconds,
                    max_redirects=settings.image_max_redirects,
                )
            output_path = workdir / "output.mp4"
            runtime.generate(request, output_path, image_path)
            media = validate_mp4(
                output_path,
                expected_width=WIDTH,
                expected_height=HEIGHT,
                expected_duration_seconds=request.duration_seconds,
                max_bytes=settings.output_max_bytes,
            )
            key = build_object_key(job_id)
            stored = storage.upload_verified(output_path, key)

        LOGGER.info(
            "job_completed job_id=%s task=%s elapsed_seconds=%.3f output_bytes=%d",
            job_id,
            request.task,
            time.monotonic() - started,
            media.size_bytes,
        )
        return {
            "status": "completed",
            "url": stored.url,
            "object_key": stored.key,
            "seed": request.seed,
            "duration_seconds": request.duration_seconds,
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "audio": True,
            "task": request.task,
        }
    except RequestValidationError as exc:
        return _error(exc.code, str(exc))
    except ImageInputError:
        return _error("INVALID_IMAGE", "The first-frame image could not be accepted")
    except RuntimeInitializationError:
        LOGGER.exception("runtime_initialization_failed job_id=%s", job_id)
        return _error(
            "WORKER_CONFIGURATION",
            "The generation worker is unavailable",
            retryable=True,
        )
    except GenerationError:
        LOGGER.exception("generation_failed job_id=%s", job_id)
        return _error("GENERATION_FAILED", "Video generation failed", retryable=True)
    except MediaValidationError:
        LOGGER.exception("media_validation_failed job_id=%s", job_id)
        return _error("INVALID_OUTPUT", "Generated media failed validation", retryable=True)
    except StorageError:
        LOGGER.exception("storage_failed job_id=%s", job_id)
        return _error(
            "OUTPUT_STORAGE_FAILED",
            "Generated media could not be stored",
            retryable=True,
        )
    except ConfigError:
        LOGGER.exception("configuration_failed job_id=%s", job_id)
        return _error(
            "WORKER_CONFIGURATION",
            "The generation worker is unavailable",
            retryable=True,
        )
    except Exception:
        LOGGER.exception("unexpected_worker_failure job_id=%s", job_id)
        return _error("INTERNAL_ERROR", "An internal worker error occurred", retryable=True)


def main() -> None:
    settings = Settings.from_env()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))
    configure(settings)
    import runpod

    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()
