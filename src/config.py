from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


@dataclass(frozen=True)
class Settings:
    ltx_checkpoint_path: str
    ltx_spatial_upsampler_path: str
    ltx_gemma_root: str
    ltx_quantization: str | None
    ltx_offload_mode: str
    max_image_bytes: int
    max_image_pixels: int
    work_dir: str
    s3_endpoint_url: str | None
    s3_region: str
    s3_bucket: str
    s3_access_key_id: str
    s3_secret_access_key: str
    s3_key_prefix: str
    presigned_url_ttl_seconds: int

    @classmethod
    def from_env(cls) -> "Settings":
        endpoint = os.getenv(
            "S3_ENDPOINT_URL",
            "https://5e3ffff9e6e200b628fd7e28fad77a07.r2.cloudflarestorage.com",
        ).strip() or None
        quantization = os.getenv("LTX_QUANTIZATION", "").strip() or None
        return cls(
            ltx_checkpoint_path=os.getenv(
                "LTX_CHECKPOINT_PATH",
                "/models/ltx-2.3/ltx-2.3-22b-distilled-1.1.safetensors",
            ),
            ltx_spatial_upsampler_path=os.getenv(
                "LTX_SPATIAL_UPSAMPLER_PATH",
                "/models/ltx-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
            ),
            ltx_gemma_root=os.getenv("LTX_GEMMA_ROOT", "/models/gemma-3-12b"),
            ltx_quantization=quantization,
            ltx_offload_mode=os.getenv("LTX_OFFLOAD_MODE", "none"),
            max_image_bytes=int(os.getenv("MAX_IMAGE_BYTES", str(20 * 1024 * 1024))),
            max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "50000000")),
            work_dir=os.getenv("WORK_DIR", "/tmp/ltx-2.3-jobs"),
            s3_endpoint_url=endpoint,
            s3_region=os.getenv("S3_REGION", "auto"),
            s3_bucket=os.getenv("S3_BUCKET", "cineforge").strip() or "cineforge",
            s3_access_key_id=_required("S3_ACCESS_KEY_ID"),
            s3_secret_access_key=_required("S3_SECRET_ACCESS_KEY"),
            s3_key_prefix=os.getenv("S3_KEY_PREFIX", "ltx-2.3").strip("/"),
            presigned_url_ttl_seconds=int(os.getenv("PRESIGNED_URL_TTL_SECONDS", "86400")),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
