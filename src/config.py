"""Environment-backed worker configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


class ConfigError(RuntimeError):
    """Raised when runtime configuration is incomplete or unsafe."""


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be greater than zero")
    return value


def _optional_url(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name, "").strip().rstrip("/")
    if not value:
        return None
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ConfigError(f"{name} must be an HTTPS URL without embedded credentials")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    model_root: Path
    r2_endpoint_url: str
    r2_bucket: str
    r2_access_key_id: str
    r2_secret_access_key: str
    r2_public_base_url: str | None
    r2_presign_ttl_seconds: int
    image_max_bytes: int
    image_max_pixels: int
    image_timeout_seconds: int
    image_max_redirects: int
    output_max_bytes: int
    prompt_max_chars: int
    log_level: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        values = os.environ if env is None else env
        required = {
            "R2_ENDPOINT_URL": values.get("R2_ENDPOINT_URL", "").strip(),
            "R2_BUCKET": values.get("R2_BUCKET", "").strip(),
            "R2_ACCESS_KEY_ID": values.get("R2_ACCESS_KEY_ID", "").strip(),
            "R2_SECRET_ACCESS_KEY": values.get("R2_SECRET_ACCESS_KEY", "").strip(),
        }
        missing = sorted(name for name, value in required.items() if not value)
        if missing:
            raise ConfigError(f"Missing required environment variables: {', '.join(missing)}")

        endpoint = _optional_url(values, "R2_ENDPOINT_URL")
        if endpoint is None:
            raise ConfigError("R2_ENDPOINT_URL is required")

        model_root = Path(
            values.get("LTX_MODEL_ROOT", "/runpod-volume/models/ltx-2.5")
        ).expanduser()
        return cls(
            model_root=model_root,
            r2_endpoint_url=endpoint,
            r2_bucket=required["R2_BUCKET"],
            r2_access_key_id=required["R2_ACCESS_KEY_ID"],
            r2_secret_access_key=required["R2_SECRET_ACCESS_KEY"],
            r2_public_base_url=_optional_url(values, "R2_PUBLIC_BASE_URL"),
            r2_presign_ttl_seconds=_positive_int(values, "R2_PRESIGN_TTL_SECONDS", 3600),
            image_max_bytes=_positive_int(values, "IMAGE_MAX_BYTES", 20 * 1024 * 1024),
            image_max_pixels=_positive_int(values, "IMAGE_MAX_PIXELS", 40_000_000),
            image_timeout_seconds=_positive_int(values, "IMAGE_TIMEOUT_SECONDS", 20),
            image_max_redirects=_positive_int(values, "IMAGE_MAX_REDIRECTS", 3),
            output_max_bytes=_positive_int(values, "OUTPUT_MAX_BYTES", 500 * 1024 * 1024),
            prompt_max_chars=_positive_int(values, "PROMPT_MAX_CHARS", 6000),
            log_level=values.get("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        )
