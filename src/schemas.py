"""Strict request validation for one clip per Runpod job."""

from __future__ import annotations

import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

WIDTH = 1280
HEIGHT = 704
FPS = 24
FRAME_COUNTS = {5: 121, 10: 241}
_ALLOWED_FIELDS = {
    "task",
    "prompt",
    "duration_seconds",
    "seed",
    "image_url",
    "image_strength",
}


class RequestValidationError(ValueError):
    """An invalid client request with a stable machine-readable code."""

    def __init__(self, message: str, code: str = "INVALID_REQUEST") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ClipRequest:
    task: str
    prompt: str
    duration_seconds: int
    seed: int
    image_url: str | None = None
    image_strength: float = 0.8

    @property
    def num_frames(self) -> int:
        return FRAME_COUNTS[self.duration_seconds]


def _validate_image_url(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RequestValidationError("image_url is required for i2v")
    url = value.strip()
    parsed = urlparse(url)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise RequestValidationError(
            "image_url must be an HTTPS URL without embedded credentials"
        )
    return url


def parse_clip_request(payload: Any, prompt_max_chars: int = 6000) -> ClipRequest:
    if not isinstance(payload, Mapping):
        raise RequestValidationError("input must be a JSON object")

    unknown = sorted(set(payload) - _ALLOWED_FIELDS)
    if unknown:
        raise RequestValidationError(f"Unknown input fields: {', '.join(unknown)}")

    task = payload.get("task")
    if task not in {"t2v", "i2v"}:
        raise RequestValidationError("task must be 't2v' or 'i2v'")

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise RequestValidationError("prompt must be a non-empty string")
    prompt = prompt.strip()
    if len(prompt) > prompt_max_chars:
        raise RequestValidationError(
            f"prompt must not exceed {prompt_max_chars} characters"
        )

    duration = payload.get("duration_seconds")
    if isinstance(duration, bool) or duration not in FRAME_COUNTS:
        raise RequestValidationError("duration_seconds must be 5 or 10")

    seed = payload.get("seed")
    if seed is None:
        seed = secrets.randbelow(2**32)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise RequestValidationError("seed must be an integer between 0 and 4294967295")

    strength = payload.get("image_strength", 0.8)
    if isinstance(strength, bool) or not isinstance(strength, int | float):
        raise RequestValidationError("image_strength must be a number")
    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise RequestValidationError("image_strength must be between 0 and 1")

    image_url = payload.get("image_url")
    if task == "i2v":
        image_url = _validate_image_url(image_url)
    elif image_url is not None:
        raise RequestValidationError("image_url is only valid for i2v")
    if task == "t2v" and "image_strength" in payload:
        raise RequestValidationError("image_strength is only valid for i2v")

    return ClipRequest(
        task=task,
        prompt=prompt,
        duration_seconds=duration,
        seed=seed,
        image_url=image_url,
        image_strength=strength,
    )
