from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas import GenerationInput


def test_t2v_defaults() -> None:
    request = GenerationInput.model_validate({"task": "t2v", "prompt": "A bird takes flight"})
    assert request.duration_seconds == 5
    assert request.aspect_ratio == "16:9"
    assert request.image_strength == 0.8


@pytest.mark.parametrize("duration", [4, 6, 15])
def test_only_five_or_ten_seconds(duration: int) -> None:
    with pytest.raises(ValidationError):
        GenerationInput.model_validate({"task": "t2v", "prompt": "test", "duration_seconds": duration})


def test_i2v_requires_image() -> None:
    with pytest.raises(ValidationError, match="requires image_url"):
        GenerationInput.model_validate({"task": "i2v", "prompt": "test"})


def test_t2v_rejects_image_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        GenerationInput.model_validate({"task": "t2v", "prompt": "test", "image_url": "https://example.com/a.png"})
    with pytest.raises(ValidationError):
        GenerationInput.model_validate({"task": "t2v", "prompt": "test", "unknown": True})


@pytest.mark.parametrize("strength", [-0.1, 1.1])
def test_image_strength_bounds(strength: float) -> None:
    with pytest.raises(ValidationError):
        GenerationInput.model_validate(
            {"task": "i2v", "prompt": "test", "image_url": "https://example.com/a.png", "image_strength": strength}
        )
