from __future__ import annotations

from pathlib import Path

import pytest

from src.ltx_pipeline import DIMENSIONS, FRAME_COUNTS, LTXGenerationFailed, LTXPipeline
from src.schemas import GenerationInput


def test_frame_counts_match_24_fps_duration() -> None:
    assert FRAME_COUNTS[5] == 121
    assert FRAME_COUNTS[10] == 241
    assert (FRAME_COUNTS[5] - 1) / 24 == 5
    assert (FRAME_COUNTS[10] - 1) / 24 == 10


def test_dimensions_are_divisible_by_64() -> None:
    assert DIMENSIONS == {"16:9": (1024, 576), "9:16": (576, 1024), "1:1": (768, 768)}
    assert all(width % 64 == 0 and height % 64 == 0 for width, height in DIMENSIONS.values())


def test_generate_rejects_empty_output(tmp_path: Path) -> None:
    class FakePipeline:
        def __call__(self, **kwargs):
            return iter(()), object(), kwargs["num_frames"], None

    pipeline = object.__new__(LTXPipeline)
    pipeline._pipeline = FakePipeline()
    pipeline._lock = __import__("threading").Lock()
    pipeline._load = lambda: pipeline._pipeline

    request = GenerationInput(task="t2v", prompt="A scene", duration_seconds=5)
    with pytest.raises(LTXGenerationFailed):
        pipeline.generate(request, None, tmp_path / "out.mp4")
