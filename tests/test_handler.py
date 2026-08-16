from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import handler as worker
from src.ltx_pipeline import LTXOutput


class FakeLTX:
    def __init__(self) -> None:
        self.request = None
        self.image_path = None

    def generate(self, request, image_path: Path | None, destination: Path):
        self.request = request
        self.image_path = image_path
        destination.write_bytes(b"video-with-audio")
        return LTXOutput(destination, 1024, 576, 121, 12.5)


class FakeStorage:
    def upload_video(self, path: Path, job_id: str):
        assert path.read_bytes() == b"video-with-audio"
        return "ltx-2.3/video.mp4", "https://signed.test/video.mp4"


def test_processes_t2v_and_cleans_temp_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(worker, "settings", replace(worker.settings, work_dir=str(tmp_path)))
    pipeline = FakeLTX()
    result = worker.process_job(
        {"id": "job-1", "input": {"task": "t2v", "prompt": "A sunrise with birdsong", "duration_seconds": 5}},
        ltx_pipeline=pipeline,
        object_storage=FakeStorage(),
    )
    assert result["video_url"] == "https://signed.test/video.mp4"
    assert result["native_audio"] is True
    assert result["frame_count"] == 121
    assert pipeline.image_path is None
    assert list(tmp_path.iterdir()) == []


def test_invalid_input_returns_structured_error() -> None:
    result = worker.process_job({"input": {"task": "i2v", "prompt": "No image"}})
    assert result["error"] == "invalid_input"
