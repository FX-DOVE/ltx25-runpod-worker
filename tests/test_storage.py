from __future__ import annotations

from pathlib import Path

from src.config import Settings
from src.storage import S3Storage


class FakeS3:
    def __init__(self) -> None:
        self.upload = None

    def upload_file(self, path, bucket, key, ExtraArgs):
        self.upload = (path, bucket, key, ExtraArgs)

    def generate_presigned_url(self, operation, Params, ExpiresIn):
        assert operation == "get_object"
        assert ExpiresIn == 60
        return f"https://signed.test/{Params['Key']}"


def test_uploads_mp4_and_returns_url(tmp_path: Path) -> None:
    settings = Settings("/models/ltx.safetensors", "/models/up.safetensors", "/models/gemma", None, "none", 1, 1, "/tmp", None, "test", "bucket", "key", "secret", "prefix", 60)
    fake = FakeS3()
    video = tmp_path / "output.mp4"
    video.write_bytes(b"video")
    key, url = S3Storage(settings, fake).upload_video(video, "job/unsafe")
    assert key.startswith("prefix/jobunsafe-")
    assert fake.upload[3] == {"ContentType": "video/mp4"}
    assert url == f"https://signed.test/{key}"
