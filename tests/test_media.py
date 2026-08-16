from __future__ import annotations

from io import BytesIO
from pathlib import Path
import socket

import httpx
from PIL import Image
import pytest

from src.config import Settings
from src.media import UnsafeMediaURL, _validate_public_url, download_image


SETTINGS = Settings("/models/ltx.safetensors", "/models/up.safetensors", "/models/gemma", None, "none", 1024 * 1024, 1_000_000, "/tmp", None, "test", "bucket", "key", "secret", "prefix", 60)


def test_rejects_private_address(monkeypatch) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: [(socket.AF_INET, 1, 6, "", ("127.0.0.1", 80))])
    with pytest.raises(UnsafeMediaURL, match="public IP"):
        _validate_public_url("http://example.test/image.png")


def test_downloads_and_validates_png(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: [(socket.AF_INET, 1, 6, "", ("93.184.216.34", 443))])
    data = BytesIO()
    Image.new("RGB", (8, 8)).save(data, format="PNG")

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "image/png"}, content=data.getvalue())

    path = download_image(
        "https://example.test/image.png",
        tmp_path / "image",
        SETTINGS,
        httpx.Client(transport=httpx.MockTransport(respond)),
    )
    assert path.exists()


def test_rejects_wrong_mime(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: [(socket.AF_INET, 1, 6, "", ("93.184.216.34", 443))])

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"not an image")

    with pytest.raises(ValueError, match="MIME"):
        download_image(
            "https://example.test/image.png",
            tmp_path / "image",
            SETTINGS,
            httpx.Client(transport=httpx.MockTransport(respond)),
        )
