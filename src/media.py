from __future__ import annotations

import ipaddress
from pathlib import Path
import socket
from urllib.parse import urljoin, urlparse

import httpx
from PIL import Image, UnidentifiedImageError

from .config import Settings


class UnsafeMediaURL(ValueError):
    pass


def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UnsafeMediaURL("Frame URL must use http or https")
    if parsed.username or parsed.password:
        raise UnsafeMediaURL("Frame URL must not contain credentials")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise UnsafeMediaURL("Frame URL hostname could not be resolved") from exc
    for entry in addresses:
        address = ipaddress.ip_address(entry[4][0].split("%", 1)[0])
        if not address.is_global:
            raise UnsafeMediaURL("Frame URL must resolve only to public IP addresses")


def _validate_peer(response: httpx.Response) -> None:
    stream = response.extensions.get("network_stream")
    if stream is None:
        return
    peer = stream.get_extra_info("server_addr")
    if peer:
        address = ipaddress.ip_address(peer[0].split("%", 1)[0])
        if not address.is_global:
            raise UnsafeMediaURL("Frame URL connected to a non-public IP address")


def _validated_image(path: Path, max_pixels: int) -> None:
    try:
        with Image.open(path) as image:
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise ValueError("Frame image dimensions exceed the allowed limit")
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Frame image must be JPEG, PNG, or WebP")
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Frame content is not a valid image") from exc


def download_image(url: str, destination: Path, settings: Settings, client: httpx.Client | None = None) -> Path:
    owns_client = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(30, connect=10), follow_redirects=False)
    current_url = url
    try:
        for _ in range(4):
            _validate_public_url(current_url)
            with client.stream("GET", current_url, headers={"Accept": "image/jpeg,image/png,image/webp"}) as response:
                _validate_peer(response)
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Frame URL redirect is missing a location")
                    current_url = urljoin(current_url, location)
                    continue
                response.raise_for_status()
                media_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
                if media_type not in {"image/jpeg", "image/png", "image/webp"}:
                    raise ValueError("Frame URL did not return a supported image MIME type")
                declared_size = response.headers.get("content-length")
                if declared_size and int(declared_size) > settings.max_image_bytes:
                    raise ValueError("Frame image exceeds the allowed size")
                destination.parent.mkdir(parents=True, exist_ok=True)
                total = 0
                with destination.open("wb") as output:
                    for chunk in response.iter_bytes(64 * 1024):
                        total += len(chunk)
                        if total > settings.max_image_bytes:
                            raise ValueError("Frame image exceeds the allowed size")
                        output.write(chunk)
                _validated_image(destination, settings.max_image_pixels)
                return destination
        raise ValueError("Frame URL exceeded the redirect limit")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        if owns_client:
            client.close()
