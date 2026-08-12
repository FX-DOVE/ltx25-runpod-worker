"""SSRF-resistant first-frame image downloader."""

from __future__ import annotations

import ipaddress
import socket
import warnings
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from PIL import Image, UnidentifiedImageError

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
_REDIRECT_CODES = {301, 302, 303, 307, 308}


class ImageInputError(ValueError):
    """Raised when a remote first frame is unsafe or invalid."""


def _is_public_ip(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return bool(ip.is_global)


def _validate_url_and_resolve(url: str) -> set[str]:
    parsed = urlparse(url)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in {None, 443}
    ):
        raise ImageInputError("Image URL must use HTTPS on the standard port")

    try:
        answers = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ImageInputError("Image host could not be resolved") from exc
    addresses = {answer[4][0] for answer in answers}
    if not addresses or not all(_is_public_ip(address) for address in addresses):
        raise ImageInputError("Image host resolves to a blocked network")
    return addresses


def _assert_peer_is_approved(response: requests.Response, approved: set[str]) -> None:
    """Fail closed unless the connected peer matches a validated DNS answer."""
    try:
        connection = response.raw._connection  # type: ignore[attr-defined]
        sock = connection.sock
        peer = ipaddress.ip_address(sock.getpeername()[0])
        approved_ips = {ipaddress.ip_address(address) for address in approved}
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        raise ImageInputError("Unable to verify the connected image host") from exc
    if peer not in approved_ips or not peer.is_global:
        raise ImageInputError("Connected image host is not an approved public address")


def download_first_frame(
    url: str,
    destination: Path,
    *,
    max_bytes: int,
    max_pixels: int,
    timeout_seconds: int,
    max_redirects: int,
    session_factory: Callable[[], requests.Session] = requests.Session,
) -> Path:
    current = url
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    session = session_factory()
    session.trust_env = False

    try:
        for redirect_number in range(max_redirects + 1):
            approved = _validate_url_and_resolve(current)
            response = session.get(
                current,
                allow_redirects=False,
                stream=True,
                timeout=(timeout_seconds, timeout_seconds),
                headers={"User-Agent": "ltx25-runpod-worker/1.0"},
            )
            try:
                _assert_peer_is_approved(response, approved)
                if response.status_code in _REDIRECT_CODES:
                    if redirect_number >= max_redirects:
                        raise ImageInputError("Too many image redirects")
                    location = response.headers.get("Location")
                    if not location:
                        raise ImageInputError("Image redirect did not include a location")
                    current = urljoin(current, location)
                    continue
                if response.status_code != 200:
                    raise ImageInputError("Image server returned an unsuccessful response")

                content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
                if content_type not in _ALLOWED_CONTENT_TYPES:
                    raise ImageInputError("Unsupported image content type")
                raw_length = response.headers.get("Content-Length")
                if raw_length:
                    try:
                        declared_length = int(raw_length)
                    except ValueError as exc:
                        raise ImageInputError("Invalid image content length") from exc
                    if declared_length < 0 or declared_length > max_bytes:
                        raise ImageInputError("Image exceeds the maximum download size")

                total = 0
                with temporary.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise ImageInputError("Image exceeds the maximum download size")
                        output.write(chunk)
                if total == 0:
                    raise ImageInputError("Image response was empty")
                break
            finally:
                response.close()
        else:  # pragma: no cover - loop always exits through break/raise
            raise ImageInputError("Too many image redirects")

        previous_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(temporary) as image:
                    image.verify()
                with Image.open(temporary) as image:
                    width, height = image.size
                    if width <= 0 or height <= 0 or width * height > max_pixels:
                        raise ImageInputError("Image dimensions exceed the configured limit")
                    rgb = image.convert("RGB")
                    rgb.save(destination, format="PNG", optimize=True)
        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            raise ImageInputError("Downloaded file is not a safe supported image") from exc
        finally:
            Image.MAX_IMAGE_PIXELS = previous_limit
        return destination
    except requests.RequestException as exc:
        raise ImageInputError("Unable to download first-frame image") from exc
    finally:
        session.close()
        temporary.unlink(missing_ok=True)
