"""Cloudflare R2 upload and URL generation."""

from __future__ import annotations

import datetime as dt
import secrets
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from .config import Settings


class StorageError(RuntimeError):
    """Raised when output persistence cannot be verified."""


@dataclass(frozen=True, slots=True)
class StoredObject:
    key: str
    url: str


def build_object_key(job_id: str | None, now: dt.datetime | None = None) -> str:
    timestamp = now or dt.datetime.now(dt.UTC)
    safe_job_id = "".join(ch for ch in (job_id or "job") if ch.isalnum() or ch in "-_")[:64]
    safe_job_id = safe_job_id or "job"
    token = secrets.token_hex(12)
    return f"clips/{timestamp:%Y/%m}/{safe_job_id}-{token}.mp4"


class R2Storage:
    def __init__(self, settings: Settings, client=None) -> None:
        self.settings = settings
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "s3",
                endpoint_url=settings.r2_endpoint_url,
                aws_access_key_id=settings.r2_access_key_id,
                aws_secret_access_key=settings.r2_secret_access_key,
                region_name="auto",
                config=Config(
                    signature_version="s3v4",
                    retries={"max_attempts": 6, "mode": "standard"},
                ),
            )
        self.client = client

    def upload_verified(self, path: Path, key: str) -> StoredObject:
        expected_size = path.stat().st_size
        if expected_size <= 0:
            raise StorageError("Output file is empty")
        try:
            self.client.upload_file(
                str(path),
                self.settings.r2_bucket,
                key,
                ExtraArgs={"ContentType": "video/mp4"},
            )
            metadata = self.client.head_object(Bucket=self.settings.r2_bucket, Key=key)
        except Exception as exc:
            raise StorageError("Unable to store generated output") from exc
        if int(metadata.get("ContentLength", -1)) != expected_size:
            raise StorageError("Stored output size verification failed")

        if self.settings.r2_public_base_url:
            encoded_key = "/".join(quote(part, safe="") for part in key.split("/"))
            url = f"{self.settings.r2_public_base_url}/{encoded_key}"
        else:
            try:
                url = self.client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.settings.r2_bucket, "Key": key},
                    ExpiresIn=self.settings.r2_presign_ttl_seconds,
                )
            except Exception as exc:
                raise StorageError("Unable to create an output URL") from exc
        return StoredObject(key=key, url=url)
