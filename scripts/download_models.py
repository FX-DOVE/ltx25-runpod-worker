#!/usr/bin/env python3
"""Download the allowlisted gated model files and upload them to a Runpod volume."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError
from huggingface_hub import hf_hub_download

from src.model_manifest import HF_REPO_ID, PRODUCTION_MODEL_FILES, validate_manifest

LOGGER = logging.getLogger("download_models")
MIB = 1024 * 1024
MULTIPART_CHUNK_BYTES = 256 * MIB  # Runpod requires each part to remain below 500 MB.


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Populate an existing Runpod network volume with the LTX-2.5 NVFP4 model set."
    )
    parser.add_argument("--volume-id", required=True, help="Network volume ID (S3 bucket name)")
    parser.add_argument("--datacenter", default="US-NC-1")
    parser.add_argument("--prefix", default="models/ltx-2.5")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Replace objects whose size differs")
    return parser


def _safe_prefix(value: str) -> str:
    parts = tuple(part for part in value.strip("/").split("/") if part)
    if not parts or any(part in {".", ".."} for part in parts):
        raise ValueError("prefix must be a safe relative object path")
    return "/".join(parts)


def _s3_client(datacenter: str):
    import boto3

    access_key = os.environ.get("RUNPOD_S3_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("RUNPOD_S3_SECRET_ACCESS_KEY", "").strip()
    if not access_key or not secret_key:
        raise RuntimeError(
            "RUNPOD_S3_ACCESS_KEY_ID and RUNPOD_S3_SECRET_ACCESS_KEY are required"
        )
    endpoint = f"https://s3api-{datacenter.lower()}.runpod.io"
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=datacenter,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 10, "mode": "standard"},
            read_timeout=300,
        ),
    )


def _remote_size(client, bucket: str, key: str) -> int | None:
    try:
        return int(client.head_object(Bucket=bucket, Key=key)["ContentLength"])
    except ClientError as exc:
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = exc.response.get("Error", {}).get("Code")
        if status == 404 or code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def populate(args: argparse.Namespace) -> None:
    validate_manifest()
    prefix = _safe_prefix(args.prefix)
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token and not args.dry_run:
        raise RuntimeError("HF_TOKEN is required for the gated model repository")

    if args.dry_run:
        for item in PRODUCTION_MODEL_FILES:
            LOGGER.info(
                "would upload hf://%s/%s -> s3://%s/%s/%s",
                HF_REPO_ID,
                item.path,
                args.volume_id,
                prefix,
                item.path,
            )
        return

    client = _s3_client(args.datacenter)
    transfer = TransferConfig(
        multipart_threshold=128 * MIB,
        multipart_chunksize=MULTIPART_CHUNK_BYTES,
        max_concurrency=2,
        use_threads=True,
    )

    with tempfile.TemporaryDirectory(prefix="ltx25-models-", dir=args.cache_dir) as directory:
        cache_root = Path(directory)
        for item in PRODUCTION_MODEL_FILES:
            key = f"{prefix}/{item.path}"
            LOGGER.info("downloading %s", item.path)
            local = Path(
                hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename=item.path,
                    token=token,
                    local_dir=cache_root,
                )
            )
            local_size = local.stat().st_size
            if local_size <= 0:
                raise RuntimeError(f"Downloaded file is empty: {item.path}")
            current_size = _remote_size(client, args.volume_id, key)
            if current_size == local_size and not args.force:
                LOGGER.info("verified existing object %s (%d bytes)", item.path, local_size)
                continue
            if current_size is not None and not args.force:
                raise RuntimeError(
                    f"Existing object size differs for {item.path}; "
                    "inspect it or rerun with --force"
                )

            LOGGER.info("uploading %s (%d bytes)", item.path, local_size)
            client.upload_file(
                str(local),
                args.volume_id,
                key,
                Config=transfer,
            )
            uploaded_size = _remote_size(client, args.volume_id, key)
            if uploaded_size != local_size:
                raise RuntimeError(f"Uploaded object failed size verification: {item.path}")
            LOGGER.info("verified %s", item.path)
            try:
                local.unlink()
            except OSError:
                pass


def main() -> int:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        populate(args)
    except Exception as exc:
        LOGGER.error("model population failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
