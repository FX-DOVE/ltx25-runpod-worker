"""Validation for generated MP4 files before external upload."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class MediaValidationError(RuntimeError):
    """Raised when generated media is missing required streams or metadata."""


@dataclass(frozen=True, slots=True)
class MediaInfo:
    size_bytes: int
    width: int
    height: int
    duration_seconds: float
    video_codec: str | None
    audio_codec: str | None


def validate_mp4(
    path: Path,
    *,
    expected_width: int,
    expected_height: int,
    expected_duration_seconds: int,
    max_bytes: int,
) -> MediaInfo:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise MediaValidationError("Generated output is missing") from exc
    if size <= 0 or size > max_bytes:
        raise MediaValidationError("Generated output has an invalid size")

    try:
        import av

        with av.open(str(path), mode="r") as container:
            videos = list(container.streams.video)
            audios = list(container.streams.audio)
            if not videos:
                raise MediaValidationError("Generated output has no video stream")
            if not audios:
                raise MediaValidationError("Generated output has no audio stream")
            video = videos[0]
            audio = audios[0]
            if video.width != expected_width or video.height != expected_height:
                raise MediaValidationError("Generated video dimensions are incorrect")
            if container.duration is not None:
                duration = float(container.duration) / float(av.time_base)
            elif video.duration is not None and video.time_base is not None:
                duration = float(video.duration * video.time_base)
            else:
                raise MediaValidationError("Generated output has no usable duration")
            tolerance = max(1.0, expected_duration_seconds * 0.2)
            if abs(duration - expected_duration_seconds) > tolerance:
                raise MediaValidationError("Generated video duration is outside tolerance")
            return MediaInfo(
                size_bytes=size,
                width=video.width,
                height=video.height,
                duration_seconds=duration,
                video_codec=video.codec_context.name,
                audio_codec=audio.codec_context.name,
            )
    except MediaValidationError:
        raise
    except Exception as exc:
        raise MediaValidationError("Generated output is not a readable MP4") from exc
