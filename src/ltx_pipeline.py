from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any

from .config import Settings
from .schemas import AspectRatio, GenerationInput


FPS = 24.0
FRAME_COUNTS = {5: 121, 10: 241}
DIMENSIONS: dict[AspectRatio, tuple[int, int]] = {
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "1:1": (768, 768),
}


class LTXGenerationFailed(RuntimeError):
    pass


@dataclass(frozen=True)
class LTXOutput:
    path: Path
    width: int
    height: int
    frame_count: int
    generation_seconds: float


class LTXPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline: Any | None = None
        self._lock = threading.Lock()

    def warmup(self) -> None:
        with self._lock:
            self._load()

    def _load(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        for path in (
            self.settings.ltx_checkpoint_path,
            self.settings.ltx_spatial_upsampler_path,
            self.settings.ltx_gemma_root,
        ):
            if not Path(path).exists():
                raise RuntimeError(f"Required LTX model path does not exist: {path}")

        try:
            from ltx_pipelines.distilled import DistilledPipeline
            from ltx_pipelines.utils.model_paths import ModelPaths
            from ltx_pipelines.utils.quantization_factory import QuantizationKind
            from ltx_pipelines.utils.types import OffloadMode
        except ImportError as exc:
            raise RuntimeError("The official LTX pipeline packages are not installed") from exc

        quantization = None
        if self.settings.ltx_quantization:
            try:
                kind = QuantizationKind(self.settings.ltx_quantization)
            except ValueError as exc:
                raise RuntimeError(f"Unsupported LTX quantization: {self.settings.ltx_quantization}") from exc
            quantization = kind.to_policy(self.settings.ltx_checkpoint_path)

        try:
            offload_mode = OffloadMode(self.settings.ltx_offload_mode)
        except ValueError as exc:
            raise RuntimeError(f"Unsupported LTX offload mode: {self.settings.ltx_offload_mode}") from exc

        model_paths = ModelPaths.from_monolith(
            self.settings.ltx_checkpoint_path,
            self.settings.ltx_gemma_root,
        )
        self._pipeline = DistilledPipeline(
            model_paths=model_paths,
            spatial_upsampler_path=self.settings.ltx_spatial_upsampler_path,
            loras=[],
            quantization=quantization,
            offload_mode=offload_mode,
        )
        return self._pipeline

    def generate(self, request: GenerationInput, image_path: Path | None, destination: Path) -> LTXOutput:
        width, height = DIMENSIONS[request.aspect_ratio]
        frame_count = FRAME_COUNTS[request.duration_seconds]

        with self._lock:
            pipeline = self._load()
            try:
                import torch
                from ltx_core.model.video_vae import get_video_chunks_number
                from ltx_pipelines.utils.args import ImageConditioningInput
                from ltx_pipelines.utils.media_io import encode_video

                images = []
                if image_path is not None:
                    images.append(
                        ImageConditioningInput(
                            path=str(image_path.resolve()),
                            frame_idx=0,
                            strength=request.image_strength,
                            crf=None,
                        )
                    )

                started = time.monotonic()
                with torch.inference_mode():
                    video, audio, resolved_frames, tiling_config = pipeline(
                        prompt=request.prompt,
                        seed=request.seed,
                        height=height,
                        width=width,
                        frame_rate=FPS,
                        images=images,
                        num_frames=frame_count,
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    encode_video(
                        video=video,
                        fps=int(FPS),
                        audio=audio,
                        output_path=str(destination),
                        video_chunks_number=get_video_chunks_number(resolved_frames, tiling_config),
                    )
                elapsed = time.monotonic() - started
            except Exception as exc:
                destination.unlink(missing_ok=True)
                if "out of memory" in str(exc).lower():
                    raise LTXGenerationFailed("LTX generation ran out of GPU memory") from exc
                raise LTXGenerationFailed("LTX generation failed") from exc

        if not destination.is_file() or destination.stat().st_size == 0:
            raise LTXGenerationFailed("LTX did not produce a valid MP4")
        return LTXOutput(destination, width, height, resolved_frames, elapsed)
