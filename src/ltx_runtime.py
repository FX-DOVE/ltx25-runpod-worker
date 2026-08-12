"""Lazy, process-wide LTX-2.5 NVFP4 runtime."""

from __future__ import annotations

import threading
from pathlib import Path

from .schemas import FPS, HEIGHT, WIDTH, ClipRequest

_TRANSFORMER = "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"
_TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
_VIDEO_VAE = "vae/ltx-2.5-video-vae-bf16.safetensors"
_AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"
_DURATION_HEAD = "model_patches/ltx-2.5-duration-head-bf16.safetensors"
_UPSCALER = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
REQUIRED_MODEL_FILES = (
    _TRANSFORMER,
    _TEXT_ENCODER,
    _VIDEO_VAE,
    _AUDIO_VAE,
    _DURATION_HEAD,
    _UPSCALER,
)


class RuntimeInitializationError(RuntimeError):
    """The GPU/model runtime cannot start safely."""


class GenerationError(RuntimeError):
    """LTX failed to generate or encode a clip."""


class LTXRuntime:
    def __init__(self, model_root: Path) -> None:
        self.model_root = model_root
        self._pipeline = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def _path(self, relative: str) -> Path:
        return self.model_root / relative

    def _verify_files(self) -> None:
        missing = [
            relative
            for relative in REQUIRED_MODEL_FILES
            if not self._path(relative).is_file()
        ]
        if missing:
            raise RuntimeInitializationError(
                "Required LTX model files are missing from the mounted volume"
            )

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        with self._load_lock:
            if self._pipeline is not None:
                return self._pipeline
            self._verify_files()
            try:
                import torch
                from ltx_core.model.video_vae.transformer import DiffVAEMode
                from ltx_pipelines.distilled import DistilledPipeline
                from ltx_pipelines.utils.model_paths import ModelPaths
                from ltx_pipelines.utils.quantization_factory import QuantizationKind
                from ltx_pipelines.utils.types import OffloadMode

                if not torch.cuda.is_available():
                    raise RuntimeInitializationError("A compatible CUDA GPU is required")
                major, _minor = torch.cuda.get_device_capability()
                if major < 12:
                    raise RuntimeInitializationError("NVFP4 inference requires a Blackwell GPU")

                transformer = str(self._path(_TRANSFORMER))
                model_paths = ModelPaths.from_split(
                    transformer_path=transformer,
                    text_encoder_path=str(self._path(_TEXT_ENCODER)),
                    video_vae_path=str(self._path(_VIDEO_VAE)),
                    audio_vae_path=str(self._path(_AUDIO_VAE)),
                    duration_head_path=str(self._path(_DURATION_HEAD)),
                )
                quantization = QuantizationKind.NVFP4_PREQUANT.to_policy(
                    checkpoint_path=transformer
                )
                self._pipeline = DistilledPipeline(
                    model_paths=model_paths,
                    spatial_upsampler_path=str(self._path(_UPSCALER)),
                    loras=(),
                    device=torch.device("cuda"),
                    quantization=quantization,
                    compilation_config=None,
                    offload_mode=OffloadMode.NONE,
                    diffvae_optimization=DiffVAEMode.CHUNKED_EAGER,
                )
            except RuntimeInitializationError:
                raise
            except Exception as exc:
                raise RuntimeInitializationError("Unable to initialize LTX runtime") from exc
        return self._pipeline

    def generate(self, request: ClipRequest, output_path: Path, image_path: Path | None) -> None:
        with self._inference_lock:
            try:
                import torch
                from ltx_core.model.video_vae import AUTO_TILING, get_video_chunks_number
                from ltx_pipelines.utils.args import ImageConditioningInput
                from ltx_pipelines.utils.media_io import encode_video

                images = []
                if image_path is not None:
                    images.append(
                        ImageConditioningInput(
                            path=str(image_path),
                            frame_idx=0,
                            strength=request.image_strength,
                            crf=None,
                        )
                    )
                pipeline = self._load()
                with torch.inference_mode():
                    video, audio, num_frames, tiling_config = pipeline(
                        prompt=request.prompt,
                        seed=request.seed,
                        height=HEIGHT,
                        width=WIDTH,
                        frame_rate=float(FPS),
                        images=images,
                        num_frames=request.num_frames,
                        tiling_config=AUTO_TILING,
                    )
                    encode_video(
                        video=video,
                        fps=FPS,
                        audio=audio,
                        output_path=str(output_path),
                        video_chunks_number=get_video_chunks_number(
                            num_frames, tiling_config
                        ),
                        crf=19,
                        preset="veryfast",
                    )
            except (RuntimeInitializationError, GenerationError):
                raise
            except Exception as exc:
                raise GenerationError("LTX generation failed") from exc
