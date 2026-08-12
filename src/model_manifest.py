"""Exact LTX-2.5 production model allowlist and path validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

HF_REPO_ID = "Lightricks/LTX-2.5"


@dataclass(frozen=True, slots=True)
class ModelFile:
    path: str

    def __post_init__(self) -> None:
        candidate = PurePosixPath(self.path)
        if (
            candidate.is_absolute()
            or ".." in candidate.parts
            or not candidate.parts
            or candidate.suffix != ".safetensors"
        ):
            raise ValueError(f"Unsafe model path: {self.path}")

    def local_path(self, root: Path) -> Path:
        root = root.resolve()
        result = root.joinpath(*PurePosixPath(self.path).parts).resolve()
        if root != result and root not in result.parents:
            raise ValueError("Model path escapes its root")
        return result


PRODUCTION_MODEL_FILES = (
    ModelFile("diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors"),
    ModelFile("text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
    ModelFile("vae/ltx-2.5-video-vae-bf16.safetensors"),
    ModelFile("vae/ltx-2.5-audio-vae-bf16.safetensors"),
    ModelFile("model_patches/ltx-2.5-duration-head-bf16.safetensors"),
    ModelFile(
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    ),
)


def validate_manifest() -> None:
    paths = [item.path for item in PRODUCTION_MODEL_FILES]
    if len(paths) != len(set(paths)):
        raise ValueError("Model manifest contains duplicate paths")
    if any("transformer-bf16" in path for path in paths):
        raise ValueError("The production manifest must not include the BF16 transformer")
