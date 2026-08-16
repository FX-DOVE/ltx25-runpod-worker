from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


AspectRatio = Literal["16:9", "9:16", "1:1"]
Duration = Literal[5, 10]


class GenerationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    task: Literal["t2v", "i2v"]
    prompt: str = Field(min_length=1, max_length=20_000)
    duration_seconds: Duration = 5
    aspect_ratio: AspectRatio = "16:9"
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    image_url: str | None = Field(default=None, max_length=2_048)
    image_strength: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_task_inputs(self) -> "GenerationInput":
        if self.task == "t2v" and self.image_url:
            raise ValueError("t2v does not accept image_url")
        if self.task == "i2v" and not self.image_url:
            raise ValueError("i2v requires image_url")
        return self


class GenerationResult(BaseModel):
    video_url: str
    object_key: str
    task: Literal["t2v", "i2v"]
    model: str = "Lightricks/LTX-2.3"
    duration_seconds: Duration
    width: int
    height: int
    frame_count: int
    fps: float = 24.0
    native_audio: bool = True
    aspect_ratio: AspectRatio
    seed: int
    generation_seconds: float = Field(ge=0)
