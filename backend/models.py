from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class AvatarAsset(BaseModel):
    id: str
    kind: Literal["image", "video", "audio"]
    filename: str
    original_name: str
    rel_path: str
    has_audio: bool = False
    duration: Optional[float] = None
    thumbnail: Optional[str] = None


class Avatar(BaseModel):
    id: str
    name: str
    description: str = ""
    created_at: str
    updated_at: str
    images: list[AvatarAsset] = Field(default_factory=list)
    videos: list[AvatarAsset] = Field(default_factory=list)
    audios: list[AvatarAsset] = Field(default_factory=list)


class EnhancePromptRequest(BaseModel):
    avatar_id: str
    script: str = ""
    direction: str = ""
    mood: str = "auto"
    aspect_ratio: str = "16:9"
    duration: Optional[float] = None
    language: str = "auto"


class ChunkPlan(BaseModel):
    index: int
    script: str
    prompt: str
    duration: float


class EnhancePromptResponse(BaseModel):
    chunks: list[ChunkPlan]
    tag_summary: str
    used_gemini: bool
    style_lock: str = ""


class GenerateRequest(BaseModel):
    avatar_id: str
    title: str = ""
    script: str = ""
    direction: str = ""
    mood: str = "auto"
    custom_prompt: Optional[str] = None
    aspect_ratio: str = "16:9"
    duration: Optional[float] = None
    turbo_mode: bool = True
    steps: Optional[int] = None
    upscale_1080p: bool = False
    use_gemini: bool = True
    seed: Optional[int] = None


class ChunkStatus(BaseModel):
    index: int
    prompt: str
    duration: float
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    progress: float = 0.0
    comfy_prompt_id: Optional[str] = None
    output_file: Optional[str] = None
    error: Optional[str] = None


class GenerationJob(BaseModel):
    id: str
    avatar_id: str
    avatar_name: str
    title: str
    script: str
    direction: str
    aspect_ratio: str
    width: int
    height: int
    turbo_mode: bool
    upscale_1080p: bool
    status: Literal["queued", "planning", "running", "stitching", "completed", "failed"] = "queued"
    progress: float = 0.0
    message: str = "Queued"
    chunks: list[ChunkStatus] = Field(default_factory=list)
    output_video: Optional[str] = None
    thumbnail: Optional[str] = None
    duration: Optional[float] = None
    error: Optional[str] = None
    created_at: str
    updated_at: str
