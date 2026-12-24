"""Types for the three separate visual concepts (FR-5):
retrieval -> FrameCandidate, interpretation -> FrameInterpretation, grounding -> GroundedClaim."""
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class FrameCandidate(BaseModel):
    """Visual RETRIEVAL result: a frame that is *likely* relevant. The caption is a search aid
    only and must never be shown or used as proof of what the frame contains."""

    frame_id: UUID
    video_id: UUID
    timestamp_seconds: float
    score: float
    retrieval_caption: str
    file_name: str


class VisualAnswer(BaseModel):
    """What the VLM returns when looking at the actual image."""

    description: str
    shows_what_was_asked: bool  # True only if the image itself clearly shows what was asked


class FrameInterpretation(BaseModel):
    """Visual INTERPRETATION result for one frame (the real image was sent to the VLM)."""

    frame_id: UUID
    video_id: UUID
    timestamp_seconds: float
    question: str
    status: Literal["interpreted", "not_interpreted"]
    description: str | None = None
    shows_what_was_asked: bool | None = None
    error: str | None = None


class VisualClaim(BaseModel):
    text: str
    frame_ids: list[UUID] = []


class GroundedClaim(BaseModel):
    """Visual GROUNDING result: a claim tied (or not) to a specific frame + timestamp."""

    text: str
    status: Literal["grounded", "ungrounded"]
    frame_id: UUID | None = None
    video_id: UUID | None = None
    timestamp_seconds: float | None = None
    reason: str | None = None


class GroundingResult(BaseModel):
    claims: list[GroundedClaim]
    any_grounded: bool
    message: str | None = None
