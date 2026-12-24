from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.llm import AnswerStatement


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID | None = None


class IntentOut(BaseModel):
    label: str
    confidence: float
    is_fallback: bool
    threshold: float


class EvidenceOut(BaseModel):
    key: str
    kind: str
    source_id: UUID
    label: str
    text: str
    timestamp_seconds: float | None = None
    cited: bool


class FrameOut(BaseModel):
    """A frame the system looked at. Shown to the user even when it could not be interpreted."""

    frame_id: UUID
    video_id: UUID
    timestamp_seconds: float
    status: Literal["interpreted", "not_interpreted"]
    shows_what_was_asked: bool | None = None
    description: str | None = None


class ChatResponse(BaseModel):
    conversation_id: UUID
    message_id: UUID
    answer_status: str
    text: str
    statements: list[AnswerStatement]
    evidence: list[EvidenceOut]
    frames: list[FrameOut]
    intent: IntentOut
    route: str
    warnings: list[str]
    step_timings_ms: dict[str, float]
    total_ms: float
    finding_id: UUID | None = None
    trace_id: str | None = None  # set when this message created a pending finding


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    role: str
    content: str
    input_mode: str
    intent_label: str | None
    intent_confidence: float | None
    emotion_label: str | None = None
    emotion_confidence: float | None = None
    answer_status: str | None
    statements: list[dict[str, object]] | None
    warnings: list[str] | None
    created_at: datetime
    evidence: list["MessageEvidenceOut"] = []


class MessageEvidenceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    evidence_key: str
    source_type: str
    source_record_id: UUID
    label: str
    text: str
    timestamp_seconds: float | None
    cited: bool


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    created_at: datetime
    messages: list[MessageOut]


MessageOut.model_rebuild()
