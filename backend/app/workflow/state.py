"""Typed workflow state (TS-1) and routes."""
from enum import StrEnum
from typing import TypedDict
from uuid import UUID

from app.schemas.llm import AnswerResult
from app.schemas.provenance import EvidenceItem
from app.schemas.visual import FrameInterpretation
from app.services.finding_capture import FindingDraft
from app.workflow.conversation import ChatMessage
from ml.inference import IntentPrediction

# Steps that run in parallel with others: shown in timings but not added into the total.
PARALLEL_STEPS = frozenset({"ser"})


def total_ms(timings: dict[str, float]) -> float:
    return round(sum(v for k, v in timings.items() if k not in PARALLEL_STEPS), 2)


class Route(StrEnum):
    ASSET_INFO = "asset_info"
    DOCUMENTS = "documents"  # manuals: explanations and procedures
    HISTORY = "history"  # past reports + video transcripts + (visual) frames
    TELEMETRY = "telemetry"
    FINDING = "finding"
    REPORT = "report"
    GENERAL = "general"
    CLARIFY = "clarify"


class WorkflowState(TypedDict, total=False):
    trace_id: str  # Langfuse trace of this turn (also stored on workflow_executions)
    # inputs
    inspection_id: UUID
    asset_id: UUID
    conversation_id: UUID
    input_mode: str
    user_text: str
    emotion_label: str | None  # tone hint only (voice, M12)
    emotion_confidence: float | None
    emotion_usable: bool  # only a usable (confident enough) emotion may reach the prompt
    # computed
    messages: list[ChatMessage]  # earlier turns of this conversation, oldest first
    query: str  # user_text, completed with the earlier question when it is a follow-up
    availability: dict[str, bool]
    intent: IntentPrediction
    route: Route
    evidence: list[EvidenceItem]
    interpretations: list[FrameInterpretation]
    answer: AnswerResult | None
    final_text: str
    answer_status: str
    warnings: list[str]
    step_timings: dict[str, float]  # milliseconds per step
    finding_draft: FindingDraft
    finding_id: UUID
    message_id: UUID  # the assistant message
    user_message_id: UUID
