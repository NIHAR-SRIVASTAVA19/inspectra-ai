"""Provenance labels and evidence references, shared by answers, findings and reports (FR-8)."""
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel


class Provenance(StrEnum):
    OBSERVED = "observed"  # deterministic: document chunk, telemetry result, transcript, frame
    ML_SIGNAL = "ml_signal"  # classical ML output: intent, emotion
    LLM_INTERPRETATION = "llm_interpretation"  # anything the LLM wrote
    HUMAN_CONFIRMED = "human_confirmed"  # only after an inspector confirms or edits


class EvidenceKind(StrEnum):
    DOCUMENT_CHUNK = "document_chunk"
    TELEMETRY_ANALYSIS = "telemetry_analysis"
    TRANSCRIPT_CHUNK = "transcript_chunk"
    ASSET_RECORD = "asset_record"
    INSPECTION_RECORD = "inspection_record"
    FINDING = "finding"  # a confirmed/edited finding (report drafting only)
    VIDEO_FRAME = "video_frame"  # only frames that were interpreted from the real image


class EvidenceItem(BaseModel):
    """One piece of evidence handed to the LLM. `key` ("E1", "E2"...) is what the LLM cites;
    `source_id` is the real database id, so citations can be traced back and checked."""

    key: str
    kind: EvidenceKind
    source_id: UUID
    label: str  # human-readable origin, e.g. "R12 Manual, p.2, 3. Fan failure"
    text: str  # the exact text the LLM may rely on
    timestamp_seconds: float | None = None  # video/transcript position
