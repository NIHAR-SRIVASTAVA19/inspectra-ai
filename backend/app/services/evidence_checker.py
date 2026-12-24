"""Resolves a polymorphic evidence reference (source_type + id) to the real record, scoped to
one inspection. This is the single place that decides "does this citation exist?" and is used
by findings and by the report validator (assignment: citations must be verifiable)."""
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.orm import Session

from app.db.models import (
    Asset,
    DocumentChunk,
    EvidenceFile,
    Finding,
    Inspection,
    Message,
    TelemetryAnalysisResult,
    TranscriptChunk,
    VideoFrame,
)
from app.schemas.provenance import EvidenceKind
from app.schemas.telemetry import AnalysisResultOut
from app.services.evidence_context import telemetry_text

CHAT_MESSAGE = "chat_message"  # the inspector's own words (used for findings captured in chat)


@dataclass(frozen=True)
class ResolvedEvidence:
    source_type: str
    source_id: UUID
    label: str
    text: str
    timestamp_seconds: float | None = None


def _file_in_inspection(db: Session, evidence_id: UUID, inspection_id: UUID) -> EvidenceFile | None:
    ev = db.get(EvidenceFile, evidence_id)
    return ev if ev is not None and ev.inspection_id == inspection_id else None


def _asset_document(db: Session, evidence_id: UUID, inspection_id: UUID) -> EvidenceFile | None:
    """A document uploaded to ANY inspection of the same asset (past reports, manuals)."""
    ev = db.get(EvidenceFile, evidence_id)
    here = db.get(Inspection, inspection_id)
    other = db.get(Inspection, ev.inspection_id) if ev else None
    if ev is None or here is None or other is None or other.asset_id != here.asset_id:
        return None
    return ev


def resolve_reference(
    db: Session, inspection_id: UUID, source_type: str, source_id: UUID,
    asset_wide_documents: bool = False,
) -> ResolvedEvidence | None:
    """The record, or None if it does not exist or belongs to a different inspection.
    asset_wide_documents: also accept documents from earlier inspections of the same asset
    (used for historical references in reports)."""
    kind = source_type
    if kind == EvidenceKind.DOCUMENT_CHUNK:
        chunk = db.get(DocumentChunk, source_id)
        if chunk is None:
            return None
        ev = (_asset_document(db, chunk.evidence_id, inspection_id) if asset_wide_documents
              else _file_in_inspection(db, chunk.evidence_id, inspection_id))
        if ev is None:
            return None
        loc = ", ".join(x for x in (f"p.{chunk.page_number}" if chunk.page_number else "",
                                    chunk.section or "") if x)
        return ResolvedEvidence(kind, source_id, ev.file_name + (f", {loc}" if loc else ""),
                                chunk.chunk_text)
    if kind == EvidenceKind.TRANSCRIPT_CHUNK:
        t = db.get(TranscriptChunk, source_id)
        ev = _file_in_inspection(db, t.evidence_id, inspection_id) if t else None
        if t is None or ev is None:
            return None
        return ResolvedEvidence(kind, source_id,
                                f"{ev.file_name} transcript @{t.start_time_seconds:.1f}s",
                                t.chunk_text, t.start_time_seconds)
    if kind == EvidenceKind.VIDEO_FRAME:
        f = db.get(VideoFrame, source_id)
        ev = _file_in_inspection(db, f.evidence_id, inspection_id) if f else None
        if f is None or ev is None:
            return None
        return ResolvedEvidence(kind, source_id,
                                f"{ev.file_name} frame @{f.timestamp_seconds:.1f}s",
                                f.caption or "", f.timestamp_seconds)
    if kind == EvidenceKind.TELEMETRY_ANALYSIS:
        a = db.get(TelemetryAnalysisResult, source_id)
        if a is None or a.inspection_id != inspection_id:
            return None
        return ResolvedEvidence(kind, source_id, f"telemetry analysis: {a.sensor_name}",
                                telemetry_text(AnalysisResultOut.model_validate(a)))
    if kind == EvidenceKind.ASSET_RECORD:
        insp = db.get(Inspection, inspection_id)
        asset = db.get(Asset, source_id)
        if insp is None or asset is None or asset.id != insp.asset_id:
            return None
        return ResolvedEvidence(kind, source_id, f"asset record {asset.asset_code}", asset.name)
    if kind == EvidenceKind.INSPECTION_RECORD:
        insp = db.get(Inspection, source_id)
        if insp is None or insp.id != inspection_id:
            return None
        return ResolvedEvidence(kind, source_id, f"inspection record {insp.inspection_code}",
                                insp.title)
    if kind == EvidenceKind.FINDING:
        fnd = db.get(Finding, source_id)
        if fnd is None or fnd.inspection_id != inspection_id:
            return None
        return ResolvedEvidence(kind, source_id, f"finding: {fnd.title}",
                                f"{fnd.title}. {fnd.description}")
    if kind == CHAT_MESSAGE:
        m = db.get(Message, source_id)
        if m is None or m.role != "user" or m.conversation.inspection_id != inspection_id:
            return None
        return ResolvedEvidence(kind, source_id, "inspector message", m.content)
    return None
