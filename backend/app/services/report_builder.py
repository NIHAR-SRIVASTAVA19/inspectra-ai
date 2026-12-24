"""Builds the report content. Almost everything is deterministic (database facts, human-reviewed
findings, stored telemetry numbers). Only two narrative parts - summary and follow-up actions -
are written by the LLM, through the same validated, cited answer service used by chat."""
import re
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import DocumentChunk, EvidenceFile, Finding, Inspection, Message
from app.repositories import conversations as conversation_repo
from app.repositories import evidence as evidence_repo
from app.repositories import findings as findings_repo
from app.repositories import telemetry as telemetry_repo
from app.retrieval.chroma_store import VectorStore
from app.retrieval.text_retriever import RetrievedChunk, retrieve_documents
from app.schemas.llm import AnswerResult
from app.schemas.provenance import EvidenceItem, EvidenceKind, Provenance
from app.schemas.report import (
    AssetInfo,
    EvidenceRef,
    InspectionReport,
    ReportMetadata,
    ReportSection,
    ReportStatement,
    SupportingFile,
)
from app.schemas.telemetry import AnalysisResultOut
from app.services import metrics
from app.services.answer_service import generate_answer
from app.services.embedding_service import EmbeddingService
from app.services.evidence_checker import CHAT_MESSAGE
from app.services.evidence_context import build_evidence, telemetry_text
from app.services.findings import COUNTS_FOR_REPORT
from app.services.llm_service import LLMService

MAX_HISTORY_FILES = 5
MAX_SIGNAL_REFS = 5
MAX_HISTORY_PASSAGES = 3
HISTORY_SECTION = re.compile(r"find|incident|cause|action|follow|observ|wear|fault",
                             re.IGNORECASE)
SUMMARY_QUESTION = ("Summarise this inspection in two to four short statements, using only "
                    "the confirmed findings and telemetry results.")
FOLLOW_UP_QUESTION = ("What follow-up actions does the manual recommend for the confirmed "
                      "findings? Cover each finding the manual addresses, including any "
                      "replacement procedure. Paraphrase the relevant steps.")


def _ref(source_type: str, source_id: UUID, label: str) -> EvidenceRef:
    return EvidenceRef(source_type=source_type, source_record_id=source_id, label=label)


def _finding_refs(f: Finding) -> list[EvidenceRef]:
    return [_ref(e.source_type, e.source_record_id, e.label) for e in f.evidence]


def _finding_evidence_item(key: str, f: Finding) -> EvidenceItem:
    return EvidenceItem(key=key, kind=EvidenceKind.FINDING, source_id=f.id,
                        label=f"finding: {f.title}", text=f"{f.title}. {f.description}")


def _narrative(result: AnswerResult) -> list[ReportStatement]:
    by_key = {e.key: e for e in result.evidence}
    return [ReportStatement(
        text=s.text, provenance=Provenance.LLM_INTERPRETATION,
        evidence_refs=[_ref(by_key[k].kind.value, by_key[k].source_id, by_key[k].label)
                       for k in s.evidence_keys]) for s in result.statements]


def _history_statements(db: Session, inspection: Inspection) -> list[ReportStatement]:
    """Past reports for this asset, quoted from the passages that say what happened (no LLM)."""
    rows = db.execute(
        select(DocumentChunk, EvidenceFile)
        .join(EvidenceFile, EvidenceFile.id == DocumentChunk.evidence_id)
        .join(Inspection, Inspection.id == EvidenceFile.inspection_id)
        .where(Inspection.asset_id == inspection.asset_id,
               EvidenceFile.document_role == "historical_report")
        .order_by(EvidenceFile.file_name, DocumentChunk.chunk_index)).all()
    by_file: dict[str, list[tuple[DocumentChunk, EvidenceFile]]] = {}
    seen: set[tuple[str, str]] = set()  # one file may sit in several inspections of an asset
    for chunk, ev in rows:
        if (ev.file_name, chunk.chunk_text) in seen:
            continue
        seen.add((ev.file_name, chunk.chunk_text))
        by_file.setdefault(ev.file_name, []).append((chunk, ev))
    out: list[ReportStatement] = []
    for name, chunks in list(by_file.items())[:MAX_HISTORY_FILES]:
        key = [c for c in chunks if c[0].chunk_index > 0
               and HISTORY_SECTION.search(c[0].section or "")]
        for chunk, _ in key[:MAX_HISTORY_PASSAGES] or chunks[:1]:
            where = f"p.{chunk.page_number}" + (f", {chunk.section}" if chunk.section else "")
            out.append(ReportStatement(
                text=f"{name} ({where}): {chunk.chunk_text[:300].strip()}",
                provenance=Provenance.OBSERVED,
                evidence_refs=[_ref(EvidenceKind.DOCUMENT_CHUNK.value, chunk.id,
                                    f"{name}, {where}")]))
    return out


def _signal(text: str, messages: list[Message]) -> ReportStatement:
    cited = messages[:MAX_SIGNAL_REFS]
    return ReportStatement(
        text=text, provenance=Provenance.ML_SIGNAL,
        evidence_refs=[_ref(CHAT_MESSAGE, m.id, "inspector message") for m in cited])


def _average(values: list[float | None]) -> str:
    known = [v for v in values if v is not None]
    return f"{sum(known) / len(known):.0%}" if known else "unknown"


def _model_signals(db: Session, inspection_id: UUID) -> list[ReportStatement]:
    """What the two models reported about the inspector's messages (no LLM). These are
    predictions about the conversation, never facts about the equipment."""
    threshold = get_settings().ser_min_confidence
    intents: dict[str, list[Message]] = {}
    emotions: dict[str, list[Message]] = {}
    for m in conversation_repo.user_messages(db, inspection_id):
        if m.intent_label:
            intents.setdefault(m.intent_label, []).append(m)
        if m.emotion_label and (m.emotion_confidence or 0.0) >= threshold:
            emotions.setdefault(m.emotion_label, []).append(m)
    out = [_signal(
        f"Intent classifier: {label.replace('_', ' ')} predicted for {len(ms)} "
        f"message(s), average confidence {_average([m.intent_confidence for m in ms])}.", ms)
        for label, ms in sorted(intents.items())]
    out += [_signal(
        f"Speech emotion model: '{label}' heard in {len(ms)} voice turn(s), average "
        f"confidence {_average([m.emotion_confidence for m in ms])}. Uncertain tone hint "
        "only; it says nothing about the equipment or its severity.", ms)
        for label, ms in sorted(emotions.items())]
    return out


def build_report(
    db: Session, inspection: Inspection, version: int, generated_by: str, llm: LLMService,
    embedder: EmbeddingService, vectors: VectorStore,
) -> InspectionReport:
    now = datetime.now(UTC)
    all_findings = findings_repo.list_for_inspection(db, inspection.id)
    confirmed = [f for f in all_findings if f.status in COUNTS_FOR_REPORT]
    pending = [f for f in all_findings if f.status == "pending_review"]
    analyses = [AnalysisResultOut.model_validate(a)
                for a in telemetry_repo.list_analysis(db, inspection.id)]
    files = evidence_repo.list_for_inspection(db, inspection.id)
    asset = inspection.asset

    # --- deterministic sections -------------------------------------------------------
    observations = [ReportStatement(
        text=f"{f.title}: {f.description}" + (f" (severity set by inspector: {f.severity})"
                                              if f.severity else ""),
        provenance=Provenance.HUMAN_CONFIRMED, evidence_refs=_finding_refs(f),
        finding_id=f.id) for f in confirmed]
    telemetry_statements = [ReportStatement(
        text=telemetry_text(a), provenance=Provenance.OBSERVED,
        evidence_refs=[_ref(EvidenceKind.TELEMETRY_ANALYSIS.value, a.id,
                            f"telemetry analysis: {a.sensor_name}")]) for a in analyses]
    unresolved = [ReportStatement(
        text=f"Unreviewed suggestion, NOT confirmed: {f.title}: {f.description}",
        provenance=Provenance(f.provenance), evidence_refs=_finding_refs(f), finding_id=f.id)
        for f in pending]

    # --- LLM narrative (validated, cited; may be missing -> report is marked partial) --
    items = [_finding_evidence_item(f"E{i + 1}", f) for i, f in enumerate(confirmed)]
    tele_items = [e.model_copy(update={"key": f"E{len(items) + i + 1}"})
                  for i, e in enumerate(build_evidence(analyses=analyses))]
    summary = generate_answer(llm, SUMMARY_QUESTION, items + tele_items)

    manual_items = _supporting_documents(db, inspection, confirmed, embedder, vectors,
                                         start=len(items) + 1)
    follow_up = generate_answer(llm, FOLLOW_UP_QUESTION, items + manual_items)

    missing = [name for name, r in (("summary", summary), ("follow-up actions", follow_up))
               if r.status != "answered"]
    sections = [
        ReportSection(key="summary", title="Summary", statements=_narrative(summary)),
        ReportSection(key="observations", title="Observations (inspector-confirmed findings)",
                      statements=observations),
        ReportSection(key="telemetry_findings", title="Telemetry findings",
                      statements=telemetry_statements),
        ReportSection(key="model_signals", title="Model signals (intent and emotion)",
                      statements=_model_signals(db, inspection.id)),
        ReportSection(key="historical_references", title="Historical incident references",
                      statements=_history_statements(db, inspection)),
        ReportSection(key="follow_up_actions", title="Follow-up actions",
                      statements=_narrative(follow_up)),
        ReportSection(key="unresolved_items", title="Unresolved items", statements=unresolved),
    ]
    return InspectionReport(
        metadata=ReportMetadata(
            version=version, inspection_code=inspection.inspection_code, title=inspection.title,
            inspector=inspection.inspector_name, inspection_date=inspection.inspection_date,
            inspection_status=inspection.status, generated_at=now, generated_by=generated_by),
        asset=AssetInfo(
            asset_code=asset.asset_code, name=asset.name, asset_type=asset.asset_type,
            manufacturer=asset.manufacturer, model_number=asset.model_number,
            serial_number=asset.serial_number, location=asset.location, status=asset.status),
        sections=sections,
        supporting_files=[SupportingFile(
            file_name=f.file_name, file_type=f.file_type, document_role=f.document_role,
            processing_status=f.processing_status) for f in files],
        system_metrics=metrics.summarize(db, inspection.id).model_dump(),
        is_partial=bool(missing),
        partial_reason=(f"The language model could not produce a validated "
                        f"{' and '.join(missing)}; those sections are left out." if missing
                        else None))


def _supporting_documents(
    db: Session, inspection: Inspection, confirmed: list[Finding], embedder: EmbeddingService,
    vectors: VectorStore, start: int,
) -> list[EvidenceItem]:
    """Manual procedure passages related to the confirmed findings (best effort). Past reports
    already have their own section, so follow-up actions are drawn from the manual only."""
    chunks: dict[UUID, RetrievedChunk] = {}
    try:
        for f in confirmed:
            query = f"Recommended action or procedure: {f.title}. {f.description}"
            for c in retrieve_documents(query, embedder, vectors,
                                        asset_id=inspection.asset_id,
                                        roles=["manual"], k=3):
                chunks.setdefault(c.chunk_id, c)
    except Exception:  # retrieval outage: follow-up section is then omitted, not invented
        return []
    items = build_evidence(chunks=list(chunks.values())[:6])
    return [e.model_copy(update={"key": f"E{start + i}"}) for i, e in enumerate(items)]
