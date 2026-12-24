"""Retrieval / analysis nodes. They only COLLECT evidence; generation happens later.

Fallback rule (FR-7): if retrieval itself fails we say so and carry on with no evidence;
we never invent content."""
import logging
from collections.abc import Callable
from typing import TypeVar

from app.repositories import telemetry as telemetry_repo
from app.retrieval.text_retriever import RetrievedChunk, retrieve_documents
from app.schemas.provenance import EvidenceItem, EvidenceKind
from app.schemas.telemetry import AnalysisResultOut
from app.schemas.visual import FrameInterpretation
from app.services.evidence_context import build_evidence
from app.services.telemetry import analysis_for_time
from app.services.visual_service import investigate_visual_question
from app.telemetry.sensors import mentioned_sensors
from app.telemetry.time_window import TimeRequest, read_time
from app.workflow.deps import WorkflowDeps
from app.workflow.routing import is_visual_query, refers_to_video
from app.workflow.state import Route, WorkflowState

log = logging.getLogger(__name__)
T = TypeVar("T")
RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"


def _safe(fn: Callable[[], list[T]], warnings: list[str], what: str) -> list[T]:
    try:
        return fn()
    except Exception as exc:  # Chroma / embedding outage must not crash the chat turn
        log.warning("%s failed: %s: %s", what, type(exc).__name__, exc)
        if RETRIEVAL_UNAVAILABLE not in warnings:
            warnings.append(RETRIEVAL_UNAVAILABLE)
        return []


def _relevant(chunks: list[RetrievedChunk], deps: WorkflowDeps) -> list[RetrievedChunk]:
    return [c for c in chunks if c.score >= deps.min_score]


def asset_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    from app.repositories import assets as asset_repo  # noqa: PLC0415
    from app.repositories import inspections as inspection_repo  # noqa: PLC0415

    inspection = inspection_repo.get(deps.db, state["inspection_id"])
    asset = asset_repo.get(deps.db, state["asset_id"])
    assert inspection is not None and asset is not None
    fields = [("name", asset.name), ("type", asset.asset_type),
              ("manufacturer", asset.manufacturer), ("model", asset.model_number),
              ("serial number", asset.serial_number), ("location", asset.location),
              ("status", asset.status)]
    asset_text = f"Asset {asset.asset_code}: " + "; ".join(
        f"{k} {v}" for k, v in fields if v) + "."
    insp_text = (f"Inspection {inspection.inspection_code}: {inspection.title}; "
                 f"inspector {inspection.inspector_name}; status {inspection.status}; "
                 f"date {inspection.inspection_date:%Y-%m-%d}.")
    return {"evidence": [
        EvidenceItem(key="E1", kind=EvidenceKind.ASSET_RECORD, source_id=asset.id,
                     label=f"asset record {asset.asset_code}", text=asset_text),
        EvidenceItem(key="E2", kind=EvidenceKind.INSPECTION_RECORD, source_id=inspection.id,
                     label=f"inspection record {inspection.inspection_code}", text=insp_text),
    ]}


def documents_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    warnings = list(state.get("warnings", []))
    chunks = _relevant(_safe(lambda: retrieve_documents(
        state["query"], deps.embedder, deps.vectors, asset_id=state["asset_id"],
        roles=["manual"], k=deps.k), warnings, "manual retrieval"), deps)
    if not state["availability"]["manuals"]:
        warnings.append("manuals_from_earlier_inspection" if chunks else "no_manuals")
    return {"evidence": build_evidence(chunks=chunks), "warnings": warnings}


def history_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    """Past reports (same asset) + this inspection's transcripts."""
    warnings = list(state.get("warnings", []))
    text = state["query"]
    reports = _safe(lambda: retrieve_documents(
        text, deps.embedder, deps.vectors, asset_id=state["asset_id"],
        roles=["historical_report"], k=deps.k), warnings, "report retrieval")
    transcripts = _safe(lambda: retrieve_documents(
        text, deps.embedder, deps.vectors, inspection_id=state["inspection_id"],
        source_types=["transcript_chunk"], k=2), warnings, "transcript retrieval")
    chunks = sorted(_relevant(reports + transcripts, deps), key=lambda c: c.score,
                    reverse=True)[:deps.k]
    return {"evidence": build_evidence(chunks=chunks), "warnings": warnings}


def frames_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    """Visual questions on any evidence route: retrieve frames, interpret the images, and add
    only frames that show what was asked. Grounding is checked after generation."""
    text = state["query"]
    wanted = refers_to_video(text) or (state["route"] == Route.HISTORY and is_visual_query(text))
    if not (wanted and state["availability"]["video"]):
        return {}
    warnings = list(state.get("warnings", []))
    looked = _safe(lambda: [investigate_visual_question(
        deps.db, text, state["inspection_id"], deps.embedder, deps.vectors, deps.vlm,
        deps.store)], warnings, "frame retrieval")
    interpretations: list[FrameInterpretation] = looked[0][1] if looked else []
    if any(i.status == "not_interpreted" for i in interpretations):
        warnings.append("frames_not_interpreted")
    evidence = list(state.get("evidence", []))
    for item in build_evidence(interpretations=interpretations):
        evidence.append(item.model_copy(update={"key": f"E{len(evidence) + 1}"}))
    return {"evidence": evidence, "interpretations": interpretations, "warnings": warnings}


def _for_time(state: WorkflowState, deps: WorkflowDeps, asked: TimeRequest,
              wanted: list[str]) -> list[AnalysisResultOut]:
    rows = analysis_for_time(deps.db, state["inspection_id"], asked, wanted or None)
    return [AnalysisResultOut.model_validate(r) for r in rows]


def telemetry_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    """Stored deterministic analysis only (+ manual thresholds for context)."""
    warnings = list(state.get("warnings", []))
    rows = telemetry_repo.list_analysis(deps.db, state["inspection_id"])
    wanted = mentioned_sensors(state["query"])
    asked = read_time(state["user_text"]) or read_time(state["query"])
    if asked and asked.unread and rows:
        analyses = []  # never answer for a different period than the one asked about
        warnings.append("time_not_understood")
    elif asked and rows:
        analyses = _for_time(state, deps, asked, wanted)
        if not analyses:
            warnings.append("no_readings_in_window")
    else:
        analyses = [AnalysisResultOut.model_validate(r) for r in rows]
        if wanted:
            analyses = [a for a in analyses if a.sensor_name in wanted]
    if not rows:
        warnings.append("no_telemetry")
    elif wanted and not analyses and not asked:
        warnings.append("no_readings_for_sensor")
    manual = _relevant(_safe(lambda: retrieve_documents(
        state["query"], deps.embedder, deps.vectors, asset_id=state["asset_id"],
        roles=["manual"], k=2), warnings, "manual retrieval"), deps)
    return {"evidence": build_evidence(chunks=manual, analyses=analyses), "warnings": warnings}
