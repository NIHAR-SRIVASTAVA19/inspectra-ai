"""System metrics from stored workflow executions (FR-6): latency, outcomes, fallbacks."""
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import WorkflowExecution


class MetricsSummary(BaseModel):
    turns: int
    errors: int
    answered: int
    refused_insufficient_evidence: int
    clarifications: int
    degraded: int  # LLM unavailable or invalid output
    by_route: dict[str, int]
    latency_ms_avg: float | None
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    step_ms_avg: dict[str, float]
    step_ms_p95: dict[str, float]
    traced_turns: int  # turns that carry a Langfuse trace id
    intent_avg_confidence: float | None  # runtime confidence of the intent classifier
    intent_fallback_rate: float | None  # share of turns that asked for clarification
    input_tokens: int  # LLM and vision tokens, as reported by the provider
    output_tokens: int
    voice: "VoiceMetrics"


class VoiceMetrics(BaseModel):
    turns: int
    e2e_ms_p50: float | None
    e2e_ms_p95: float | None
    stt_ms_avg: float | None
    ser_ms_avg: float | None
    tts_ms_avg: float | None


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def _percentile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    idx = max(0, math.ceil(q * len(sorted_values)) - 1)  # nearest-rank
    return round(sorted_values[idx], 2)


def summarize(db: Session, inspection_id: UUID | None = None) -> MetricsSummary:
    stmt = select(WorkflowExecution)
    if inspection_id:
        stmt = stmt.where(WorkflowExecution.inspection_id == inspection_id)
    rows = list(db.scalars(stmt))
    ok = [r for r in rows if r.status == "success"]
    totals = sorted(r.total_ms for r in ok if r.total_ms is not None)
    status = Counter(r.answer_status for r in ok)
    step_sum: dict[str, float] = {}
    step_n: Counter[str] = Counter()
    for r in ok:
        for name, ms in (r.step_timings_ms or {}).items():
            step_sum[name] = step_sum.get(name, 0.0) + ms
            step_n[name] += 1
    per_step: dict[str, list[float]] = {}
    for r in ok:
        for name, ms in (r.step_timings_ms or {}).items():
            per_step.setdefault(name, []).append(ms)
    confidences = [r.intent_confidence for r in ok if r.intent_confidence is not None]
    voice_rows = [r for r in ok if r.input_mode == "audio"]

    def voice_values(step: str) -> list[float]:
        return [(r.step_timings_ms or {})[step] for r in voice_rows
                if step in (r.step_timings_ms or {})]

    e2e = sorted(voice_values("voice_e2e"))
    voice = VoiceMetrics(
        turns=len(voice_rows), e2e_ms_p50=_percentile(e2e, 0.5), e2e_ms_p95=_percentile(e2e, 0.95),
        stt_ms_avg=_avg(voice_values("stt")), ser_ms_avg=_avg(voice_values("ser")),
        tts_ms_avg=_avg(voice_values("tts")))
    return MetricsSummary(
        turns=len(rows), errors=len(rows) - len(ok), answered=status["answered"],
        refused_insufficient_evidence=status["insufficient_evidence"],
        clarifications=status["clarification"],
        degraded=status["llm_unavailable"] + status["invalid_output"],
        by_route=dict(Counter(r.route for r in ok if r.route)),
        latency_ms_avg=round(sum(totals) / len(totals), 2) if totals else None,
        latency_ms_p50=_percentile(totals, 0.5), latency_ms_p95=_percentile(totals, 0.95),
        step_ms_avg={k: round(step_sum[k] / step_n[k], 2) for k in step_sum},
        step_ms_p95={k: _percentile(sorted(v), 0.95) or 0.0 for k, v in per_step.items()},
        traced_turns=sum(1 for r in rows if r.trace_id),
        intent_avg_confidence=round(sum(confidences) / len(confidences), 3) if confidences
        else None,
        intent_fallback_rate=round(status["clarification"] / len(ok), 3) if ok else None,
        input_tokens=sum(r.input_tokens or 0 for r in rows),
        output_tokens=sum(r.output_tokens or 0 for r in rows),
        voice=voice)


def add_step_timings(db: Session, message_id: UUID, timings_ms: dict[str, float]) -> None:
    """Attach timings measured after the workflow finished (e.g. text-to-speech, voice e2e)."""
    row = db.scalar(select(WorkflowExecution).where(WorkflowExecution.message_id == message_id))
    if row is None:
        return
    row.step_timings_ms = {**(row.step_timings_ms or {}), **timings_ms}
    db.flush()


# ---- offline evaluation results (written by the training / eval scripts) -----------------
ROOT = Path(__file__).resolve().parents[3]


def _load(path: Path) -> dict[str, Any] | None:
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def evaluation_summary() -> dict[str, Any]:
    """Headline numbers from the saved evaluation runs, so the UI shows them without recomputing.
    Anything not produced yet is simply None."""
    intent = _load(ROOT / "backend" / "ml" / "artifacts" / "eval_report.json")
    retrieval = _load(ROOT / "eval" / "results" / "retrieval_gemini.json")
    visual = _load(ROOT / "eval" / "results" / "visual_gemini.json")
    out: dict[str, Any] = {"intent": None, "retrieval": None, "visual": None}
    if intent:
        t = intent["test"]
        out["intent"] = {
            "model": intent["selected_model"], "threshold": intent["threshold"]["value"],
            "test_examples": t["n"], "accuracy": round(t["accuracy"], 3),
            "macro_f1": round(t["macro_f1"], 3),
            "fallback_rate": round(t["fallback_rate_at_threshold"], 3),
            "per_class": {k: {"precision": round(v["precision"], 3),
                              "recall": round(v["recall"], 3), "f1": round(v["f1-score"], 3)}
                          for k, v in t["per_class"].items() if k in t["labels"]}}
    if retrieval:
        out["retrieval"] = {"embedding": retrieval["provider"], "chunks": retrieval["chunks"],
                            "runs": retrieval["runs"], "top1_score": retrieval["top1_score"]}
    if visual:
        out["visual"] = {k: visual[k] for k in (
            "frames_indexed", "frame_retrieval", "grounded_citation_timestamp_correct",
            "interpretation_frame_accuracy", "false_groundings_on_absent_things")}
    return out
