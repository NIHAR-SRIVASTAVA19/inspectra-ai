from datetime import datetime
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models import TelemetryAnalysisResult, TelemetryReading


def replace_readings(
    db: Session, evidence_id: UUID, inspection_id: UUID, rows: list[dict[str, object]]
) -> None:
    """Idempotent: re-ingesting the same evidence replaces its readings (and stale analysis)."""
    db.execute(delete(TelemetryAnalysisResult).where(
        TelemetryAnalysisResult.evidence_id == evidence_id))
    db.execute(delete(TelemetryReading).where(TelemetryReading.evidence_id == evidence_id))
    db.add_all(
        TelemetryReading(evidence_id=evidence_id, inspection_id=inspection_id, **r) for r in rows
    )


def query_readings(
    db: Session,
    inspection_id: UUID,
    sensor: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 1000,
) -> tuple[int, list[TelemetryReading]]:
    stmt = select(TelemetryReading).where(TelemetryReading.inspection_id == inspection_id)
    if sensor:
        stmt = stmt.where(TelemetryReading.sensor_name == sensor)
    if start:
        stmt = stmt.where(TelemetryReading.timestamp >= start)
    if end:
        stmt = stmt.where(TelemetryReading.timestamp <= end)
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(
        stmt.order_by(TelemetryReading.timestamp, TelemetryReading.sensor_name).limit(limit)
    )
    return total, list(rows)


def readings_for_evidence(db: Session, evidence_id: UUID) -> list[TelemetryReading]:
    return list(db.scalars(
        select(TelemetryReading).where(TelemetryReading.evidence_id == evidence_id)
    ))


def replace_analysis(
    db: Session, results: list[TelemetryAnalysisResult]
) -> None:
    for r in results:
        db.execute(delete(TelemetryAnalysisResult).where(
            TelemetryAnalysisResult.evidence_id == r.evidence_id,
            TelemetryAnalysisResult.sensor_name == r.sensor_name,
            TelemetryAnalysisResult.window_start == r.window_start,
            TelemetryAnalysisResult.window_end == r.window_end,
        ))
    db.add_all(results)


QUESTION_SCOPE = "question"  # windows computed to answer one chat question


def list_analysis(db: Session, inspection_id: UUID) -> list[TelemetryAnalysisResult]:
    """Analyses of the inspection. Windows computed for a single question are kept (answers
    cite them by ID) but are not listed, so they never leak into reports or later answers."""
    rows = db.scalars(
        select(TelemetryAnalysisResult)
        .where(TelemetryAnalysisResult.inspection_id == inspection_id)
        .order_by(TelemetryAnalysisResult.sensor_name, TelemetryAnalysisResult.window_start)
    )
    return [r for r in rows if (r.analysis_data or {}).get("scope") != QUESTION_SCOPE]


def find_analysis(db: Session, row: TelemetryAnalysisResult) -> TelemetryAnalysisResult | None:
    return db.scalar(select(TelemetryAnalysisResult).where(
        TelemetryAnalysisResult.evidence_id == row.evidence_id,
        TelemetryAnalysisResult.sensor_name == row.sensor_name,
        TelemetryAnalysisResult.window_start == row.window_start,
        TelemetryAnalysisResult.window_end == row.window_end))
