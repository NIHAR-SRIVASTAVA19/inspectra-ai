from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.session import get_session
from app.repositories import evidence as evidence_repo
from app.repositories import inspections as inspection_repo
from app.repositories import telemetry as repo
from app.schemas.telemetry import (
    AnalysisResultOut,
    ReadingOut,
    TelemetryAnalyzeRequest,
    TelemetryOut,
)
from app.services import telemetry as service

router = APIRouter(prefix="/inspections/{inspection_id}/telemetry", tags=["telemetry"])


def _inspection_or_404(db: Session, inspection_id: UUID) -> None:
    if inspection_repo.get(db, inspection_id) is None:
        raise HTTPException(404, "Inspection not found")


@router.get("", response_model=TelemetryOut)
def get_telemetry(
    inspection_id: UUID,
    sensor: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = Query(1000, ge=1, le=10000),
    db: Session = Depends(get_session),
) -> TelemetryOut:
    """Readings (filterable, capped by `limit`) plus all stored analysis results."""
    _inspection_or_404(db, inspection_id)
    total, rows = repo.query_readings(db, inspection_id, sensor, start, end, limit)
    return TelemetryOut(
        reading_count=total,
        readings=[ReadingOut.model_validate(r) for r in rows],
        analysis=[AnalysisResultOut.model_validate(a) for a in repo.list_analysis(
            db, inspection_id)],
    )


@router.post("/analyze", response_model=list[AnalysisResultOut])
def analyze(
    inspection_id: UUID,
    request: TelemetryAnalyzeRequest,
    db: Session = Depends(get_session),
) -> list[AnalysisResultOut]:
    """Run time-window statistics + threshold checks on every processed telemetry file."""
    _inspection_or_404(db, inspection_id)
    files = [
        e for e in evidence_repo.list_for_inspection(db, inspection_id)
        if e.file_type == "csv" and e.processing_status == "processed"
    ]
    if not files:
        raise HTTPException(409, "No processed telemetry CSV in this inspection")
    out: list[AnalysisResultOut] = []
    for f in files:
        rows = service.run_analysis(
            db, inspection_id, f.id, request.sensor_names, request.window_start,
            request.window_end)
        out.extend(AnalysisResultOut.model_validate(r) for r in rows)
    return out
