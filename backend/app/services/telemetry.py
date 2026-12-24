"""Telemetry use-cases: ingest a CSV, run + persist deterministic analysis."""
import json
from datetime import datetime
from uuid import UUID

from sqlalchemy.orm import Session

from app.db.models import EvidenceFile, TelemetryAnalysisResult, TelemetryReading
from app.repositories import telemetry as repo
from app.storage.file_store import FileStore
from app.telemetry.analysis import SensorAnalysis, analyze_all
from app.telemetry.parser import ReadingRecord, parse_telemetry_csv
from app.telemetry.thresholds import load_thresholds
from app.telemetry.time_window import Window, on_day


class NoTelemetryError(ValueError):
    pass


def _to_record(r: TelemetryReading) -> ReadingRecord:
    return ReadingRecord(
        timestamp=r.timestamp, sensor_name=r.sensor_name, value=r.value, unit=r.unit or "",
        source_row_number=r.source_row_number or 0, is_valid=r.is_valid,
        validation_message=r.validation_message)


def _to_row(a: SensorAnalysis, inspection_id: UUID, evidence_id: UUID) -> TelemetryAnalysisResult:
    th = a.threshold
    return TelemetryAnalysisResult(
        inspection_id=inspection_id, evidence_id=evidence_id, sensor_name=a.sensor_name,
        window_start=a.window_start, window_end=a.window_end, min_value=a.min_value,
        max_value=a.max_value, mean_value=a.mean_value,
        threshold_value=(th.max if th and th.max is not None else th.min if th else None),
        exceedance_count=a.exceedance_count,
        analysis_data=json.loads(a.model_dump_json(include={
            "unit", "valid_count", "invalid_count", "threshold", "exceedances",
            "min_at", "max_at"})),
    )


def run_analysis(
    db: Session,
    inspection_id: UUID,
    evidence_id: UUID,
    sensor_names: list[str] | None = None,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> list[TelemetryAnalysisResult]:
    records = [_to_record(r) for r in repo.readings_for_evidence(db, evidence_id)]
    if not records:
        raise NoTelemetryError("No telemetry readings for this evidence")
    analyses = analyze_all(records, load_thresholds(), sensor_names, window_start, window_end)
    rows = [_to_row(a, inspection_id, evidence_id) for a in analyses]
    repo.replace_analysis(db, rows)
    db.commit()
    return rows


def windowed_analysis(
    db: Session, inspection_id: UUID, window: Window, sensor_names: list[str] | None = None,
) -> list[TelemetryAnalysisResult]:
    """Statistics for a clock-time window named in a question, stored so that every number in
    the answer traces to a row. Does not commit: it belongs to the chat turn's transaction."""
    out: list[TelemetryAnalysisResult] = []
    evidence_ids = {r.evidence_id for r in repo.list_analysis(db, inspection_id)}
    for evidence_id in sorted(evidence_ids):
        records = [_to_record(r) for r in repo.readings_for_evidence(db, evidence_id)]
        if not records:
            continue
        day = min(r.timestamp for r in records)
        analyses = analyze_all(records, load_thresholds(), sensor_names,
                               on_day(day, window[0]), on_day(day, window[1]))
        for analysis in analyses:
            row = _to_row(analysis, inspection_id, evidence_id)
            existing = repo.find_analysis(db, row)
            if existing is None:
                row.analysis_data = {**(row.analysis_data or {}), "scope": repo.QUESTION_SCOPE}
                db.add(row)
                db.flush()
            out.append(existing or row)
    return out


def process_csv(db: Session, evidence: EvidenceFile, store: FileStore) -> None:
    """Ingestion processor for csv evidence (registered with the pipeline)."""
    content = store.absolute(evidence.storage_path).read_bytes()
    parsed = parse_telemetry_csv(content)
    repo.replace_readings(
        db, evidence.id, evidence.inspection_id,
        [r.model_dump() for r in parsed.readings])
    db.flush()

    # keep an ingestion error log next to the original (artefact, not in the DB)
    artefact = store.absolute(evidence.storage_path).parent.parent / "artifacts"
    artefact.mkdir(parents=True, exist_ok=True)
    (artefact / "ingestion_errors.json").write_text(json.dumps({
        "rows_total": parsed.rows_total, "rows_accepted": parsed.rows_accepted,
        "row_errors": [e.model_dump() for e in parsed.row_errors],
        "unknown_columns": parsed.unknown_columns,
        "invalid_values": sum(1 for r in parsed.readings if not r.is_valid),
    }, indent=2), encoding="utf-8")

    if parsed.rows_accepted == 0:
        raise ValueError("No usable rows in CSV (all timestamps invalid)")
    run_analysis(db, evidence.inspection_id, evidence.id)  # default analysis, whole range
