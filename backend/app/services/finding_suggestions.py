"""Suggests findings from the evidence: one for every sensor that left its limits (FR-8).

No model is involved. Each sentence is built from the stored telemetry analysis, so its numbers
are the measured ones, and it links to that analysis. A suggestion is only that: it stays
pending until the inspector confirms, edits or rejects it, and it is never made twice."""
from datetime import datetime
from uuid import UUID

from sqlalchemy.orm import Session

from app.db.models import Finding, Inspection, TelemetryAnalysisResult
from app.repositories import findings as repo
from app.repositories import telemetry as telemetry_repo
from app.schemas.provenance import EvidenceKind, Provenance
from app.services.evidence_checker import resolve_reference
from app.services.findings import create_pending
from app.telemetry.thresholds import Threshold

NAMES = {"temperature_inlet": "Inlet temperature", "temperature_exhaust": "Exhaust temperature",
         "fan_speed": "Fan speed", "power_draw": "Power draw", "humidity": "Humidity"}


def _when(iso: object) -> str:
    return f"{datetime.fromisoformat(str(iso)):%H:%M} UTC"


def describe(a: TelemetryAnalysisResult) -> tuple[str, str] | None:
    """Title and description for a sensor that left its limits; None if it did not."""
    data = a.analysis_data or {}
    listed = data.get("exceedances")
    if not (a.exceedance_count and data.get("threshold") and isinstance(listed, list) and listed):
        return None
    if a.min_value is None or a.max_value is None:
        return None
    limit = Threshold.model_validate(data["threshold"])
    name = NAMES.get(a.sensor_name, a.sensor_name.replace("_", " ").capitalize())
    above = limit.max is not None and a.max_value > limit.max
    below = limit.min is not None and a.min_value < limit.min
    if above and below:
        side, bound = "outside its limits", f"outside {limit.min:g} to {limit.max:g} {limit.unit}"
        worst = f"It ranged from {a.min_value:g} to {a.max_value:g} {limit.unit}."
    elif above:
        side, bound = "above its limit", f"above the limit of {limit.max:g} {limit.unit}"
        worst = f"The highest was {a.max_value:g} {limit.unit} at {_when(data['max_at'])}."
    else:
        side, bound = "below its limit", f"below the limit of {limit.min:g} {limit.unit}"
        worst = f"The lowest was {a.min_value:g} {limit.unit} at {_when(data['min_at'])}."
    first = str(listed[0]["timestamp"])
    count = f"{a.exceedance_count} reading{'s' if a.exceedance_count != 1 else ''}"
    return (f"{name} {side}",
            f"{name} was {bound} in {count}, first at {_when(first)} on {first[:10]}. {worst}")


def suggest_from_telemetry(db: Session, inspection_id: UUID) -> list[Finding]:
    """Add the missing suggestions and return them. A sensor that already has a finding, even a
    rejected one, is left alone."""
    db.get(Inspection, inspection_id, with_for_update=True)  # two clicks must not both add them
    covered = {e.label for f in repo.list_for_inspection(db, inspection_id) for e in f.evidence}
    widest: dict[tuple[UUID, str], TelemetryAnalysisResult] = {}  # not one per analysed window
    for a in telemetry_repo.list_analysis(db, inspection_id):
        key = (a.evidence_id, a.sensor_name)
        if key not in widest or a.exceedance_count > widest[key].exceedance_count:
            widest[key] = a
    made = []
    for a in widest.values():
        text = describe(a)
        source = resolve_reference(db, inspection_id, EvidenceKind.TELEMETRY_ANALYSIS, a.id)
        if text is None or source is None or source.label in covered:
            continue
        made.append(create_pending(db, inspection_id, text[0], text[1], "system",
                                   Provenance.OBSERVED.value, None, [source]))
    return made
