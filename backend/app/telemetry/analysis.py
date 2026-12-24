"""Deterministic telemetry statistics. All numbers shown to users or the LLM come from here
or from stored rows; the LLM never calculates anything."""
from datetime import datetime
from statistics import fmean

from pydantic import BaseModel

from app.telemetry.parser import ReadingRecord
from app.telemetry.thresholds import Threshold

MAX_LISTED_EXCEEDANCES = 50


class Exceedance(BaseModel):
    timestamp: datetime
    value: float
    source_row_number: int


class SensorAnalysis(BaseModel):
    sensor_name: str
    unit: str
    window_start: datetime
    window_end: datetime
    valid_count: int
    invalid_count: int
    min_value: float | None
    max_value: float | None
    mean_value: float | None
    min_at: datetime | None = None  # first reading with the minimum
    max_at: datetime | None = None
    threshold: Threshold | None
    exceedance_count: int
    exceedances: list[Exceedance]  # capped; exceedance_count is always the full count


def analyze_sensor(
    sensor_name: str,
    readings: list[ReadingRecord],
    threshold: Threshold | None,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> SensorAnalysis | None:
    """Analyse one sensor over an inclusive time window. None if the sensor has no readings."""
    in_window = [
        r for r in readings
        if r.sensor_name == sensor_name
        and (window_start is None or r.timestamp >= window_start)
        and (window_end is None or r.timestamp <= window_end)
    ]
    if not in_window:
        return None
    valid = [r for r in in_window if r.is_valid and r.value is not None]
    values = [r.value for r in valid if r.value is not None]
    stamps = [r.timestamp for r in in_window]
    over = [r for r in valid if threshold and r.value is not None
            and threshold.is_exceeded(r.value)]
    return SensorAnalysis(
        sensor_name=sensor_name,
        unit=in_window[0].unit,
        window_start=window_start or min(stamps),
        window_end=window_end or max(stamps),
        valid_count=len(valid),
        invalid_count=len(in_window) - len(valid),
        min_value=min(values) if values else None,
        max_value=max(values) if values else None,
        mean_value=round(fmean(values), 4) if values else None,
        min_at=min(valid, key=lambda r: r.value or 0.0).timestamp if valid else None,
        max_at=max(valid, key=lambda r: r.value or 0.0).timestamp if valid else None,
        threshold=threshold,
        exceedance_count=len(over),
        exceedances=[Exceedance(timestamp=r.timestamp, value=r.value or 0.0,
                                source_row_number=r.source_row_number)
                     for r in over[:MAX_LISTED_EXCEEDANCES]],
    )


def analyze_all(
    readings: list[ReadingRecord],
    thresholds: dict[str, Threshold],
    sensor_names: list[str] | None = None,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> list[SensorAnalysis]:
    names = sensor_names or sorted({r.sensor_name for r in readings})
    results = (analyze_sensor(n, readings, thresholds.get(n), window_start, window_end)
               for n in names)
    return [r for r in results if r is not None]
