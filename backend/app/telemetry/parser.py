"""Parse and validate a telemetry CSV (pure function, no DB).

Rules: missing or invalid values are kept as invalid readings (never converted to zero);
rows with unparseable or duplicate timestamps are rejected and reported; timestamps are
normalised to UTC (naive timestamps are assumed to be UTC) and sorted.
"""
import io
import math
from datetime import datetime

import pandas as pd
from pydantic import BaseModel

from app.telemetry.sensors import SENSORS, TIMESTAMP_COLUMN


class TelemetryValidationError(ValueError):
    """The file cannot be used at all (e.g. no timestamp column or no known sensor)."""


class ReadingRecord(BaseModel):
    timestamp: datetime
    sensor_name: str
    value: float | None
    unit: str
    source_row_number: int  # CSV line number (header = line 1)
    is_valid: bool
    validation_message: str | None = None


class RowError(BaseModel):
    source_row_number: int
    reason: str


class ParsedTelemetry(BaseModel):
    readings: list[ReadingRecord]
    row_errors: list[RowError]
    unknown_columns: list[str]
    rows_total: int
    rows_accepted: int


def _check_value(raw: str, column: str) -> tuple[float | None, str | None]:
    spec = SENSORS[column]
    text = raw.strip()
    if text == "":
        return None, "missing value"
    try:
        value = float(text)
    except ValueError:
        return None, f"non-numeric value '{text[:30]}'"
    if math.isnan(value) or math.isinf(value):
        return None, "non-finite value"
    if not spec.valid_min <= value <= spec.valid_max:
        return None, (f"value {value:g} outside physical range "
                      f"[{spec.valid_min:g}, {spec.valid_max:g}]")
    return value, None


def parse_telemetry_csv(content: bytes) -> ParsedTelemetry:
    try:
        df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    except Exception as exc:  # malformed CSV
        raise TelemetryValidationError(f"Cannot read CSV: {exc}") from exc

    df.columns = [str(c).strip().lower() for c in df.columns]
    if TIMESTAMP_COLUMN not in df.columns:
        raise TelemetryValidationError(f"Missing required column '{TIMESTAMP_COLUMN}'")
    sensor_cols = [c for c in df.columns if c in SENSORS]
    if not sensor_cols:
        raise TelemetryValidationError(
            f"No known sensor columns found. Expected some of: {sorted(SENSORS)}"
        )
    unknown = [c for c in df.columns if c != TIMESTAMP_COLUMN and c not in SENSORS]

    stamps = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce", utc=True, format="ISO8601")
    row_errors: list[RowError] = []
    seen: set[pd.Timestamp] = set()
    keep: list[int] = []
    for i, ts in enumerate(stamps):
        line = i + 2
        if pd.isna(ts):
            row_errors.append(RowError(source_row_number=line, reason="unparseable timestamp"))
        elif ts in seen:
            row_errors.append(RowError(source_row_number=line, reason="duplicate timestamp"))
        else:
            seen.add(ts)
            keep.append(i)

    readings: list[ReadingRecord] = []
    for i in keep:
        ts = stamps.iloc[i].to_pydatetime()
        for col in sensor_cols:
            value, message = _check_value(str(df.iloc[i][col]), col)
            spec = SENSORS[col]
            readings.append(ReadingRecord(
                timestamp=ts, sensor_name=spec.name, value=value, unit=spec.unit,
                source_row_number=i + 2, is_valid=value is not None,
                validation_message=message))
    readings.sort(key=lambda r: (r.timestamp, r.sensor_name))
    return ParsedTelemetry(readings=readings, row_errors=row_errors, unknown_columns=unknown,
                           rows_total=len(df), rows_accepted=len(keep))
