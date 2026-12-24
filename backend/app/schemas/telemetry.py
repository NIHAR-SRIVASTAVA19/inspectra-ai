from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, model_validator


class ReadingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    evidence_id: UUID
    timestamp: datetime
    sensor_name: str
    value: float | None
    unit: str | None
    source_row_number: int | None
    is_valid: bool
    validation_message: str | None


class AnalysisResultOut(BaseModel):
    """Stored analysis result. This is what the workflow/LLM is allowed to quote."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    inspection_id: UUID
    evidence_id: UUID
    sensor_name: str
    window_start: datetime | None
    window_end: datetime | None
    min_value: float | None
    max_value: float | None
    mean_value: float | None
    threshold_value: float | None
    exceedance_count: int
    analysis_data: dict[str, object] | None
    created_at: datetime


class TelemetryAnalyzeRequest(BaseModel):
    sensor_names: list[str] | None = None
    window_start: datetime | None = None
    window_end: datetime | None = None

    @model_validator(mode="after")
    def _window_order(self) -> "TelemetryAnalyzeRequest":
        if self.window_start and self.window_end and self.window_end < self.window_start:
            raise ValueError("window_end must not be before window_start")
        return self


class TelemetryOut(BaseModel):
    reading_count: int
    readings: list[ReadingOut]
    analysis: list[AnalysisResultOut]
