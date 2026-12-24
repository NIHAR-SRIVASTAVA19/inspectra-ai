from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.asset import AssetOut
from app.schemas.report import ReportSummaryOut

InspectionStatus = Literal["draft", "in_progress", "findings_review", "completed"]


class InspectionCreate(BaseModel):
    asset_id: UUID
    title: str = Field(min_length=1, max_length=200)
    inspection_type: str | None = Field(default=None, max_length=100)
    description: str | None = None
    inspection_date: datetime | None = None  # defaults to now


class InspectionUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    inspection_type: str | None = Field(default=None, max_length=100)
    description: str | None = None
    status: InspectionStatus | None = None


class InspectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    inspection_code: str
    asset_id: UUID
    inspector_name: str
    title: str
    inspection_type: str | None
    description: str | None
    inspection_date: datetime
    status: InspectionStatus
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class AssetDetailOut(AssetOut):
    """Asset plus its inspection history (FR-1: previous sessions for the same asset)."""

    inspections: list[InspectionOut] = []
    reports: list[ReportSummaryOut] = []  # past reports of this asset, newest first
