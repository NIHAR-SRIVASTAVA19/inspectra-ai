"""The report document. Every statement carries a provenance label and its evidence refs."""
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.schemas.provenance import Provenance


class EvidenceRef(BaseModel):
    source_type: str
    source_record_id: UUID
    label: str


class ReportStatement(BaseModel):
    text: str
    provenance: Provenance
    evidence_refs: list[EvidenceRef] = []
    finding_id: UUID | None = None  # set on statements that restate a human-reviewed finding
    flags: list[str] = []  # e.g. "uncited"


class ReportSection(BaseModel):
    key: Literal["summary", "observations", "telemetry_findings", "model_signals",
                 "historical_references", "follow_up_actions", "unresolved_items"]
    title: str
    statements: list[ReportStatement]


class ReportMetadata(BaseModel):
    version: int
    inspection_code: str
    title: str
    inspector: str
    inspection_date: datetime
    inspection_status: str
    generated_at: datetime
    generated_by: str


class AssetInfo(BaseModel):
    asset_code: str
    name: str
    asset_type: str
    manufacturer: str | None
    model_number: str | None
    serial_number: str | None
    location: str | None
    status: str


class SupportingFile(BaseModel):
    file_name: str
    file_type: str
    document_role: str | None
    processing_status: str


class InspectionReport(BaseModel):
    metadata: ReportMetadata
    asset: AssetInfo
    sections: list[ReportSection]
    supporting_files: list[SupportingFile]
    system_metrics: dict[str, object]
    is_partial: bool = False
    partial_reason: str | None = None


class ValidationIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    section: str | None = None
    message: str


class ReportSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    inspection_id: UUID
    version: int
    status: str
    is_partial: bool
    generated_by: str
    approved_by: str | None
    approved_at: datetime | None
    created_at: datetime


class ReportOut(ReportSummaryOut):
    content: InspectionReport
    validation_issues: list[ValidationIssue]
