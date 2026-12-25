from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

Severity = Literal["low", "medium", "high", "critical"]
FindingStatus = Literal["pending_review", "confirmed", "edited", "rejected"]
ReviewAction = Literal["confirm", "edit", "reject"]


class EvidenceRefIn(BaseModel):
    source_type: str
    source_record_id: UUID


class FindingCreate(BaseModel):
    """An inspector-authored finding (confirmed immediately: the inspector wrote it)."""

    model_config = ConfigDict(str_strip_whitespace=True)  # "   " is not a title

    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    severity: Severity | None = None
    evidence: list[EvidenceRefIn] = []


class FindingReview(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    action: ReviewAction
    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, min_length=1, max_length=4000)
    severity: Severity | None = None

    @model_validator(mode="after")
    def _edit_needs_change(self) -> "FindingReview":
        if self.action == "edit" and not (self.title or self.description):
            raise ValueError("action 'edit' needs a new title or description")
        if self.action == "reject" and (self.title or self.description):
            raise ValueError("a rejected finding cannot be edited")
        return self


class FindingEvidenceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source_type: str
    source_record_id: UUID
    label: str
    timestamp_seconds: float | None


class FindingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    inspection_id: UUID
    source_message_id: UUID | None
    title: str
    description: str
    original_text: str | None  # the suggested wording, kept even after the inspector edits
    severity: Severity | None
    status: FindingStatus
    generated_by: Literal["ai", "inspector", "system"]  # system: a check, not a model
    provenance: str
    reviewed_by: str | None
    reviewed_at: datetime | None
    created_at: datetime
    evidence: list[FindingEvidenceOut]
