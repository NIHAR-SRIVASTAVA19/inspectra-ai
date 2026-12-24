from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

EvidenceType = Literal["video", "document", "csv", "image"]
DocumentRole = Literal["manual", "historical_report"]
ProcessingStatus = Literal["uploaded", "processing", "processed", "failed"]


class EvidenceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    inspection_id: UUID
    file_name: str
    file_type: EvidenceType
    document_role: DocumentRole | None
    mime_type: str
    file_size_bytes: int
    file_hash: str
    processing_status: ProcessingStatus
    processing_error: str | None
    processing_notes: str | None = None  # warnings from a successful run (e.g. a page skipped)
    uploaded_at: datetime
    processed_at: datetime | None
    # storage_path is intentionally NOT exposed to the browser
