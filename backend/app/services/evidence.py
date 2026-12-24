"""Evidence upload use-case: validate, hash, dedupe, store, register."""
import mimetypes
import uuid
from pathlib import Path
from typing import BinaryIO

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import EvidenceFile, Inspection
from app.ingestion import pipeline
from app.repositories import evidence as repo
from app.storage.file_store import FileStore, safe_filename

EXTENSION_TYPES: dict[str, str] = {
    ".mp4": "video", ".mov": "video", ".mkv": "video", ".avi": "video", ".webm": "video",
    ".pdf": "document",
    ".csv": "csv",
    ".jpg": "image", ".jpeg": "image", ".png": "image",
}


class UnsupportedFileTypeError(ValueError):
    pass


class EmptyFileError(ValueError):
    pass


class InspectionNotActiveError(ValueError):
    pass


class InvalidDocumentRoleError(ValueError):
    pass


DOCUMENT_ROLES = ("manual", "historical_report")


def detect_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    allowed = sorted(e for e, kind in EXTENSION_TYPES.items() if pipeline.can_process(kind))
    if ext not in allowed:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or filename}'. Allowed: {allowed}"
        )
    return EXTENSION_TYPES[ext]


def get_store() -> FileStore:
    return FileStore(get_settings().storage_root)


def upload_evidence(
    db: Session,
    inspection: Inspection,
    filename: str,
    content_type: str | None,
    source: BinaryIO,
    store: FileStore,
    document_role: str | None = None,
) -> tuple[EvidenceFile, bool]:
    """Returns (evidence, created). Re-uploading identical content returns the existing record."""
    if inspection.status != "in_progress":
        raise InspectionNotActiveError(
            f"Evidence can only be uploaded while the inspection is in_progress "
            f"(currently {inspection.status})"
        )
    file_type = detect_type(filename)
    if file_type == "document" and document_role not in DOCUMENT_ROLES:
        raise InvalidDocumentRoleError(
            f"PDF uploads need document_role, one of {list(DOCUMENT_ROLES)}")
    if file_type != "document" and document_role is not None:
        raise InvalidDocumentRoleError("document_role applies to PDF documents only")
    staged = store.stage(source, get_settings().max_upload_mb * 1024 * 1024)

    if staged.size == 0:
        store.discard(staged)
        raise EmptyFileError("The file is empty")

    existing = repo.get_by_hash(db, inspection.id, staged.sha256)
    if existing is not None:
        store.discard(staged)
        return existing, False

    evidence_id = uuid.uuid4()
    rel_dir = store.evidence_dir(inspection.asset_id, inspection.id, evidence_id)
    rel_path = store.commit(staged, rel_dir, filename)
    evidence = EvidenceFile(
        id=evidence_id,
        inspection_id=inspection.id,
        file_name=safe_filename(filename),
        file_type=file_type,
        document_role=document_role,
        mime_type=content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream",
        storage_path=rel_path,
        file_size_bytes=staged.size,
        file_hash=staged.sha256,
        processing_status="uploaded",
    )
    try:
        return repo.add(db, evidence), True
    except IntegrityError:  # concurrent duplicate upload
        db.rollback()
        store.delete_dir(rel_dir)
        existing = repo.get_by_hash(db, inspection.id, staged.sha256)
        if existing is None:
            raise
        return existing, False
