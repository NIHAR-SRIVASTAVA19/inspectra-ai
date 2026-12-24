"""Processing lifecycle for evidence. Type-specific processors register themselves here
(document, telemetry, video arrive in M5). Upload and processing are separate operations."""
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from sqlalchemy.orm import Session

from app.db.models import EvidenceFile
from app.repositories import evidence as repo

log = logging.getLogger(__name__)
INTERRUPTED = "Processing was interrupted by a restart. Press Retry to run it again."


class Processor(Protocol):
    def __call__(self, db: Session, evidence: EvidenceFile) -> list[str] | None:
        """Process one evidence file. Raise on failure; must be idempotent (re-runnable).
        May return warnings (things that could not be read) to show next to a successful file."""


class ProcessingStateError(ValueError):
    pass


_REGISTRY: dict[str, Processor] = {}


def register(file_type: str, processor: Processor) -> None:
    _REGISTRY[file_type] = processor


def unregister(file_type: str) -> None:
    _REGISTRY.pop(file_type, None)


def mark_processing(db: Session, evidence: EvidenceFile, *, retry: bool = False) -> None:
    allowed = {"failed"} if retry else {"uploaded"}
    if evidence.processing_status not in allowed:
        raise ProcessingStateError(
            f"Cannot {'retry' if retry else 'process'} evidence in status "
            f"'{evidence.processing_status}'"
        )
    evidence.processing_status = "processing"
    evidence.processing_error = None
    evidence.processing_notes = None
    db.commit()


def can_process(file_type: str) -> bool:
    return file_type in _REGISTRY


def recover_interrupted(db_factory: Callable[[], Session]) -> int:
    """Called once at startup. Processing runs inside this one API process, so a file still
    marked 'processing' now was cut off by a restart: mark it failed so it can be retried."""
    with db_factory() as db:
        stuck = repo.list_processing(db)
        for evidence in stuck:
            evidence.processing_status = "failed"
            evidence.processing_error = INTERRUPTED
        db.commit()
        if stuck:
            log.warning("%d file(s) were interrupted by a restart", len(stuck))
        return len(stuck)


def run(db_factory: Callable[[], Session], evidence_id: UUID) -> None:
    """Background task: run the processor and record the outcome. Never raises."""
    with db_factory() as db:
        evidence = repo.get(db, evidence_id)
        if evidence is None:
            return
        processor = _REGISTRY.get(evidence.file_type)
        try:
            if processor is None:
                raise NotImplementedError(f"No processor for '{evidence.file_type}' yet")
            notes = processor(db, evidence)
            evidence.processing_notes = "; ".join(notes)[:2000] if notes else None
            evidence.processing_status = "processed"
            evidence.processed_at = datetime.now(UTC)
            evidence.processing_error = None
        except Exception as exc:  # noqa: BLE001 - failure is recorded, not propagated
            db.rollback()
            evidence = repo.get(db, evidence_id)
            if evidence is not None:
                evidence.processing_status = "failed"
                evidence.processing_error = f"{type(exc).__name__}: {exc}"[:500]
        db.commit()
