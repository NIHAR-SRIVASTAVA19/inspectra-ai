from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import EvidenceFile


def add(db: Session, evidence: EvidenceFile) -> EvidenceFile:
    db.add(evidence)
    db.commit()
    return evidence


def get(db: Session, evidence_id: UUID) -> EvidenceFile | None:
    return db.get(EvidenceFile, evidence_id)


def get_by_hash(db: Session, inspection_id: UUID, file_hash: str) -> EvidenceFile | None:
    return db.scalar(
        select(EvidenceFile).where(
            EvidenceFile.inspection_id == inspection_id, EvidenceFile.file_hash == file_hash
        )
    )


def list_for_inspection(db: Session, inspection_id: UUID) -> list[EvidenceFile]:
    stmt = (
        select(EvidenceFile)
        .where(EvidenceFile.inspection_id == inspection_id)
        .order_by(EvidenceFile.uploaded_at)
    )
    return list(db.scalars(stmt))


def list_processing(db: Session) -> list[EvidenceFile]:
    return list(db.scalars(select(EvidenceFile).where(
        EvidenceFile.processing_status == "processing")))
