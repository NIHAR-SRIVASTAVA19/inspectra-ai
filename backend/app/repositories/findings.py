from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Finding, FindingEvidence


def add(db: Session, finding: Finding, evidence: list[FindingEvidence]) -> Finding:
    db.add(finding)
    db.flush()
    for e in evidence:
        e.finding_id = finding.id
    db.add_all(evidence)
    db.flush()
    db.refresh(finding, ["evidence"])
    return finding


def get(db: Session, finding_id: UUID) -> Finding | None:
    return db.scalar(select(Finding).where(Finding.id == finding_id)
                     .options(selectinload(Finding.evidence)))


def list_for_inspection(db: Session, inspection_id: UUID,
                        status: str | None = None) -> list[Finding]:
    stmt = (select(Finding).where(Finding.inspection_id == inspection_id)
            .options(selectinload(Finding.evidence))
            # suggestions made together share a time; without the title they would swap places
            .order_by(Finding.created_at, Finding.title))
    if status:
        stmt = stmt.where(Finding.status == status)
    return list(db.scalars(stmt))
