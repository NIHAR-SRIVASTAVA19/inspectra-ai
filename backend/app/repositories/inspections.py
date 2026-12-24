from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Inspection


def add(db: Session, inspection: Inspection) -> Inspection:
    db.add(inspection)
    db.commit()
    return inspection


def get(db: Session, inspection_id: UUID) -> Inspection | None:
    return db.get(Inspection, inspection_id)


def list_filtered(db: Session, asset_id: UUID | None, status: str | None) -> list[Inspection]:
    stmt = select(Inspection).order_by(Inspection.inspection_date.desc())
    if asset_id:
        stmt = stmt.where(Inspection.asset_id == asset_id)
    if status:
        stmt = stmt.where(Inspection.status == status)
    return list(db.scalars(stmt))
