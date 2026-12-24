from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Inspection, Report, ReportEvidence


def next_version(db: Session, inspection_id: UUID) -> int:
    latest = db.scalar(select(func.max(Report.version)).where(
        Report.inspection_id == inspection_id))
    return (latest or 0) + 1


def add(db: Session, report: Report, evidence: list[ReportEvidence]) -> Report:
    db.add(report)
    db.flush()
    for e in evidence:
        e.report_id = report.id
    db.add_all(evidence)
    db.flush()
    return report


def get(db: Session, report_id: UUID) -> Report | None:
    return db.get(Report, report_id)


def has_approved(db: Session, inspection_id: UUID) -> bool:
    return db.scalar(select(Report.id).where(
        Report.inspection_id == inspection_id, Report.status == "approved").limit(1)) is not None


def list_for_inspection(db: Session, inspection_id: UUID) -> list[Report]:
    return list(db.scalars(select(Report).where(Report.inspection_id == inspection_id)
                           .order_by(Report.version.desc())))


def list_for_asset(db: Session, asset_id: UUID) -> list[Report]:
    return list(db.scalars(
        select(Report).join(Inspection, Inspection.id == Report.inspection_id)
        .where(Inspection.asset_id == asset_id).order_by(Report.created_at.desc())))
