"""Inspection use-cases: creation and validated status changes."""
import uuid
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Inspection
from app.repositories import inspections as repo
from app.repositories import reports as report_repo
from app.schemas.inspection import InspectionCreate, InspectionUpdate
from app.services.inspection_rules import InvalidTransitionError, check_transition


def _new_code(when: datetime) -> str:
    return f"INSP-{when:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"


def create_inspection(db: Session, data: InspectionCreate) -> Inspection:
    when = data.inspection_date or datetime.now(UTC)
    inspection = Inspection(
        inspection_code=_new_code(when),
        asset_id=data.asset_id,
        inspector_name=get_settings().inspector_name,  # predefined identity, no auth
        title=data.title,
        inspection_type=data.inspection_type,
        description=data.description,
        inspection_date=when,
        status="draft",
    )
    return repo.add(db, inspection)


def update_inspection(db: Session, inspection: Inspection, data: InspectionUpdate) -> Inspection:
    changes = data.model_dump(exclude_unset=True)
    new_status = changes.pop("status", None)
    if inspection.status == "completed" and changes:
        raise InvalidTransitionError("A completed inspection cannot be changed")
    if new_status is not None:
        check_transition(inspection.status, new_status)  # type: ignore[arg-type]
        if (new_status == "completed" and inspection.status != "completed"
                and not report_repo.has_approved(db, inspection.id)):
            raise InvalidTransitionError(
                "Approve a report first: an inspection is completed by its approved report")
        now = datetime.now(UTC)
        if new_status == "in_progress" and inspection.status != "in_progress":
            inspection.started_at = now
        if new_status == "completed" and inspection.status != "completed":
            inspection.completed_at = now
        inspection.status = new_status
    for key, value in changes.items():
        setattr(inspection, key, value)
    db.commit()
    return inspection
