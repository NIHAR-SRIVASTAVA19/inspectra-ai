from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.models import Finding
from app.db.session import get_session
from app.repositories import findings as repo
from app.repositories import inspections as inspection_repo
from app.schemas.findings import FindingCreate, FindingOut, FindingReview, FindingStatus
from app.services import findings as service
from app.services.finding_suggestions import suggest_from_telemetry

router = APIRouter(tags=["findings"])
EDITABLE = ("in_progress", "findings_review")


def _open_inspection(db: Session, inspection_id: UUID) -> None:
    inspection = inspection_repo.get(db, inspection_id)
    if inspection is None:
        raise HTTPException(404, "Inspection not found")
    if inspection.status not in EDITABLE:
        raise HTTPException(409, f"Findings can't change while the inspection is "
                                 f"'{inspection.status}'")


@router.post("/inspections/{inspection_id}/findings", response_model=FindingOut,
             status_code=201)
def create_finding(
    inspection_id: UUID, body: FindingCreate, db: Session = Depends(get_session)
) -> Finding:
    _open_inspection(db, inspection_id)
    try:
        finding = service.create_manual(db, inspection_id, body)
    except service.InvalidEvidenceError as exc:
        raise HTTPException(422, str(exc)) from exc
    db.commit()
    return finding


@router.post("/inspections/{inspection_id}/findings/suggestions", response_model=list[FindingOut])
def suggest_findings(inspection_id: UUID, db: Session = Depends(get_session)) -> list[Finding]:
    """Suggest a finding for each sensor outside its limits. Returns only the new ones."""
    _open_inspection(db, inspection_id)
    made = suggest_from_telemetry(db, inspection_id)
    db.commit()
    return made


@router.get("/inspections/{inspection_id}/findings", response_model=list[FindingOut])
def list_findings(
    inspection_id: UUID, status: FindingStatus | None = None,
    db: Session = Depends(get_session),
) -> list[Finding]:
    if inspection_repo.get(db, inspection_id) is None:
        raise HTTPException(404, "Inspection not found")
    return repo.list_for_inspection(db, inspection_id, status)


@router.patch("/findings/{finding_id}", response_model=FindingOut)
def review_finding(
    finding_id: UUID, body: FindingReview, db: Session = Depends(get_session)
) -> Finding:
    finding = repo.get(db, finding_id)
    if finding is None:
        raise HTTPException(404, "Finding not found")
    _open_inspection(db, finding.inspection_id)
    try:
        service.review(db, finding, body)
    except service.FindingStateError as exc:
        raise HTTPException(409, str(exc)) from exc
    db.commit()
    return finding
