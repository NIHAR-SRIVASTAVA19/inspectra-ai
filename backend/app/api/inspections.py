from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_session
from app.repositories import assets as asset_repo
from app.repositories import inspections as repo
from app.schemas.inspection import (
    InspectionCreate,
    InspectionOut,
    InspectionStatus,
    InspectionUpdate,
)
from app.services import inspections as service
from app.services.inspection_rules import InvalidTransitionError

router = APIRouter(prefix="/inspections", tags=["inspections"])


@router.post("", response_model=InspectionOut, status_code=201)
def create_inspection(
    data: InspectionCreate, db: Session = Depends(get_session)
) -> InspectionOut:
    if asset_repo.get(db, data.asset_id) is None:
        raise HTTPException(404, "Asset not found")
    return InspectionOut.model_validate(service.create_inspection(db, data))


@router.get("", response_model=list[InspectionOut])
def list_inspections(
    asset_id: UUID | None = None,
    status: InspectionStatus | None = None,
    db: Session = Depends(get_session),
) -> list[InspectionOut]:
    return [InspectionOut.model_validate(i) for i in repo.list_filtered(db, asset_id, status)]


@router.get("/{inspection_id}", response_model=InspectionOut)
def get_inspection(inspection_id: UUID, db: Session = Depends(get_session)) -> InspectionOut:
    inspection = repo.get(db, inspection_id)
    if inspection is None:
        raise HTTPException(404, "Inspection not found")
    return InspectionOut.model_validate(inspection)


@router.patch("/{inspection_id}", response_model=InspectionOut)
def update_inspection(
    inspection_id: UUID, data: InspectionUpdate, db: Session = Depends(get_session)
) -> InspectionOut:
    inspection = repo.get(db, inspection_id)
    if inspection is None:
        raise HTTPException(404, "Inspection not found")
    try:
        return InspectionOut.model_validate(service.update_inspection(db, inspection, data))
    except InvalidTransitionError as exc:
        raise HTTPException(409, str(exc)) from exc
