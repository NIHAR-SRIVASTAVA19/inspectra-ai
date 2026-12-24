from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.session import get_session
from app.repositories import assets as repo
from app.repositories import reports as reports_repo
from app.schemas.asset import AssetCreate, AssetOut, AssetStatus, AssetUpdate
from app.schemas.inspection import AssetDetailOut
from app.schemas.report import ReportSummaryOut

router = APIRouter(prefix="/assets", tags=["assets"])


@router.post("", response_model=AssetOut, status_code=201)
def create_asset(data: AssetCreate, db: Session = Depends(get_session)) -> AssetOut:
    if repo.get_by_code(db, data.asset_code):
        raise HTTPException(409, f"Asset code {data.asset_code} already exists")
    return AssetOut.model_validate(repo.create(db, data))


@router.get("", response_model=list[AssetOut])
def list_assets(
    q: str | None = Query(None, description="Search code or name"),
    status: AssetStatus | None = None,
    db: Session = Depends(get_session),
) -> list[AssetOut]:
    return [AssetOut.model_validate(a) for a in repo.search(db, q, status)]


@router.get("/{asset_id}", response_model=AssetDetailOut)
def get_asset(asset_id: UUID, db: Session = Depends(get_session)) -> AssetDetailOut:
    asset = repo.get(db, asset_id, with_inspections=True)
    if asset is None:
        raise HTTPException(404, "Asset not found")
    detail = AssetDetailOut.model_validate(asset)
    detail.reports = [ReportSummaryOut.model_validate(r)
                      for r in reports_repo.list_for_asset(db, asset_id)]
    return detail


@router.patch("/{asset_id}", response_model=AssetOut)
def update_asset(
    asset_id: UUID, data: AssetUpdate, db: Session = Depends(get_session)
) -> AssetOut:
    asset = repo.get(db, asset_id)
    if asset is None:
        raise HTTPException(404, "Asset not found")
    return AssetOut.model_validate(repo.update(db, asset, data))
