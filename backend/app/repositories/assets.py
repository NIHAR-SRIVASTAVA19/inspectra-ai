from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Asset
from app.schemas.asset import AssetCreate, AssetUpdate


def create(db: Session, data: AssetCreate) -> Asset:
    asset = Asset(**data.model_dump())
    db.add(asset)
    db.commit()
    return asset


def get_by_code(db: Session, code: str) -> Asset | None:
    return db.scalar(select(Asset).where(Asset.asset_code == code))


def get(db: Session, asset_id: UUID, with_inspections: bool = False) -> Asset | None:
    stmt = select(Asset).where(Asset.id == asset_id)
    if with_inspections:
        stmt = stmt.options(selectinload(Asset.inspections))
    return db.scalar(stmt)


def search(db: Session, q: str | None, status: str | None) -> list[Asset]:
    stmt = select(Asset).order_by(Asset.asset_code)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Asset.asset_code.ilike(like), Asset.name.ilike(like)))
    if status:
        stmt = stmt.where(Asset.status == status)
    return list(db.scalars(stmt))


def update(db: Session, asset: Asset, data: AssetUpdate) -> Asset:
    for key, value in data.model_dump(exclude_unset=True).items():
        setattr(asset, key, value)
    db.commit()
    return asset
