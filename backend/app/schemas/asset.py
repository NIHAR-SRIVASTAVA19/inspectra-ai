from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

AssetStatus = Literal["operational", "under_maintenance", "out_of_service", "decommissioned"]


class AssetCreate(BaseModel):
    asset_code: str = Field(min_length=1, max_length=50, examples=["ASSET-012"])
    name: str = Field(min_length=1, max_length=200, examples=["Server Rack R-12"])
    asset_type: str = Field(min_length=1, max_length=100, examples=["server_rack"])
    serial_number: str | None = None
    manufacturer: str | None = None
    model_number: str | None = None
    location: str | None = None
    status: AssetStatus = "operational"


class AssetUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    asset_type: str | None = Field(default=None, min_length=1, max_length=100)
    serial_number: str | None = None
    manufacturer: str | None = None
    model_number: str | None = None
    location: str | None = None
    status: AssetStatus | None = None


class AssetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    asset_code: str
    name: str
    asset_type: str
    serial_number: str | None
    manufacturer: str | None
    model_number: str | None
    location: str | None
    status: AssetStatus
    created_at: datetime
    updated_at: datetime
