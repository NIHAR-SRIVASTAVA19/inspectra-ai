"""module 1: assets and inspections

Revision ID: 0001
Revises:
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "assets",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("asset_code", sa.String(50), nullable=False, unique=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("asset_type", sa.String(100), nullable=False),
        sa.Column("serial_number", sa.String(150)),
        sa.Column("manufacturer", sa.String(150)),
        sa.Column("model_number", sa.String(150)),
        sa.Column("location", sa.Text),
        sa.Column("status", sa.String(30), nullable=False, server_default="operational"),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "status IN ('operational','under_maintenance','out_of_service','decommissioned')",
            name="ck_assets_status",
        ),
    )
    op.create_table(
        "inspections",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("inspection_code", sa.String(50), nullable=False, unique=True),
        sa.Column("asset_id", UUID(as_uuid=True), sa.ForeignKey("assets.id"), nullable=False),
        sa.Column("inspector_name", sa.String(160), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("inspection_type", sa.String(100)),
        sa.Column("description", sa.Text),
        sa.Column("inspection_date", TS, nullable=False),
        sa.Column("status", sa.String(30), nullable=False, server_default="draft"),
        sa.Column("started_at", TS),
        sa.Column("completed_at", TS),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "status IN ('draft','in_progress','findings_review','completed')",
            name="ck_inspections_status",
        ),
    )
    op.create_index("ix_inspections_asset_id", "inspections", ["asset_id"])
    op.create_index("ix_inspections_status", "inspections", ["status"])


def downgrade() -> None:
    op.drop_table("inspections")
    op.drop_table("assets")
