"""module 3 (telemetry part): telemetry_readings, telemetry_analysis_results

Revision ID: 0003
Revises: 0002
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "telemetry_readings",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("evidence_id", UUID(as_uuid=True), sa.ForeignKey("evidence_files.id"),
                  nullable=False),
        sa.Column("inspection_id", UUID(as_uuid=True), sa.ForeignKey("inspections.id"),
                  nullable=False),
        sa.Column("timestamp", TS, nullable=False),
        sa.Column("sensor_name", sa.String(120), nullable=False),
        sa.Column("value", sa.Float),
        sa.Column("unit", sa.String(30)),
        sa.Column("source_row_number", sa.Integer),
        sa.Column("is_valid", sa.Boolean, nullable=False),
        sa.Column("validation_message", sa.Text),
    )
    op.create_index("ix_telemetry_inspection_sensor_ts", "telemetry_readings",
                    ["inspection_id", "sensor_name", "timestamp"])
    op.create_index("ix_telemetry_evidence_id", "telemetry_readings", ["evidence_id"])

    op.create_table(
        "telemetry_analysis_results",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("inspection_id", UUID(as_uuid=True), sa.ForeignKey("inspections.id"),
                  nullable=False),
        sa.Column("evidence_id", UUID(as_uuid=True), sa.ForeignKey("evidence_files.id"),
                  nullable=False),
        sa.Column("sensor_name", sa.String(120), nullable=False),
        sa.Column("window_start", TS),
        sa.Column("window_end", TS),
        sa.Column("min_value", sa.Float),
        sa.Column("max_value", sa.Float),
        sa.Column("mean_value", sa.Float),
        sa.Column("threshold_value", sa.Float),
        sa.Column("exceedance_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("analysis_data", JSONB),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("exceedance_count >= 0", name="ck_analysis_exceedance_nonneg"),
        sa.UniqueConstraint("evidence_id", "sensor_name", "window_start", "window_end",
                            name="uq_analysis_window"),
    )
    op.create_index("ix_analysis_inspection_id", "telemetry_analysis_results", ["inspection_id"])


def downgrade() -> None:
    op.drop_table("telemetry_analysis_results")
    op.drop_table("telemetry_readings")
