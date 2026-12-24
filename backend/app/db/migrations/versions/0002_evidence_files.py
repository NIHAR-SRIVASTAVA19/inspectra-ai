"""module 2: evidence_files

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "evidence_files",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("inspection_id", UUID(as_uuid=True), sa.ForeignKey("inspections.id"),
                  nullable=False),
        sa.Column("file_name", sa.String(255), nullable=False),
        sa.Column("file_type", sa.String(30), nullable=False),
        sa.Column("mime_type", sa.String(150), nullable=False),
        sa.Column("storage_path", sa.Text, nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger, nullable=False),
        sa.Column("file_hash", sa.String(128), nullable=False),
        sa.Column("processing_status", sa.String(30), nullable=False,
                  server_default="uploaded"),
        sa.Column("processing_error", sa.Text),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        sa.Column("processed_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("file_type IN ('video','document','csv','image')",
                           name="ck_evidence_file_type"),
        sa.CheckConstraint(
            "processing_status IN ('uploaded','processing','processed','failed')",
            name="ck_evidence_processing_status"),
        sa.CheckConstraint("file_size_bytes >= 0", name="ck_evidence_size_nonneg"),
        sa.UniqueConstraint("inspection_id", "file_hash", name="uq_evidence_inspection_hash"),
    )
    op.create_index("ix_evidence_inspection_id", "evidence_files", ["inspection_id"])


def downgrade() -> None:
    op.drop_table("evidence_files")
