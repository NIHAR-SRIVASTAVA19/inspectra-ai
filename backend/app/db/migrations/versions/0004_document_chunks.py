"""module 3 (documents): document_chunks

Revision ID: 0004
Revises: 0003
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_chunks",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("evidence_id", UUID(as_uuid=True), sa.ForeignKey("evidence_files.id"),
                  nullable=False),
        sa.Column("page_number", sa.Integer),
        sa.Column("section", sa.String(255)),
        sa.Column("chunk_index", sa.Integer, nullable=False),
        sa.Column("chunk_text", sa.Text, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        sa.UniqueConstraint("evidence_id", "chunk_index", name="uq_doc_chunk_index"),
    )
    op.create_index("ix_document_chunks_evidence_id", "document_chunks", ["evidence_id"])


def downgrade() -> None:
    op.drop_table("document_chunks")
