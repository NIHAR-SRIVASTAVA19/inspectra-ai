"""PDF tables, figures and scanned pages: chunk content type, OCR confidence, processing notes

Revision ID: 0010
Revises: 0009
"""
import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("document_chunks", sa.Column(
        "content_type", sa.String(10), nullable=False, server_default="text"))
    op.add_column("document_chunks", sa.Column("extraction_confidence", sa.Float()))
    op.create_check_constraint(
        "ck_doc_chunk_content_type", "document_chunks",
        "content_type IN ('text', 'table', 'figure', 'ocr')")
    op.add_column("evidence_files", sa.Column("processing_notes", sa.Text()))


def downgrade() -> None:
    op.drop_column("evidence_files", "processing_notes")
    op.drop_constraint("ck_doc_chunk_content_type", "document_chunks")
    op.drop_column("document_chunks", "extraction_confidence")
    op.drop_column("document_chunks", "content_type")
