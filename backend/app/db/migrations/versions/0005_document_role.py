"""evidence_files.document_role: manual vs historical_report (documents only)

Revision ID: 0005
Revises: 0004
"""
import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("evidence_files", sa.Column("document_role", sa.String(30)))
    # existing documents (if any) default to manual so the new constraint holds
    op.execute("UPDATE evidence_files SET document_role = 'manual' WHERE file_type = 'document'")
    op.create_check_constraint(
        "ck_evidence_document_role", "evidence_files",
        "(file_type = 'document' AND document_role IN ('manual','historical_report')) "
        "OR (file_type <> 'document' AND document_role IS NULL)")


def downgrade() -> None:
    op.drop_constraint("ck_evidence_document_role", "evidence_files")
    op.drop_column("evidence_files", "document_role")
