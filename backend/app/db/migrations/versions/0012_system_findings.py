"""Findings suggested by an automatic check of the readings (generated_by = 'system')

Revision ID: 0012
Revises: 0011
"""
from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

NAME = "ck_findings_generated_by"


def upgrade() -> None:
    op.drop_constraint(NAME, "findings", type_="check")
    op.create_check_constraint(NAME, "findings", "generated_by IN ('ai','inspector','system')")


def downgrade() -> None:
    op.execute("UPDATE findings SET generated_by = 'ai' WHERE generated_by = 'system'")
    op.drop_constraint(NAME, "findings", type_="check")
    op.create_check_constraint(NAME, "findings", "generated_by IN ('ai','inspector')")
