"""Reports go straight from draft to approved: the same inspector did both steps

Revision ID: 0013
Revises: 0012
"""
from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None

NAME = "ck_reports_status"


def upgrade() -> None:
    op.execute("UPDATE reports SET status = 'draft' WHERE status = 'under_review'")
    op.drop_constraint(NAME, "reports", type_="check")
    op.create_check_constraint(NAME, "reports", "status IN ('draft','approved')")


def downgrade() -> None:
    op.drop_constraint(NAME, "reports", type_="check")
    op.create_check_constraint(NAME, "reports", "status IN ('draft','under_review','approved')")
