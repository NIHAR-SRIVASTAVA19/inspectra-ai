"""workflow_executions.trace_id links a stored turn to its Langfuse trace

Revision ID: 0009
Revises: 0008
"""
import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("workflow_executions", sa.Column("trace_id", sa.String(64)))


def downgrade() -> None:
    op.drop_column("workflow_executions", "trace_id")
