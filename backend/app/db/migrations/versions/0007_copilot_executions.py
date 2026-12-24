"""module 4 + 6: conversations, messages, message_evidence, workflow_executions

Revision ID: 0007
Revises: 0006
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

TS = sa.DateTime(timezone=True)
STATUSES = ("answered", "insufficient_evidence", "llm_unavailable", "invalid_output",
            "clarification", "direct")


def _fk(table: str, nullable: bool = False) -> sa.Column:  # type: ignore[type-arg]
    return sa.Column(f"{table[:-1]}_id", UUID(as_uuid=True), sa.ForeignKey(f"{table}.id"),
                     nullable=nullable)


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        _fk("inspections"),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_conversations_inspection_id", "conversations", ["inspection_id"])
    op.create_table(
        "messages",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        _fk("conversations"),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("input_mode", sa.String(10), nullable=False, server_default="text"),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("intent_label", sa.String(60)),
        sa.Column("intent_confidence", sa.Float),
        sa.Column("emotion_label", sa.String(40)),
        sa.Column("emotion_confidence", sa.Float),
        sa.Column("answer_status", sa.String(30)),
        sa.Column("statements", JSONB),
        sa.Column("warnings", JSONB),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),
        sa.CheckConstraint("input_mode IN ('text', 'audio')", name="ck_messages_input_mode"),
        sa.CheckConstraint("intent_confidence IS NULL OR (intent_confidence >= 0 "
                           "AND intent_confidence <= 1)", name="ck_messages_intent_conf"),
        sa.CheckConstraint(
            "answer_status IS NULL OR answer_status IN ("
            + ", ".join(repr(s) for s in STATUSES) + ")", name="ck_messages_answer_status"),
    )
    op.create_index("ix_messages_conversation_id", "messages", ["conversation_id"])
    op.create_table(
        "message_evidence",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        _fk("messages"),
        sa.Column("evidence_key", sa.String(10), nullable=False),
        sa.Column("source_type", sa.String(40), nullable=False),
        sa.Column("source_record_id", UUID(as_uuid=True), nullable=False),
        sa.Column("label", sa.Text, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("timestamp_seconds", sa.Float),
        sa.Column("cited", sa.Boolean, nullable=False, server_default=sa.false()),
    )
    op.create_index("ix_message_evidence_message_id", "message_evidence", ["message_id"])
    op.create_table(
        "workflow_executions",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        _fk("inspections"),
        sa.Column("message_id", UUID(as_uuid=True), sa.ForeignKey("messages.id")),
        sa.Column("input_mode", sa.String(10), nullable=False, server_default="text"),
        sa.Column("intent_label", sa.String(60)),
        sa.Column("intent_confidence", sa.Float),
        sa.Column("route", sa.String(40)),
        sa.Column("answer_status", sa.String(30)),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("error", sa.Text),
        sa.Column("step_timings_ms", JSONB),
        sa.Column("total_ms", sa.Float),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("status IN ('success', 'error')", name="ck_executions_status"),
    )
    op.create_index("ix_workflow_executions_inspection_id", "workflow_executions",
                    ["inspection_id"])


def downgrade() -> None:
    op.drop_table("workflow_executions")
    op.drop_table("message_evidence")
    op.drop_table("messages")
    op.drop_table("conversations")
