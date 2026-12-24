"""module 5: findings, finding_evidence, reports, report_evidence

Revision ID: 0008
Revises: 0007
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

TS = sa.DateTime(timezone=True)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def upgrade() -> None:
    op.create_table(
        "findings",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("inspection_id", UUID(as_uuid=True), sa.ForeignKey("inspections.id"),
                  nullable=False),
        sa.Column("source_message_id", UUID(as_uuid=True), sa.ForeignKey("messages.id")),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("original_text", sa.Text),
        sa.Column("severity", sa.String(20)),
        sa.Column("status", sa.String(20), nullable=False, server_default="pending_review"),
        sa.Column("generated_by", sa.String(20), nullable=False),
        sa.Column("provenance", sa.String(30), nullable=False),
        sa.Column("reviewed_by", sa.String(160)),
        sa.Column("reviewed_at", TS),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_in("status", ("pending_review", "confirmed", "edited", "rejected")),
                           name="ck_findings_status"),
        sa.CheckConstraint(_in("generated_by", ("ai", "inspector")),
                           name="ck_findings_generated_by"),
        sa.CheckConstraint("severity IS NULL OR " + _in(
            "severity", ("low", "medium", "high", "critical")), name="ck_findings_severity"),
        sa.CheckConstraint(_in("provenance", ("observed", "ml_signal", "llm_interpretation",
                                              "human_confirmed")),
                           name="ck_findings_provenance"),
    )
    op.create_index("ix_findings_inspection_id", "findings", ["inspection_id"])
    op.create_index("ix_findings_status", "findings", ["status"])
    op.create_table(
        "finding_evidence",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("finding_id", UUID(as_uuid=True), sa.ForeignKey("findings.id"),
                  nullable=False),
        sa.Column("source_type", sa.String(40), nullable=False),
        sa.Column("source_record_id", UUID(as_uuid=True), nullable=False),
        sa.Column("label", sa.Text, nullable=False),
        sa.Column("timestamp_seconds", sa.Float),
    )
    op.create_index("ix_finding_evidence_finding_id", "finding_evidence", ["finding_id"])
    op.create_table(
        "reports",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("inspection_id", UUID(as_uuid=True), sa.ForeignKey("inspections.id"),
                  nullable=False),
        sa.Column("version", sa.Integer, nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="draft"),
        sa.Column("content", JSONB, nullable=False),
        sa.Column("validation_issues", JSONB),
        sa.Column("is_partial", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("pdf_path", sa.Text),
        sa.Column("generated_by", sa.String(160), nullable=False),
        sa.Column("approved_by", sa.String(160)),
        sa.Column("approved_at", TS),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_in("status", ("draft", "under_review", "approved")),
                           name="ck_reports_status"),
        sa.CheckConstraint("version > 0", name="ck_reports_version_positive"),
        sa.UniqueConstraint("inspection_id", "version", name="uq_reports_inspection_version"),
    )
    op.create_index("ix_reports_inspection_id", "reports", ["inspection_id"])
    op.create_table(
        "report_evidence",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("report_id", UUID(as_uuid=True), sa.ForeignKey("reports.id"), nullable=False),
        sa.Column("source_type", sa.String(40), nullable=False),
        sa.Column("source_record_id", UUID(as_uuid=True), nullable=False),
        sa.Column("label", sa.Text, nullable=False),
    )
    op.create_index("ix_report_evidence_report_id", "report_evidence", ["report_id"])


def downgrade() -> None:
    op.drop_table("report_evidence")
    op.drop_table("reports")
    op.drop_table("finding_evidence")
    op.drop_table("findings")
