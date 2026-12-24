"""module 3 (video): video_frames, transcript_chunks

Revision ID: 0006
Revises: 0005
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "video_frames",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("evidence_id", UUID(as_uuid=True), sa.ForeignKey("evidence_files.id"),
                  nullable=False),
        sa.Column("timestamp_seconds", sa.Float, nullable=False),
        sa.Column("storage_path", sa.Text, nullable=False),
        sa.Column("caption", sa.Text),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("timestamp_seconds >= 0", name="ck_frame_ts_nonneg"),
        sa.UniqueConstraint("evidence_id", "timestamp_seconds", name="uq_frame_evidence_ts"),
    )
    op.create_index("ix_video_frames_evidence_id", "video_frames", ["evidence_id"])
    op.create_table(
        "transcript_chunks",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("evidence_id", UUID(as_uuid=True), sa.ForeignKey("evidence_files.id"),
                  nullable=False),
        sa.Column("chunk_text", sa.Text, nullable=False),
        sa.Column("start_time_seconds", sa.Float, nullable=False),
        sa.Column("end_time_seconds", sa.Float, nullable=False),
        sa.Column("created_at", TS, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("end_time_seconds >= start_time_seconds",
                           name="ck_transcript_time_order"),
    )
    op.create_index("ix_transcript_chunks_evidence_id", "transcript_chunks", ["evidence_id"])


def downgrade() -> None:
    op.drop_table("transcript_chunks")
    op.drop_table("video_frames")
