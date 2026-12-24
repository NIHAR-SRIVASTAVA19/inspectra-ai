"""SQLAlchemy models. Module 1: assets and inspections."""
import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, created_at_col, updated_at_col, uuid_pk

ASSET_STATUSES = ("operational", "under_maintenance", "out_of_service", "decommissioned")
INSPECTION_STATUSES = ("draft", "in_progress", "findings_review", "completed")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Asset(Base):
    __tablename__ = "assets"
    __table_args__ = (CheckConstraint(_in("status", ASSET_STATUSES), name="ck_assets_status"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    asset_code: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    asset_type: Mapped[str] = mapped_column(String(100), nullable=False)
    serial_number: Mapped[str | None] = mapped_column(String(150))
    manufacturer: Mapped[str | None] = mapped_column(String(150))
    model_number: Mapped[str | None] = mapped_column(String(150))
    location: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="operational")
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()

    inspections: Mapped[list["Inspection"]] = relationship(back_populates="asset")


class Inspection(Base):
    __tablename__ = "inspections"
    __table_args__ = (
        CheckConstraint(_in("status", INSPECTION_STATUSES), name="ck_inspections_status"),
        Index("ix_inspections_asset_id", "asset_id"),
        Index("ix_inspections_status", "status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    inspection_code: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    asset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("assets.id"), nullable=False
    )
    inspector_name: Mapped[str] = mapped_column(String(160), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    inspection_type: Mapped[str | None] = mapped_column(String(100))
    description: Mapped[str | None] = mapped_column(Text)
    inspection_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="draft")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()

    asset: Mapped[Asset] = relationship(back_populates="inspections")


EVIDENCE_TYPES = ("video", "document", "csv", "image")
DOCUMENT_ROLES = ("manual", "historical_report")
PROCESSING_STATUSES = ("uploaded", "processing", "processed", "failed")


class EvidenceFile(Base):
    """Module 2: one record per uploaded file; type-specific outputs live in later tables."""

    __tablename__ = "evidence_files"
    __table_args__ = (
        CheckConstraint(_in("file_type", EVIDENCE_TYPES), name="ck_evidence_file_type"),
        CheckConstraint(
            _in("processing_status", PROCESSING_STATUSES), name="ck_evidence_processing_status"
        ),
        CheckConstraint("file_size_bytes >= 0", name="ck_evidence_size_nonneg"),
        CheckConstraint(
            "(file_type = 'document' AND document_role IN ('manual','historical_report')) "
            "OR (file_type <> 'document' AND document_role IS NULL)",
            name="ck_evidence_document_role",
        ),
        UniqueConstraint("inspection_id", "file_hash", name="uq_evidence_inspection_hash"),
        Index("ix_evidence_inspection_id", "inspection_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    inspection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inspections.id"), nullable=False
    )
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(30), nullable=False)
    document_role: Mapped[str | None] = mapped_column(String(30))  # documents only
    mime_type: Mapped[str] = mapped_column(String(150), nullable=False)
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)  # relative to storage root
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    file_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    processing_status: Mapped[str] = mapped_column(String(30), nullable=False, default="uploaded")
    processing_error: Mapped[str | None] = mapped_column(Text)
    processing_notes: Mapped[str | None] = mapped_column(Text)  # warnings from a successful run
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class TelemetryReading(Base):
    """Module 3: normalised sensor reading parsed from a telemetry CSV."""

    __tablename__ = "telemetry_readings"
    __table_args__ = (
        Index("ix_telemetry_inspection_sensor_ts", "inspection_id", "sensor_name", "timestamp"),
        Index("ix_telemetry_evidence_id", "evidence_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("evidence_files.id"), nullable=False
    )
    inspection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inspections.id"), nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sensor_name: Mapped[str] = mapped_column(String(120), nullable=False)
    value: Mapped[float | None] = mapped_column(Float)  # NULL when missing/invalid, never 0
    unit: Mapped[str | None] = mapped_column(String(30))
    source_row_number: Mapped[int | None] = mapped_column(Integer)
    is_valid: Mapped[bool] = mapped_column(Boolean, nullable=False)
    validation_message: Mapped[str | None] = mapped_column(Text)


class TelemetryAnalysisResult(Base):
    """Module 3: persisted deterministic analysis for one sensor over one window."""

    __tablename__ = "telemetry_analysis_results"
    __table_args__ = (
        CheckConstraint("exceedance_count >= 0", name="ck_analysis_exceedance_nonneg"),
        UniqueConstraint("evidence_id", "sensor_name", "window_start", "window_end",
                         name="uq_analysis_window"),
        Index("ix_analysis_inspection_id", "inspection_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    inspection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inspections.id"), nullable=False
    )
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("evidence_files.id"), nullable=False
    )
    sensor_name: Mapped[str] = mapped_column(String(120), nullable=False)
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    min_value: Mapped[float | None] = mapped_column(Float)
    max_value: Mapped[float | None] = mapped_column(Float)
    mean_value: Mapped[float | None] = mapped_column(Float)
    threshold_value: Mapped[float | None] = mapped_column(Float)
    exceedance_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    analysis_data: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = created_at_col()


class DocumentChunk(Base):
    """Module 3: text chunk from a PDF (manual or past report) with its source location."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("evidence_id", "chunk_index", name="uq_doc_chunk_index"),
        CheckConstraint("content_type IN ('text', 'table', 'figure', 'ocr')",
                        name="ck_doc_chunk_content_type"),
        Index("ix_document_chunks_evidence_id", "evidence_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()  # deterministic, also the Chroma record id
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("evidence_files.id"), nullable=False
    )
    page_number: Mapped[int | None] = mapped_column(Integer)
    section: Mapped[str | None] = mapped_column(String(255))
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    # text = the PDF's own text; table = rows from a table; figure = AI description of a chart or
    # image; ocr = text read from a scanned page
    content_type: Mapped[str] = mapped_column(String(10), nullable=False, default="text",
                                              server_default="text")
    extraction_confidence: Mapped[float | None] = mapped_column(Float)  # OCR only, 0..1
    created_at: Mapped[datetime] = created_at_col()


class VideoFrame(Base):
    """Module 3: extracted frame; the JPEG lives on the filesystem. Caption = retrieval only."""

    __tablename__ = "video_frames"
    __table_args__ = (
        CheckConstraint("timestamp_seconds >= 0", name="ck_frame_ts_nonneg"),
        UniqueConstraint("evidence_id", "timestamp_seconds", name="uq_frame_evidence_ts"),
        Index("ix_video_frames_evidence_id", "evidence_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()  # deterministic; also the Chroma record id
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("evidence_files.id"), nullable=False
    )  # parent video
    timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)  # relative to storage root
    caption: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_col()


class TranscriptChunk(Base):
    """Module 3: timestamped transcript text from a video's audio."""

    __tablename__ = "transcript_chunks"
    __table_args__ = (
        CheckConstraint("end_time_seconds >= start_time_seconds", name="ck_transcript_time_order"),
        Index("ix_transcript_chunks_evidence_id", "evidence_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()  # deterministic; also the Chroma record id
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("evidence_files.id"), nullable=False
    )
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    start_time_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    end_time_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = created_at_col()


MESSAGE_ROLES = ("user", "assistant")
INPUT_MODES = ("text", "audio")
ANSWER_STATUSES = ("answered", "insufficient_evidence", "llm_unavailable", "invalid_output",
                   "clarification", "direct")
EXECUTION_STATUSES = ("success", "error")


class Conversation(Base):
    """Module 4: one chat thread within an inspection."""

    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_inspection_id", "inspection_id"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    inspection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inspections.id"), nullable=False
    )
    created_at: Mapped[datetime] = created_at_col()

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        # both messages of a turn share a transaction timestamp: the question comes first
        order_by="(Message.created_at, Message.role.desc())")


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(_in("role", MESSAGE_ROLES), name="ck_messages_role"),
        CheckConstraint(_in("input_mode", INPUT_MODES), name="ck_messages_input_mode"),
        CheckConstraint("intent_confidence IS NULL OR (intent_confidence >= 0 "
                        "AND intent_confidence <= 1)", name="ck_messages_intent_conf"),
        CheckConstraint("answer_status IS NULL OR " + _in("answer_status", ANSWER_STATUSES),
                        name="ck_messages_answer_status"),
        Index("ix_messages_conversation_id", "conversation_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    input_mode: Mapped[str] = mapped_column(String(10), nullable=False, default="text")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    intent_label: Mapped[str | None] = mapped_column(String(60))
    intent_confidence: Mapped[float | None] = mapped_column(Float)
    emotion_label: Mapped[str | None] = mapped_column(String(40))
    emotion_confidence: Mapped[float | None] = mapped_column(Float)
    answer_status: Mapped[str | None] = mapped_column(String(30))
    statements: Mapped[list[dict[str, object]] | None] = mapped_column(JSONB)
    warnings: Mapped[list[str] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = created_at_col()

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
    evidence: Mapped[list["MessageEvidence"]] = relationship(back_populates="message")


class MessageEvidence(Base):
    """Evidence offered to the LLM for one answer; `cited` marks what the answer used."""

    __tablename__ = "message_evidence"
    __table_args__ = (Index("ix_message_evidence_message_id", "message_id"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id"), nullable=False
    )
    evidence_key: Mapped[str] = mapped_column(String(10), nullable=False)
    source_type: Mapped[str] = mapped_column(String(40), nullable=False)
    source_record_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp_seconds: Mapped[float | None] = mapped_column(Float)
    cited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    message: Mapped[Message] = relationship(back_populates="evidence")


class WorkflowExecution(Base):
    """Module 6: one row per chat turn, used for the system-metrics view (FR-6)."""

    __tablename__ = "workflow_executions"
    __table_args__ = (
        CheckConstraint(_in("status", EXECUTION_STATUSES), name="ck_executions_status"),
        Index("ix_workflow_executions_inspection_id", "inspection_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    inspection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inspections.id"), nullable=False
    )
    message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id")
    )
    input_mode: Mapped[str] = mapped_column(String(10), nullable=False, default="text")
    intent_label: Mapped[str | None] = mapped_column(String(60))
    intent_confidence: Mapped[float | None] = mapped_column(Float)
    route: Mapped[str | None] = mapped_column(String(40))
    answer_status: Mapped[str | None] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    step_timings_ms: Mapped[dict[str, float] | None] = mapped_column(JSONB)
    trace_id: Mapped[str | None] = mapped_column(String(64))  # Langfuse trace for this turn
    total_ms: Mapped[float | None] = mapped_column(Float)
    input_tokens: Mapped[int | None] = mapped_column(Integer)  # LLM + vision calls of the turn
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = created_at_col()


FINDING_STATUSES = ("pending_review", "confirmed", "edited", "rejected")
FINDING_GENERATORS = ("ai", "inspector")
SEVERITIES = ("low", "medium", "high", "critical")
PROVENANCES = ("observed", "ml_signal", "llm_interpretation", "human_confirmed")
REPORT_STATUSES = ("draft", "under_review", "approved")


class Finding(Base):
    """Module 5. AI suggestions start pending_review and are never auto-confirmed.
    `original_text` keeps the AI's wording; `description` is what the inspector approved."""

    __tablename__ = "findings"
    __table_args__ = (
        CheckConstraint(_in("status", FINDING_STATUSES), name="ck_findings_status"),
        CheckConstraint(_in("generated_by", FINDING_GENERATORS), name="ck_findings_generated_by"),
        CheckConstraint("severity IS NULL OR " + _in("severity", SEVERITIES),
                        name="ck_findings_severity"),
        CheckConstraint(_in("provenance", PROVENANCES), name="ck_findings_provenance"),
        Index("ix_findings_inspection_id", "inspection_id"),
        Index("ix_findings_status", "status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    inspection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inspections.id"), nullable=False
    )
    source_message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id")
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    original_text: Mapped[str | None] = mapped_column(Text)
    severity: Mapped[str | None] = mapped_column(String(20))  # human-set only
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending_review")
    generated_by: Mapped[str] = mapped_column(String(20), nullable=False)
    provenance: Mapped[str] = mapped_column(String(30), nullable=False)
    reviewed_by: Mapped[str | None] = mapped_column(String(160))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()

    evidence: Mapped[list["FindingEvidence"]] = relationship(back_populates="finding")


class FindingEvidence(Base):
    __tablename__ = "finding_evidence"
    __table_args__ = (Index("ix_finding_evidence_finding_id", "finding_id"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    finding_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("findings.id"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(String(40), nullable=False)
    source_record_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp_seconds: Mapped[float | None] = mapped_column(Float)

    finding: Mapped[Finding] = relationship(back_populates="evidence")


class Report(Base):
    """Module 5. Versioned per inspection; `content` is the validated InspectionReport JSON."""

    __tablename__ = "reports"
    __table_args__ = (
        CheckConstraint(_in("status", REPORT_STATUSES), name="ck_reports_status"),
        CheckConstraint("version > 0", name="ck_reports_version_positive"),
        UniqueConstraint("inspection_id", "version", name="uq_reports_inspection_version"),
        Index("ix_reports_inspection_id", "inspection_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    inspection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inspections.id"), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    content: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    validation_issues: Mapped[list[dict[str, object]] | None] = mapped_column(JSONB)
    is_partial: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    pdf_path: Mapped[str | None] = mapped_column(Text)
    generated_by: Mapped[str] = mapped_column(String(160), nullable=False)
    approved_by: Mapped[str | None] = mapped_column(String(160))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = created_at_col()

    evidence: Mapped[list["ReportEvidence"]] = relationship(back_populates="report")


class ReportEvidence(Base):
    __tablename__ = "report_evidence"
    __table_args__ = (Index("ix_report_evidence_report_id", "report_id"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    report_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("reports.id"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(String(40), nullable=False)
    source_record_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)

    report: Mapped[Report] = relationship(back_populates="evidence")
