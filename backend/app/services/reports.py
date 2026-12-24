"""Report lifecycle: generate (draft) -> submit (under_review) -> approve (approved).

Generation is allowed only in `findings_review` with at least one confirmed/edited finding.
Approving a report completes the inspection, in one transaction."""
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Inspection, Report, ReportEvidence
from app.repositories import findings as findings_repo
from app.repositories import reports as repo
from app.retrieval.chroma_store import VectorStore
from app.schemas.report import InspectionReport
from app.services.embedding_service import EmbeddingService
from app.services.findings import COUNTS_FOR_REPORT
from app.services.inspection_rules import check_transition
from app.services.llm_service import LLMService
from app.services.report_builder import build_report
from app.services.report_pdf import render_pdf
from app.services.report_validator import require_valid, validate_report
from app.storage.file_store import FileStore


class ReportNotAllowedError(ValueError):
    """A business-rule refusal (maps to HTTP 409)."""


def check_can_generate(db: Session, inspection: Inspection) -> None:
    if inspection.status != "findings_review":
        raise ReportNotAllowedError(
            f"Reports can only be generated while the inspection is 'findings_review' "
            f"(it is '{inspection.status}')")
    findings = findings_repo.list_for_inspection(db, inspection.id)
    if not any(f.status in COUNTS_FOR_REPORT for f in findings):
        raise ReportNotAllowedError(
            "No confirmed or edited findings yet: review the pending findings first")


def generate_report(
    db: Session, inspection: Inspection, llm: LLMService, embedder: EmbeddingService,
    vectors: VectorStore, store: FileStore,
) -> Report:
    check_can_generate(db, inspection)
    version = repo.next_version(db, inspection.id)
    inspector = get_settings().inspector_name
    content = build_report(db, inspection, version, inspector, llm, embedder, vectors)
    issues = validate_report(db, inspection.id, content)
    require_valid(issues)  # raises ReportValidationError; nothing is stored
    pdf_path = store.write_bytes(store.report_path(inspection.asset_id, inspection.id, version),
                                 render_pdf(content))
    try:
        report = repo.add(db, Report(
            inspection_id=inspection.id, version=version, status="draft",
            content=content.model_dump(mode="json"),
            validation_issues=[i.model_dump(mode="json") for i in issues],
            is_partial=content.is_partial, pdf_path=pdf_path, generated_by=inspector),
            _evidence_rows(content))
        db.flush()
    except Exception:
        store.absolute(pdf_path).unlink(missing_ok=True)
        raise
    return report


def _evidence_rows(content: InspectionReport) -> list[ReportEvidence]:
    seen: dict[tuple[str, UUID], ReportEvidence] = {}
    for section in content.sections:
        for st in section.statements:
            for r in st.evidence_refs:
                seen.setdefault((r.source_type, r.source_record_id), ReportEvidence(
                    source_type=r.source_type, source_record_id=r.source_record_id,
                    label=r.label))
    return list(seen.values())


def _require_latest(db: Session, report: Report) -> None:
    if report.version != repo.next_version(db, report.inspection_id) - 1:
        raise ReportNotAllowedError("A newer report version exists; only the latest can advance")


def submit_for_review(db: Session, report: Report) -> Report:
    if report.status != "draft":
        raise ReportNotAllowedError(f"Only a draft can be submitted (this is '{report.status}')")
    _require_latest(db, report)
    report.status = "under_review"
    db.flush()
    return report


def approve(db: Session, report: Report) -> Report:
    if report.status != "under_review":
        raise ReportNotAllowedError(
            f"Only a report under review can be approved (this is '{report.status}')")
    _require_latest(db, report)
    inspection = db.get(Inspection, report.inspection_id)
    assert inspection is not None
    check_transition(inspection.status, "completed")  # type: ignore[arg-type]
    now = datetime.now(UTC)
    report.status = "approved"
    report.approved_by = get_settings().inspector_name
    report.approved_at = now
    inspection.status = "completed"
    inspection.completed_at = now
    db.flush()
    return report
