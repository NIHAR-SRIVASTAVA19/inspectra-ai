"""Findings: AI suggestions stay `pending_review` until the inspector acts on them.

State machine (pure, unit-tested): pending_review -> confirmed | edited | rejected (terminal).
Only a human action can make a finding `human_confirmed`; the AI can never confirm."""
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Finding, FindingEvidence
from app.repositories import findings as repo
from app.schemas.findings import EvidenceRefIn, FindingCreate, FindingReview, ReviewAction
from app.services.evidence_checker import ResolvedEvidence, resolve_reference

REVIEW_RESULT: dict[ReviewAction, str] = {
    "confirm": "confirmed", "edit": "edited", "reject": "rejected"}
COUNTS_FOR_REPORT = ("confirmed", "edited")


class FindingStateError(ValueError):
    pass


class InvalidEvidenceError(ValueError):
    pass


def next_status(current: str, action: ReviewAction) -> str:
    if current != "pending_review":
        raise FindingStateError(f"Finding is already '{current}'; it can't be reviewed again")
    return REVIEW_RESULT[action]


def _resolve_all(db: Session, inspection_id: UUID, refs: list[EvidenceRefIn]) -> list[
        ResolvedEvidence]:
    out: list[ResolvedEvidence] = []
    for r in refs:
        found = resolve_reference(db, inspection_id, r.source_type, r.source_record_id)
        if found is None:
            raise InvalidEvidenceError(
                f"Evidence {r.source_type}:{r.source_record_id} does not exist in this inspection")
        out.append(found)
    return out


def _link(found: list[ResolvedEvidence]) -> list[FindingEvidence]:
    return [FindingEvidence(source_type=f.source_type, source_record_id=f.source_id,
                            label=f.label, timestamp_seconds=f.timestamp_seconds)
            for f in found]


def create_manual(db: Session, inspection_id: UUID, data: FindingCreate) -> Finding:
    found = _resolve_all(db, inspection_id, data.evidence)
    inspector = get_settings().inspector_name
    finding = Finding(
        inspection_id=inspection_id, title=data.title.strip(),
        description=data.description.strip(), severity=data.severity, status="confirmed",
        generated_by="inspector", provenance="human_confirmed", reviewed_by=inspector,
        reviewed_at=datetime.now(UTC))
    return repo.add(db, finding, _link(found))


def create_pending(
    db: Session, inspection_id: UUID, title: str, description: str, generated_by: str,
    provenance: str, source_message_id: UUID | None, evidence: list[ResolvedEvidence],
) -> Finding:
    """A suggestion awaiting review. `original_text` records exactly what was suggested."""
    finding = Finding(
        inspection_id=inspection_id, source_message_id=source_message_id, title=title,
        description=description, original_text=description, status="pending_review",
        generated_by=generated_by, provenance=provenance)
    return repo.add(db, finding, _link(evidence))


def review(db: Session, finding: Finding, body: FindingReview) -> Finding:
    finding.status = next_status(finding.status, body.action)
    if body.action == "edit":
        finding.title = (body.title or finding.title).strip()
        finding.description = (body.description or finding.description).strip()
    if body.action != "reject":
        finding.provenance = "human_confirmed"
        if body.severity:
            finding.severity = body.severity
    finding.reviewed_by = get_settings().inspector_name
    finding.reviewed_at = datetime.now(UTC)
    db.flush()
    return finding
