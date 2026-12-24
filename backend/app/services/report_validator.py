"""Checks a built report before it is stored (FR-8). Errors block the report; warnings are
saved with it and shown to the inspector.

Rules: every cited record must exist; LLM text is never labelled observed/human-confirmed;
human-confirmed text must restate a finding the inspector confirmed or edited; numbers in
system-written telemetry statements and in LLM statements must come from the cited evidence
(the inspector's own confirmed wording is not number-checked); uncited statements are flagged."""
from uuid import UUID

from sqlalchemy.orm import Session

from app.db.models import Finding
from app.schemas.provenance import EvidenceKind, Provenance
from app.schemas.report import InspectionReport, ValidationIssue
from app.services.answer_service import _numbers
from app.services.evidence_checker import resolve_reference
from app.services.findings import COUNTS_FOR_REPORT

LLM_SECTIONS = ("summary", "follow_up_actions")


class ReportValidationError(ValueError):
    def __init__(self, issues: list[ValidationIssue]) -> None:
        super().__init__("; ".join(i.message for i in issues if i.severity == "error"))
        self.issues = issues


def validate_report(db: Session, inspection_id: UUID, report: InspectionReport,
                    ) -> list[ValidationIssue]:
    """Returns all issues (and adds the 'uncited' flag to statements). Does not raise."""
    issues: list[ValidationIssue] = []

    def add(sev: str, code: str, section: str, msg: str) -> None:
        issues.append(ValidationIssue(severity=sev, code=code, section=section,
                                      message=msg))

    for section in report.sections:
        for st in section.statements:
            snippet = st.text[:60]
            resolved_text: list[str] = []
            for ref in st.evidence_refs:
                found = resolve_reference(db, inspection_id, ref.source_type,
                                          ref.source_record_id, asset_wide_documents=True)
                if found is None:
                    add("error", "missing_evidence", section.key,
                        f"Cited evidence {ref.source_type}:{ref.source_record_id} does not "
                        f"exist for this inspection ('{snippet}')")
                else:
                    resolved_text.append(f"{found.label} {found.text}")
            if not st.evidence_refs:
                st.flags = [*st.flags, "uncited"]
                add("warning", "uncited", section.key, f"Statement has no evidence: '{snippet}'")
            if section.key in LLM_SECTIONS and st.provenance != Provenance.LLM_INTERPRETATION:
                add("error", "llm_provenance", section.key,
                    f"LLM-written text must be labelled llm_interpretation: '{snippet}'")
            if section.key == "model_signals" and st.provenance != Provenance.ML_SIGNAL:
                add("error", "ml_provenance", section.key,
                    f"Model output must be labelled ml_signal: '{snippet}'")
            if st.provenance == Provenance.HUMAN_CONFIRMED:
                finding = db.get(Finding, st.finding_id) if st.finding_id else None
                if (finding is None or finding.status not in COUNTS_FOR_REPORT
                        or finding.provenance != Provenance.HUMAN_CONFIRMED):
                    add("error", "unconfirmed_marked_confirmed", section.key,
                        f"Text labelled human_confirmed is not a confirmed finding: '{snippet}'")
            # The inspector's own words are theirs to stand behind; system/LLM text is checked.
            checks_numbers = st.provenance != Provenance.HUMAN_CONFIRMED and (
                st.provenance == Provenance.LLM_INTERPRETATION or any(
                    r.source_type == EvidenceKind.TELEMETRY_ANALYSIS for r in st.evidence_refs))
            if checks_numbers and resolved_text:
                allowed = _numbers(" ".join(resolved_text))
                extra = _numbers(st.text) - allowed
                if extra:
                    add("error", "number_mismatch", section.key,
                        f"Numbers {sorted(extra)} are not in the cited evidence: '{snippet}'")
    if report.is_partial and report.partial_reason:
        add("warning", "partial_report", "summary", report.partial_reason)
    return issues


def require_valid(issues: list[ValidationIssue]) -> None:
    if any(i.severity == "error" for i in issues):
        raise ReportValidationError(issues)
