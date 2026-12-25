"""Nodes that answer directly (no retrieval, no LLM): clarify, general, finding, report."""
from app.repositories import inspections as inspection_repo
from app.services import reports as reports_service
from app.services.finding_capture import draft_finding
from app.services.report_validator import ReportValidationError
from app.workflow.deps import WorkflowDeps
from app.workflow.routing import is_negated_action
from app.workflow.state import WorkflowState
from ml.build_dataset import OUT_OF_SCOPE

_LABEL_TEXT = {
    "asset_information": "asset details",
    "technical_explanation": "a technical explanation",
    "procedure_lookup": "a procedure",
    "historical_investigation": "past incidents or the video",
    "telemetry_investigation": "telemetry readings",
    "finding_recording": "recording a finding",
    "report_generation": "the report",
    "general_conversation": "something general",
}


def clarify_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    """When unsure, off topic or told not to act, we say so instead of guessing (FR-3)."""
    if is_negated_action(state["user_text"]):
        return {"final_text": "Understood. I haven't created or recorded anything.",
                "answer_status": "clarification"}
    if state["intent"].label == OUT_OF_SCOPE:
        return {"final_text": ("That seems to be outside this inspection. I can help with "
                               "procedures, readings, past incidents, findings and the report."),
                "answer_status": "clarification"}
    hidden = (OUT_OF_SCOPE, "general_conversation")  # not things to offer as options
    probs = {k: v for k, v in state["intent"].probabilities.items() if k not in hidden}
    top = [k for k, _ in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]]
    options = " or ".join(_LABEL_TEXT.get(k, k) for k in top)
    text = ("I'm not sure what you're asking for"
            + (f" — is it about {options}?" if options else ".")
            + " Could you rephrase or add a little more detail?")
    return {"final_text": text, "answer_status": "clarification"}


def general_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    return {"final_text": ("I can help with this inspection: look up manual procedures, "
                           "explain readings, check past incidents and the video, and "
                           "record findings. What would you like to know?"),
            "answer_status": "direct"}


def finding_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    """Drafts a PENDING finding from the inspector's words; persist_node saves it."""
    draft = draft_finding(deps.llm, state["user_text"])
    return {"finding_draft": draft, "answer_status": "direct",
            "final_text": (f"I saved a pending finding for your review: \"{draft.title}\". "
                           "It is not part of the report until you confirm it in the "
                           "Findings tab.")}


def report_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    """Generates a DRAFT report when the rules allow it; otherwise says exactly what is missing."""
    inspection = inspection_repo.get(deps.db, state["inspection_id"])
    assert inspection is not None
    try:
        reports_service.check_can_generate(deps.db, inspection)
    except reports_service.ReportNotAllowedError as exc:
        return {"final_text": f"I can't generate a report yet. {exc}.", "answer_status": "direct"}
    try:
        report = reports_service.generate_report(
            deps.db, inspection, deps.llm, deps.embedder, deps.vectors, deps.store)
    except ReportValidationError:
        deps.db.rollback()
        return {"final_text": "The report failed its evidence checks, so nothing was created.",
                "answer_status": "direct", "warnings": [*state.get("warnings", []),
                                                         "report_validation_failed"]}
    note = " It is partial: some AI-written sections were left out." if report.is_partial else ""
    return {"final_text": (f"Draft report v{report.version} created.{note} Read it and approve "
                           "it in step 4, Report."), "answer_status": "direct"}
