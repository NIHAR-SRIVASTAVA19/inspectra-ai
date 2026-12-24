"""Nodes 1-4: input, intent, context. Each returns only the state keys it changes."""
from sqlalchemy import select

from app.db.models import EvidenceFile
from app.repositories import conversations as conversation_repo
from app.repositories import inspections as inspection_repo
from app.workflow.conversation import MAX_HISTORY, ChatMessage, is_follow_up, resolve_query
from app.workflow.deps import WorkflowDeps
from app.workflow.routing import (
    choose_route,
    is_negated_action,
    is_question_not_command,
    route_for_question,
)
from app.workflow.state import Route, WorkflowState


def input_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    text = " ".join(state["user_text"].split())
    history = [ChatMessage(role=m.role, content=m.content) for m in
               conversation_repo.recent_messages(deps.db, state["conversation_id"], MAX_HISTORY)]
    return {"user_text": text, "messages": history, "query": resolve_query(text, history)}


def intent_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    intent = deps.classifier.predict(state["user_text"])
    vague = intent.is_fallback or intent.label == "general_conversation"
    if vague and state["query"] != state["user_text"]:
        # a follow-up says little on its own: let the same classifier read it with the
        # question it follows. A clear request ("log that as a finding") keeps its own intent.
        resolved = deps.classifier.predict(state["query"])
        intent = intent if resolved.is_fallback else resolved
    route = choose_route(intent)
    text = state["user_text"]
    if (route == Route.GENERAL and text.endswith("?") and is_follow_up(text)
            and state["query"] == text):
        route = Route.CLARIFY  # "when did that start?" with nothing for "that" to refer to
    if route in (Route.FINDING, Route.REPORT) and is_negated_action(text):
        route = Route.CLARIFY  # never write data when the inspector said not to
    if route == Route.FINDING and is_question_not_command(text):
        route = route_for_question(text)  # asking is not recording
    return {"intent": intent, "route": route}


def context_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    """Which kinds of processed evidence exist (used for honest 'not uploaded' messages)."""
    inspection = inspection_repo.get(deps.db, state["inspection_id"])
    assert inspection is not None  # checked by the API before the graph runs
    rows = deps.db.execute(select(EvidenceFile.file_type, EvidenceFile.document_role).where(
        EvidenceFile.inspection_id == inspection.id,
        EvidenceFile.processing_status == "processed")).all()
    availability = {
        "manuals": any(t == "document" and r == "manual" for t, r in rows),
        "past_reports": any(t == "document" and r == "historical_report" for t, r in rows),
        "telemetry": any(t == "csv" for t, _ in rows),
        "video": any(t == "video" for t, _ in rows),
    }
    return {"asset_id": inspection.asset_id, "availability": availability}
