"""Generation and persistence nodes."""
import logging
from uuid import UUID

from app.db.models import Message, MessageEvidence, WorkflowExecution
from app.repositories import conversations as repo
from app.schemas.llm import AnswerResult, AnswerStatement
from app.schemas.provenance import EvidenceKind
from app.schemas.visual import VisualClaim
from app.services import findings as findings_service
from app.services.answer_service import generate_answer
from app.services.evidence_checker import CHAT_MESSAGE, ResolvedEvidence
from app.workflow.conversation import history_lines, is_follow_up
from app.workflow.deps import WorkflowDeps
from app.workflow.grounding import NO_FRAME_MESSAGE, ground_claims
from app.workflow.nodes_evidence import RETRIEVAL_UNAVAILABLE
from app.workflow.routing import expects_frame
from app.workflow.state import Route, WorkflowState, total_ms

log = logging.getLogger(__name__)

WARNING_TEXT = {
    "no_manuals": "No manual has been uploaded for this inspection.",
    "manuals_from_earlier_inspection": "This inspection has no manual of its own, so manuals "
                                       "from earlier inspections of this asset were used.",
    "no_readings_for_sensor": "This inspection has no readings for the sensor you asked about.",
    "no_telemetry": "No telemetry data is available for this inspection, so no readings "
                    "were analysed.",
    "frames_not_interpreted": "The vision model was unavailable, so video frames could not "
                              "be checked; nothing is claimed about them.",
    "no_supporting_frame": NO_FRAME_MESSAGE,
    "no_video": "No video has been processed for this inspection, so nothing can be confirmed "
                "from video.",
    "no_readings_in_window": "No telemetry readings fall in the time you asked about.",
    RETRIEVAL_UNAVAILABLE: "Search is currently unavailable, so I could not look up evidence.",
}


def format_answer(result: AnswerResult) -> str:
    if result.status == "answered":
        return "\n".join(f"{s.text} " + "".join(f"[{k}]" for k in s.evidence_keys)
                         for s in result.statements)
    return result.message or ""


NARRATION_PREFIX = "The narration says (this is not visual proof): "
PAST_REPORT_PREFIX = "A past report says (not what the video shows now): "


def _visual_answer(state: WorkflowState, result: AnswerResult) -> AnswerResult:
    """When the user asks about the picture, the frames that were checked must lead the answer
    and narration must never pass for something seen. Built in code, not left to the LLM."""
    if not expects_frame(state["query"], state["route"]) or result.status == "llm_unavailable":
        return result
    evidence = state.get("evidence", [])
    frames = sorted((e for e in evidence if e.kind == EvidenceKind.VIDEO_FRAME),
                    key=lambda e: e.timestamp_seconds or 0.0)
    spoken = {e.key for e in evidence if e.kind == EvidenceKind.TRANSCRIPT_CHUNK}
    # on the history route the only documents retrieved are past reports
    past = {e.key for e in evidence if e.kind == EvidenceKind.DOCUMENT_CHUNK
            and state["route"] == Route.HISTORY}
    frame_keys = {e.key for e in frames}

    def labelled(s: AnswerStatement) -> AnswerStatement:
        keys = set(s.evidence_keys)
        prefix = (NARRATION_PREFIX if keys <= spoken
                  else PAST_REPORT_PREFIX if keys <= past | spoken else "")
        return s.model_copy(update={"text": prefix + s.text})

    statements = sorted((labelled(s) for s in result.statements),
                        key=lambda s: not frame_keys & set(s.evidence_keys))
    if not frames or any(frame_keys & set(s.evidence_keys) for s in statements):
        return result.model_copy(update={"statements": statements})
    times = ", ".join(f"{e.timestamp_seconds:.1f}s" for e in frames)
    seen = AnswerStatement(text=f"The video shows this at {times}. {frames[0].text}",
                           evidence_keys=[e.key for e in frames])
    return result.model_copy(update={"status": "answered", "message": None,
                                     "statements": [seen, *statements]})


def _missing_frame(state: WorkflowState, result: AnswerResult) -> str | None:
    """Visual grounding (FR-5): when the user expects the video to show something and no
    statement cites a frame that was interpreted and shows it, say so."""
    if not expects_frame(state["query"], state["route"]):
        return None
    if not state["availability"]["video"]:
        return "no_video"
    if "frames_not_interpreted" in state.get("warnings", []):
        return None  # already explained: the frames could not be checked at all
    frames = {e.key: e.source_id for e in state.get("evidence", [])
              if e.kind == EvidenceKind.VIDEO_FRAME}
    claims = [VisualClaim(text=s.text,
                          frame_ids=[frames[k] for k in s.evidence_keys if k in frames])
              for s in result.statements]
    grounded = ground_claims(claims, state.get("interpretations", [])).any_grounded
    return None if grounded else "no_supporting_frame"


def generate_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    hint = state.get("emotion_label") if state.get("emotion_usable") else None
    history = state.get("messages", []) if is_follow_up(state["user_text"]) else []
    result = generate_answer(deps.llm, state["user_text"], state.get("evidence", []), hint,
                             history_lines(history))
    result = _visual_answer(state, result)
    warnings = list(state.get("warnings", []))
    if missing := _missing_frame(state, result):
        warnings.append(missing)
    notes = [WARNING_TEXT[w] for w in warnings if w in WARNING_TEXT]
    text = format_answer(result)
    if notes:
        text = " ".join(notes) + ("\n" + text if text else "")
    return {"answer": result, "final_text": text, "answer_status": result.status,
            "warnings": warnings}


def _save_finding(state: WorkflowState, deps: WorkflowDeps, user_message_id: UUID) -> UUID | None:
    """Pending finding linked to the inspector's message plus whatever evidence the previous
    answer in this conversation cited (the thing the inspector is most likely recording)."""
    draft = state.get("finding_draft")
    if draft is None:
        return None
    refs: list[ResolvedEvidence] = [ResolvedEvidence(
        CHAT_MESSAGE, user_message_id, "inspector message", state["user_text"])]
    for m in reversed(repo.recent_messages(deps.db, state["conversation_id"], 6)):
        if m.role == "assistant" and m.id != user_message_id:
            for e in m.evidence:
                if e.cited:
                    refs.append(ResolvedEvidence(e.source_type, e.source_record_id, e.label,
                                                 e.text, e.timestamp_seconds))
            break
    finding = findings_service.create_pending(
        deps.db, state["inspection_id"], draft.title, draft.description, draft.generated_by,
        draft.provenance, user_message_id, refs)
    return finding.id


def persist_node(state: WorkflowState, deps: WorkflowDeps) -> WorkflowState:
    """Store the user turn, the assistant turn with its evidence, and the execution record."""
    intent = state["intent"]
    answer = state.get("answer")
    cited = {k for s in (answer.statements if answer else []) for k in s.evidence_keys}
    user_msg = repo.add_message(deps.db, Message(
        conversation_id=state["conversation_id"], role="user",
        input_mode=state.get("input_mode", "text"), content=state["user_text"],
        intent_label=intent.label, intent_confidence=intent.confidence,
        emotion_label=state.get("emotion_label"),
        emotion_confidence=state.get("emotion_confidence")), [])
    # before the assistant row exists, so "the previous answer" really is the previous one
    finding_id = _save_finding(state, deps, user_msg.id)
    statements = ([s.model_dump(mode="json") for s in answer.statements] if answer else None)
    evidence_rows = [MessageEvidence(
        evidence_key=e.key, source_type=e.kind.value, source_record_id=e.source_id,
        label=e.label, text=e.text, timestamp_seconds=e.timestamp_seconds,
        cited=e.key in cited) for e in state.get("evidence", [])]
    assistant = repo.add_message(deps.db, Message(
        conversation_id=state["conversation_id"], role="assistant", input_mode="text",
        content=state["final_text"], answer_status=state["answer_status"],
        statements=statements, warnings=state.get("warnings") or None), evidence_rows)
    timings = state.get("step_timings", {})
    repo.add_execution(deps.db, WorkflowExecution(
        inspection_id=state["inspection_id"], message_id=assistant.id,
        input_mode=state.get("input_mode", "text"), intent_label=intent.label,
        intent_confidence=intent.confidence, route=str(state["route"]),
        answer_status=state["answer_status"], status="success",
        step_timings_ms=timings, total_ms=total_ms(timings), trace_id=state.get("trace_id")))
    update: WorkflowState = {"message_id": assistant.id, "user_message_id": user_msg.id}
    if finding_id:
        update["finding_id"] = finding_id
    return update
