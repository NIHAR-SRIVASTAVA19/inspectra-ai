"""Runs one chat turn through the workflow and shapes the response."""
import logging
from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.db.models import WorkflowExecution
from app.observability.tracing import TurnTrace, now, use_turn
from app.repositories import conversations as repo
from app.schemas.chat import ChatResponse, EvidenceOut, FrameOut, IntentOut
from app.workflow.deps import WorkflowDeps
from app.workflow.graph import build_graph
from app.workflow.state import WorkflowState, total_ms

log = logging.getLogger(__name__)


class ChatError(RuntimeError):
    pass


def run_chat_turn(
    deps: WorkflowDeps,
    inspection_id: UUID,
    conversation_id: UUID,
    text: str,
    input_mode: str = "text",
    emotion_label: str | None = None,
    emotion_confidence: float | None = None,
    emotion_usable: bool = False,
    extra_timings_ms: dict[str, float] | None = None,
) -> ChatResponse:
    trace_id = uuid4().hex
    turn = deps.tracer.begin(trace_id, "chat_turn", text, {
        "inspection_id": str(inspection_id), "input_mode": input_mode,
        "emotion_label": emotion_label})
    initial: WorkflowState = {
        "trace_id": trace_id,
        "inspection_id": inspection_id, "conversation_id": conversation_id,
        "input_mode": input_mode, "user_text": text, "emotion_label": emotion_label,
        "emotion_confidence": emotion_confidence, "emotion_usable": emotion_usable,
        "warnings": [], "step_timings": dict(extra_timings_ms or {})}
    db: Session = deps.db
    try:
        with use_turn(turn):
            state: WorkflowState = build_graph(deps).invoke(initial)
        db.commit()
    except Exception as exc:
        db.rollback()
        turn.finish({"status": "error"}, f"{type(exc).__name__}")
        log.exception("chat turn failed")
        repo.add_execution(db, WorkflowExecution(
            inspection_id=inspection_id, input_mode=input_mode, status="error",
            trace_id=trace_id, input_tokens=turn.tokens.get("input"),
            output_tokens=turn.tokens.get("output"),
            error=f"{type(exc).__name__}: {exc}"[:500]))
        db.commit()
        raise ChatError("The assistant hit an internal error; nothing was saved.") from exc

    _record_voice_steps(turn, extra_timings_ms)
    answer = state.get("answer")
    cited = {k for s in (answer.statements if answer else []) for k in s.evidence_keys}
    intent = state["intent"]
    timings = state.get("step_timings", {})
    turn.finish({"answer_status": state["answer_status"], "route": str(state["route"]),
                 "answer_chars": len(state["final_text"]), "total_ms": total_ms(timings)})
    return ChatResponse(
        conversation_id=conversation_id, message_id=state["message_id"],
        answer_status=state["answer_status"], text=state["final_text"],
        statements=answer.statements if answer else [],
        evidence=[EvidenceOut(key=e.key, kind=e.kind.value, source_id=e.source_id,
                              label=e.label, text=e.text,
                              timestamp_seconds=e.timestamp_seconds, cited=e.key in cited)
                  for e in state.get("evidence", [])],
        frames=[FrameOut(frame_id=i.frame_id, video_id=i.video_id,
                         timestamp_seconds=i.timestamp_seconds, status=i.status,
                         shows_what_was_asked=i.shows_what_was_asked, description=i.description)
                for i in state.get("interpretations", [])],
        intent=IntentOut(label=intent.label, confidence=intent.confidence,
                         is_fallback=intent.is_fallback, threshold=intent.threshold),
        route=str(state["route"]), warnings=state.get("warnings", []),
        step_timings_ms=timings, total_ms=total_ms(timings),
        finding_id=state.get("finding_id"), trace_id=trace_id)


def _record_voice_steps(turn: TurnTrace, timings: dict[str, float] | None) -> None:
    """STT and SER ran before the workflow started: show them as spans of the same trace."""
    for name, ms in (timings or {}).items():
        end = now()
        turn.step(name, end - timedelta(milliseconds=ms), end)
