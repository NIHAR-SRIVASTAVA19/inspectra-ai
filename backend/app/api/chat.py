from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.models import Conversation
from app.db.session import get_session
from app.repositories import conversations as repo
from app.repositories import inspections as inspection_repo
from app.schemas.chat import ChatRequest, ChatResponse, ConversationOut
from app.services.chat import ChatError, run_chat_turn
from app.services.workflow_deps import build_deps

router = APIRouter(prefix="/inspections/{inspection_id}", tags=["chat"])
CHAT_STATUSES = ("in_progress", "findings_review")


def _open_inspection(db: Session, inspection_id: UUID) -> None:
    inspection = inspection_repo.get(db, inspection_id)
    if inspection is None:
        raise HTTPException(404, "Inspection not found")
    if inspection.status not in CHAT_STATUSES:
        raise HTTPException(409, f"Chat is available while the inspection is "
                                 f"{' or '.join(CHAT_STATUSES)}, not '{inspection.status}'")


@router.post("/conversations", response_model=ConversationOut, status_code=201)
def start_conversation(
    inspection_id: UUID, db: Session = Depends(get_session)
) -> Conversation | None:
    """An empty conversation, so that typed and spoken turns can share it from the start."""
    _open_inspection(db, inspection_id)
    conv = repo.get_or_create_conversation(db, inspection_id, None)
    db.commit()
    return conv


@router.post("/chat", response_model=ChatResponse)
def chat(
    inspection_id: UUID, body: ChatRequest, db: Session = Depends(get_session)
) -> ChatResponse:
    _open_inspection(db, inspection_id)
    conv = repo.get_or_create_conversation(db, inspection_id, body.conversation_id)
    if conv is None:
        raise HTTPException(404, "Conversation not found for this inspection")
    db.commit()
    try:
        return run_chat_turn(build_deps(db), inspection_id, conv.id, body.text)
    except ChatError as exc:
        raise HTTPException(500, str(exc)) from exc


@router.get("/conversations", response_model=list[ConversationOut])
def conversations(
    inspection_id: UUID, db: Session = Depends(get_session)
) -> list[Conversation]:
    if inspection_repo.get(db, inspection_id) is None:
        raise HTTPException(404, "Inspection not found")
    return repo.list_conversations(db, inspection_id)
