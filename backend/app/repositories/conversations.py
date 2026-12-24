from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Conversation, Message, MessageEvidence, WorkflowExecution


def get_or_create_conversation(
    db: Session, inspection_id: UUID, conversation_id: UUID | None
) -> Conversation | None:
    """Existing conversation (must belong to the inspection) or a new one. None if not found."""
    if conversation_id is None:
        created = Conversation(inspection_id=inspection_id)
        db.add(created)
        db.flush()
        return created
    existing = db.get(Conversation, conversation_id)
    return existing if existing and existing.inspection_id == inspection_id else None


def recent_messages(db: Session, conversation_id: UUID, limit: int = 6) -> list[Message]:
    rows = db.scalars(select(Message).where(Message.conversation_id == conversation_id)
                      .order_by(Message.created_at.desc(), Message.role).limit(limit))
    return list(reversed(list(rows)))


def add_message(db: Session, message: Message, evidence: list[MessageEvidence]) -> Message:
    db.add(message)
    db.flush()
    for e in evidence:
        e.message_id = message.id
    db.add_all(evidence)
    db.flush()
    return message


def add_execution(db: Session, execution: WorkflowExecution) -> None:
    db.add(execution)
    db.flush()


def user_messages(db: Session, inspection_id: UUID) -> list[Message]:
    """Everything the inspector said in this inspection, oldest first."""
    return list(db.scalars(
        select(Message).join(Conversation)
        .where(Conversation.inspection_id == inspection_id, Message.role == "user")
        .order_by(Message.created_at)))


def list_conversations(db: Session, inspection_id: UUID) -> list[Conversation]:
    return list(db.scalars(
        select(Conversation).where(Conversation.inspection_id == inspection_id)
        .options(selectinload(Conversation.messages).selectinload(Message.evidence))
        .order_by(Conversation.created_at)))
