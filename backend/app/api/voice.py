"""Voice signalling: the browser POSTs its WebRTC offer, gets the answer back, then audio and
events flow peer-to-peer (RTP + data channel). Text chat remains the fallback at any time."""
import asyncio
import logging
import uuid
from uuid import UUID

from aiortc import RTCSessionDescription
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.session import get_session_factory
from app.repositories import conversations as conv_repo
from app.repositories import inspections as inspection_repo
from app.services import providers
from app.voice.session import VoiceSession
from app.voice.webrtc import VoiceConnection

log = logging.getLogger(__name__)
router = APIRouter(prefix="/inspections/{inspection_id}/voice", tags=["voice"])
VOICE_STATUSES = ("in_progress", "findings_review")

_connections: dict[str, VoiceConnection] = {}


class OfferIn(BaseModel):
    sdp: str
    type: str = "offer"
    conversation_id: UUID | None = None


class AnswerOut(BaseModel):
    sdp: str
    type: str
    session_id: str
    conversation_id: UUID


async def close_all() -> None:
    for conn in list(_connections.values()):
        await conn.close()
    _connections.clear()


@router.post("/offer", response_model=AnswerOut)
async def offer(
    inspection_id: UUID, body: OfferIn,
    factory: sessionmaker[Session] = Depends(get_session_factory),  # noqa: B008
) -> AnswerOut:
    with factory() as db:
        inspection = inspection_repo.get(db, inspection_id)
        if inspection is None:
            raise HTTPException(404, "Inspection not found")
        if inspection.status not in VOICE_STATUSES:
            raise HTTPException(409, f"Voice is available while the inspection is "
                                     f"{' or '.join(VOICE_STATUSES)}, not '{inspection.status}'")
        conv = conv_repo.get_or_create_conversation(db, inspection_id, body.conversation_id)
        if conv is None:
            raise HTTPException(404, "Conversation not found for this inspection")
        db.commit()
        conversation_id = conv.id

    s = get_settings()
    session_id = uuid.uuid4().hex
    conn = VoiceConnection(session_id, asyncio.get_running_loop())
    session = VoiceSession(
        session_id, inspection_id, conversation_id, factory, conn.send_event,
        providers.get_stt_service(), providers.get_emotion_service(), providers.get_tts_service(),
        silence_ms=s.voice_silence_ms, min_speech_ms=s.voice_min_speech_ms,
        max_turn_s=s.voice_max_turn_s)
    conn.attach(session)
    _connections[session_id] = conn

    @conn.pc.on("connectionstatechange")
    async def on_state() -> None:
        if conn.pc.connectionState in ("failed", "closed"):
            _connections.pop(session_id, None)
            await conn.close()

    try:
        await conn.pc.setRemoteDescription(RTCSessionDescription(body.sdp, body.type))
        await conn.pc.setLocalDescription(await conn.pc.createAnswer())
    except Exception as exc:
        _connections.pop(session_id, None)
        await conn.close()
        raise HTTPException(400, f"Could not negotiate the voice connection: {exc}") from exc
    local = conn.pc.localDescription
    return AnswerOut(sdp=local.sdp, type=local.type, session_id=session_id,
                     conversation_id=conversation_id)


@router.delete("/sessions/{session_id}", status_code=204)
async def close_session(inspection_id: UUID, session_id: str) -> None:
    conn = _connections.pop(session_id, None)
    if conn is None or conn.session is None or conn.session._inspection_id != inspection_id:
        raise HTTPException(404, "Voice session not found")
    await conn.close()
