from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.db.models import TranscriptChunk, VideoFrame


def replace_video_data(
    db: Session,
    evidence_id: UUID,
    transcripts: list[TranscriptChunk],
    frames: list[VideoFrame],
) -> None:
    """Idempotent: a re-run replaces all derived rows of this video."""
    db.execute(delete(TranscriptChunk).where(TranscriptChunk.evidence_id == evidence_id))
    db.execute(delete(VideoFrame).where(VideoFrame.evidence_id == evidence_id))
    db.add_all(transcripts)
    db.add_all(frames)


def get_frame(db: Session, frame_id: UUID) -> VideoFrame | None:
    return db.get(VideoFrame, frame_id)
