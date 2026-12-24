"""Merge short STT segments into retrieval-sized, timestamped chunks (original times kept)."""
import uuid

from pydantic import BaseModel

from app.services.stt_service import TranscriptSegment

MIN_CHUNK_SECONDS = 8.0
MAX_CHUNK_SECONDS = 30.0
MAX_CHUNK_CHARS = 600
MAX_GAP_SECONDS = 2.0  # never merge across a silence: it would blur the timestamps
_NAMESPACE = uuid.UUID("6f1c2f0e-3b6a-4a55-9d3e-4b8f2c1a7e10")


class TranscriptChunkData(BaseModel):
    id: uuid.UUID
    start: float
    end: float
    text: str


def transcript_chunk_id(evidence_id: uuid.UUID, index: int) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"{evidence_id}:transcript:{index}")


def chunk_transcript(
    evidence_id: uuid.UUID, segments: list[TranscriptSegment]
) -> list[TranscriptChunkData]:
    groups: list[list[TranscriptSegment]] = []
    current: list[TranscriptSegment] = []
    for seg in sorted(segments, key=lambda s: s.start):
        if current:
            span = seg.end - current[0].start
            chars = sum(len(s.text) for s in current) + len(seg.text)
            closed = current[-1].end - current[0].start >= MIN_CHUNK_SECONDS
            gap = seg.start - current[-1].end
            if (closed or gap > MAX_GAP_SECONDS or span > MAX_CHUNK_SECONDS
                    or chars > MAX_CHUNK_CHARS):
                groups.append(current)
                current = []
        current.append(seg)
    if current:
        groups.append(current)
    return [
        TranscriptChunkData(id=transcript_chunk_id(evidence_id, i), start=g[0].start,
                            end=max(s.end for s in g), text=" ".join(s.text for s in g))
        for i, g in enumerate(groups)
    ]
