"""Video ingestion processor: audio -> STT transcript chunks, frames -> captions, then index.

Order matters for consistency: all external work (ffmpeg, STT, VLM, embeddings) happens before
any database change is committed; a failure raises and the pipeline rolls back and marks the
evidence failed, so a retry starts clean.
"""
import logging
import tempfile
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import EvidenceFile, TranscriptChunk, VideoFrame
from app.ingestion.transcript_chunking import chunk_transcript
from app.ingestion.video import (
    ExtractedFrame,
    VideoProcessingError,
    extract_audio,
    extract_frames,
    has_audio_stream,
    video_duration,
)
from app.repositories import inspections as inspection_repo
from app.repositories import video as repo
from app.retrieval.chroma_store import VectorStore
from app.retrieval.indexer import index_frame_captions, index_transcript_chunks
from app.services.embedding_service import EmbeddingService
from app.services.stt_service import SpeechToText, TranscriptSegment
from app.services.vlm_service import VisionError, VisionService
from app.storage.file_store import FileStore

log = logging.getLogger(__name__)
END_TOLERANCE_S = 2.0
_NAMESPACE = uuid.UUID("6f1c2f0e-3b6a-4a55-9d3e-4b8f2c1a7e10")


def frame_id(evidence_id: uuid.UUID, timestamp_seconds: float) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"{evidence_id}:frame:{round(timestamp_seconds * 1000)}")


def _transcribe(video: Path, stt: SpeechToText) -> list[TranscriptSegment]:
    if not has_audio_stream(video):
        return []  # silent video: frames are still useful
    with tempfile.TemporaryDirectory() as tmp:  # raw audio is temporary, never retained/logged
        audio = extract_audio(video, Path(tmp) / "audio.mp3")
        return stt.transcribe_file(audio).segments


def within_duration(segments: list[TranscriptSegment],
                    duration: float) -> list[TranscriptSegment]:
    """Speech cannot start or end after the recording does. Whisper invents such segments over
    trailing silence, so they are dropped; a small overshoot is only rounding and is clamped."""
    kept = [s for s in segments
            if s.start < duration and s.end <= duration + END_TOLERANCE_S]
    if len(kept) < len(segments):
        log.warning("dropped %d transcript segment(s) past the end of the video",
                    len(segments) - len(kept))
    return [s.model_copy(update={"end": min(s.end, duration)}) for s in kept]


def _caption_all(frames: list[ExtractedFrame], vlm: VisionService) -> list[str | None]:
    captions: list[str | None] = []
    for f in frames:
        try:
            captions.append(vlm.caption(f.jpeg))
        except VisionError as exc:
            log.warning("caption failed at %.1fs: %s", f.timestamp_seconds, exc)
            captions.append(None)
    if frames and not any(captions):
        raise VisionError("Frame captioning failed for every frame (check VLM availability)")
    return captions


def process_video(
    db: Session,
    evidence: EvidenceFile,
    store: FileStore,
    stt: SpeechToText,
    vlm: VisionService,
    embedder: EmbeddingService,
    vectors: VectorStore,
) -> tuple[int, int]:
    """Returns (transcript_chunk_count, frame_count)."""
    settings = get_settings()
    video = store.absolute(evidence.storage_path)
    inspection = inspection_repo.get(db, evidence.inspection_id)
    if inspection is None:
        raise ValueError("Inspection not found for evidence")

    segments = within_duration(_transcribe(video, stt), video_duration(video))
    extracted = extract_frames(video, settings.frame_interval_s, settings.max_frames_per_video)
    if not extracted:
        raise VideoProcessingError("No frames could be extracted")
    captions = _caption_all(extracted, vlm)

    frames_dir = video.parent.parent / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rel_dir = Path(evidence.storage_path).parent.parent / "frames"
    frame_rows: list[VideoFrame] = []
    for f, caption in zip(extracted, captions, strict=True):
        name = f"frame_{round(f.timestamp_seconds * 1000):08d}.jpg"
        (frames_dir / name).write_bytes(f.jpeg)
        frame_rows.append(VideoFrame(
            id=frame_id(evidence.id, f.timestamp_seconds), evidence_id=evidence.id,
            timestamp_seconds=f.timestamp_seconds, storage_path=(rel_dir / name).as_posix(),
            caption=caption))
    transcript_rows = [
        TranscriptChunk(id=c.id, evidence_id=evidence.id, chunk_text=c.text,
                        start_time_seconds=c.start, end_time_seconds=c.end)
        for c in chunk_transcript(evidence.id, segments)]

    index_transcript_chunks(evidence, inspection, transcript_rows, embedder, vectors)
    index_frame_captions(evidence, inspection, frame_rows, embedder, vectors)
    repo.replace_video_data(db, evidence.id, transcript_rows, frame_rows)
    return len(transcript_rows), len(frame_rows)
