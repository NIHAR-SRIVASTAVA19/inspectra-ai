"""Wires the three visual steps for one visual question (retrieval -> interpretation).
Grounding happens later, once the LLM has produced claims (workflow/grounding.py)."""
from uuid import UUID

from sqlalchemy.orm import Session

from app.repositories import video as video_repo
from app.retrieval.chroma_store import VectorStore
from app.retrieval.frame_retriever import retrieve_frames
from app.schemas.visual import FrameCandidate, FrameInterpretation
from app.services.embedding_service import EmbeddingService
from app.services.visual_interpretation import DEFAULT_MAX_FRAMES, interpret_frames
from app.services.vlm_service import VisionService
from app.storage.file_store import FileStore


def db_image_loader(db: Session, store: FileStore):  # type: ignore[no-untyped-def]
    """Loads the ORIGINAL extracted frame JPEG (not the caption) for interpretation."""

    def load(frame_id: UUID) -> bytes:
        frame = video_repo.get_frame(db, frame_id)
        if frame is None:
            raise OSError(f"frame {frame_id} not found")
        return store.absolute(frame.storage_path).read_bytes()

    return load


def investigate_visual_question(
    db: Session,
    question: str,
    inspection_id: UUID,
    embedder: EmbeddingService,
    vectors: VectorStore,
    vlm: VisionService,
    store: FileStore,
    k: int = 5,
    max_interpret: int = DEFAULT_MAX_FRAMES,
) -> tuple[list[FrameCandidate], list[FrameInterpretation]]:
    candidates = retrieve_frames(question, embedder, vectors, inspection_id=inspection_id, k=k)
    interpretations = interpret_frames(candidates, question, vlm, db_image_loader(db, store),
                                       max_interpret)
    return candidates, interpretations
