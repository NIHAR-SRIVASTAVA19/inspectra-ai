"""Visual RETRIEVAL: find frames likely to be relevant by searching their captions.

This module only locates candidates. It never claims anything is visible: that requires
interpreting the actual frame (services/visual_interpretation.py) and grounding
(workflow/grounding.py)."""
from uuid import UUID

from app.retrieval.chroma_store import VectorStore
from app.retrieval.indexer import SOURCE_FRAME
from app.retrieval.text_retriever import build_filter
from app.schemas.visual import FrameCandidate
from app.services.embedding_service import EmbeddingService


def retrieve_frames(
    query: str,
    embedder: EmbeddingService,
    store: VectorStore,
    *,
    inspection_id: UUID | None = None,
    asset_id: UUID | None = None,
    k: int = 5,
) -> list[FrameCandidate]:
    flt = build_filter(inspection_id, asset_id, None, [SOURCE_FRAME])
    hits = store.query(embedder.embed_query(query), k, flt)
    return [
        FrameCandidate(
            frame_id=UUID(str(h.metadata["frame_id"])),
            video_id=UUID(str(h.metadata["video_id"])),
            timestamp_seconds=float(h.metadata["timestamp_seconds"]),
            score=h.score, retrieval_caption=h.text, file_name=str(h.metadata["file_name"]))
        for h in hits
    ]
