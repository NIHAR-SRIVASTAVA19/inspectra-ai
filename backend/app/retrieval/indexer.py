"""Indexing: embed first, then swap the evidence's vectors, so a failed embedding call never
leaves Chroma half-updated. Chroma ids are the deterministic Postgres ids."""
from typing import Any
from uuid import UUID

from app.db.models import DocumentChunk, EvidenceFile, Inspection, TranscriptChunk, VideoFrame
from app.retrieval.chroma_store import VectorStore
from app.services.embedding_service import EmbeddingService

SOURCE_DOCUMENT = "document_chunk"
SOURCE_TRANSCRIPT = "transcript_chunk"
SOURCE_FRAME = "video_frame"


def embedding_text(chunk: DocumentChunk) -> str:
    """Text that is embedded: section title gives the chunk its context."""
    return f"{chunk.section}\n{chunk.chunk_text}" if chunk.section else chunk.chunk_text


def _base_meta(
    evidence: EvidenceFile, inspection: Inspection, embedder: EmbeddingService, source: str
) -> dict[str, Any]:
    return {
        "asset_id": str(inspection.asset_id), "inspection_id": str(inspection.id),
        "evidence_id": str(evidence.id), "source_type": source,
        "document_role": evidence.document_role or "", "file_name": evidence.file_name,
        "embedding_model": embedder.name,
    }


def _swap(
    store: VectorStore,
    evidence_id: str,
    ids: list[str],
    vectors: list[list[float]],
    texts: list[str],
    metas: list[dict[str, Any]],
    source: str,
) -> None:
    store.delete_evidence(evidence_id, source)
    store.upsert(ids, vectors, texts, metas)


def index_document_chunks(
    evidence: EvidenceFile,
    inspection: Inspection,
    chunks: list[DocumentChunk],
    embedder: EmbeddingService,
    store: VectorStore,
) -> int:
    vectors = embedder.embed_documents([embedding_text(c) for c in chunks]) if chunks else []
    metas: list[dict[str, Any]] = []
    for c in chunks:
        meta = {**_base_meta(evidence, inspection, embedder, SOURCE_DOCUMENT),
                "chunk_id": str(c.id)}
        if c.page_number is not None:
            meta["page_number"] = c.page_number
        if c.section:
            meta["section"] = c.section
        meta["content_type"] = c.content_type
        if c.extraction_confidence is not None:
            meta["extraction_confidence"] = c.extraction_confidence
        metas.append(meta)
    _swap(store, str(evidence.id), [str(c.id) for c in chunks], vectors,
          [c.chunk_text for c in chunks], metas, SOURCE_DOCUMENT)
    return len(chunks)


def index_transcript_chunks(
    evidence: EvidenceFile,
    inspection: Inspection,
    chunks: list[TranscriptChunk],
    embedder: EmbeddingService,
    store: VectorStore,
) -> int:
    vectors = embedder.embed_documents([c.chunk_text for c in chunks]) if chunks else []
    metas = [{**_base_meta(evidence, inspection, embedder, SOURCE_TRANSCRIPT),
              "chunk_id": str(c.id), "start_time": c.start_time_seconds,
              "end_time": c.end_time_seconds} for c in chunks]
    _swap(store, str(evidence.id), [str(c.id) for c in chunks], vectors,
          [c.chunk_text for c in chunks], metas, SOURCE_TRANSCRIPT)
    return len(chunks)


def index_frame_captions(
    evidence: EvidenceFile,
    inspection: Inspection,
    frames: list[VideoFrame],
    embedder: EmbeddingService,
    store: VectorStore,
) -> int:
    """Only captioned frames are indexed. The caption is a retrieval aid, never evidence."""
    captioned = [f for f in frames if f.caption]
    vectors = embedder.embed_documents([f.caption or "" for f in captioned]) if captioned else []
    metas = [{**_base_meta(evidence, inspection, embedder, SOURCE_FRAME),
              "frame_id": str(f.id), "video_id": str(evidence.id),
              "timestamp_seconds": f.timestamp_seconds} for f in captioned]
    _swap(store, str(evidence.id), [str(f.id) for f in captioned], vectors,
          [f.caption or "" for f in captioned], metas, SOURCE_FRAME)
    return len(captioned)


def evidence_vector_ids(store: VectorStore, evidence_id: UUID) -> int:
    return store.count_evidence(str(evidence_id))
