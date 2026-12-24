"""Semantic retrieval over document chunks (manuals + historical reports).
Returns evidence with its source reference; deciding 'is this enough?' is the workflow's job."""
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from app.retrieval.chroma_store import VectorStore
from app.retrieval.indexer import SOURCE_DOCUMENT
from app.services.embedding_service import EmbeddingService


class RetrievedChunk(BaseModel):
    chunk_id: UUID
    evidence_id: UUID
    score: float
    text: str
    source_type: str
    file_name: str
    document_role: str
    page_number: int | None = None  # documents
    section: str | None = None  # documents
    content_type: str = "text"  # documents: text | table | figure | ocr
    extraction_confidence: float | None = None  # documents read by OCR
    start_time: float | None = None  # transcripts (seconds in the source video)
    end_time: float | None = None


def build_filter(
    inspection_id: UUID | None,
    asset_id: UUID | None,
    roles: list[str] | None,
    source_types: list[str] | None = None,
) -> dict[str, Any]:
    types = source_types or [SOURCE_DOCUMENT]
    clauses: list[dict[str, Any]] = [
        {"source_type": types[0]} if len(types) == 1 else {"source_type": {"$in": types}}]
    if inspection_id:
        clauses.append({"inspection_id": str(inspection_id)})
    if asset_id:
        clauses.append({"asset_id": str(asset_id)})
    if roles:
        clauses.append({"document_role": {"$in": roles}})
    return {"$and": clauses} if len(clauses) > 1 else clauses[0]


def retrieve_documents(
    query: str,
    embedder: EmbeddingService,
    store: VectorStore,
    *,
    inspection_id: UUID | None = None,
    asset_id: UUID | None = None,
    roles: list[str] | None = None,
    source_types: list[str] | None = None,
    k: int = 5,
) -> list[RetrievedChunk]:
    """roles: ['manual'] for procedures/explanations, ['historical_report'] for history.
    source_types: defaults to documents; add 'transcript_chunk' to search video transcripts.
    (Video frames are searched by the separate frame retriever.)"""
    flt = build_filter(inspection_id, asset_id, roles, source_types)
    # the same file uploaded to several inspections of an asset must not fill every slot
    unique: dict[tuple[str, str], Any] = {}
    for h in store.query(embedder.embed_query(query), k * 3, flt):
        unique.setdefault((str(h.metadata.get("document_role", "")), h.text), h)
    hits = list(unique.values())[:k]
    return [
        RetrievedChunk(
            chunk_id=UUID(str(h.metadata["chunk_id"])),
            evidence_id=UUID(str(h.metadata["evidence_id"])), score=h.score, text=h.text,
            source_type=str(h.metadata["source_type"]), file_name=str(h.metadata["file_name"]),
            document_role=str(h.metadata.get("document_role", "")),
            page_number=h.metadata.get("page_number"), section=h.metadata.get("section"),
            content_type=str(h.metadata.get("content_type", "text")),
            extraction_confidence=h.metadata.get("extraction_confidence"),
            start_time=h.metadata.get("start_time"), end_time=h.metadata.get("end_time"))
        for h in hits
    ]
