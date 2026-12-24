from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import DocumentChunk
from app.ingestion.chunking import DocChunk


def replace_chunks(db: Session, evidence_id: UUID, chunks: list[DocChunk]) -> None:
    """Idempotent: replace all chunks of this evidence (ids are deterministic)."""
    db.execute(delete(DocumentChunk).where(DocumentChunk.evidence_id == evidence_id))
    db.add_all(
        DocumentChunk(id=c.id, evidence_id=evidence_id, page_number=c.page_number,
                      section=c.section, chunk_index=c.chunk_index, chunk_text=c.text,
                      content_type=c.content_type,
                      extraction_confidence=c.extraction_confidence)
        for c in chunks
    )


def list_chunks(db: Session, evidence_id: UUID) -> list[DocumentChunk]:
    return list(db.scalars(
        select(DocumentChunk).where(DocumentChunk.evidence_id == evidence_id)
        .order_by(DocumentChunk.chunk_index)
    ))
