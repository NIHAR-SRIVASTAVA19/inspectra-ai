"""Document ingestion processor: PDF -> pages -> chunks -> document_chunks -> Chroma index."""
from sqlalchemy.orm import Session

from app.db.models import EvidenceFile
from app.ingestion.chunking import chunk_pages
from app.ingestion.document import ExtractionLimits, FigureDescriber, extract_pages
from app.ingestion.ocr import OcrEngine
from app.repositories import documents as repo
from app.repositories import inspections as inspection_repo
from app.retrieval.chroma_store import VectorStore
from app.retrieval.indexer import index_document_chunks
from app.services.embedding_service import EmbeddingService
from app.storage.file_store import FileStore


def process_document(
    db: Session,
    evidence: EvidenceFile,
    store: FileStore,
    embedder: EmbeddingService,
    vectors: VectorStore,
    ocr: OcrEngine | None = None,
    describer: FigureDescriber | None = None,
    limits: ExtractionLimits = ExtractionLimits(),  # noqa: B008
) -> list[str]:
    """Returns warnings about anything that could not be read (they are shown with the file)."""
    content = store.absolute(evidence.storage_path).read_bytes()
    extraction = extract_pages(content, ocr=ocr, describer=describer, limits=limits)
    chunks = chunk_pages(evidence.id, extraction.pages)
    if not chunks:
        raise ValueError("PDF contained no text chunks")
    repo.replace_chunks(db, evidence.id, chunks)
    db.flush()
    inspection = inspection_repo.get(db, evidence.inspection_id)
    if inspection is None:
        raise ValueError("Inspection not found for evidence")
    # an embedding failure raises -> pipeline rolls back chunks and marks evidence failed
    index_document_chunks(evidence, inspection, repo.list_chunks(db, evidence.id), embedder,
                          vectors)
    kinds = {k: sum(1 for c in chunks if c.content_type == k) for k in ("table", "figure", "ocr")}
    summary = [f"{n} {k} chunk(s)" for k, n in kinds.items() if n]
    return ([f"Read {', '.join(summary)} besides plain text"] if summary else []) + (
        extraction.warnings)
