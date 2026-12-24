"""Chunking: section-aware, never crosses a page boundary, so every chunk has exactly one page
reference. IDs are deterministic so re-ingestion upserts instead of duplicating."""
import uuid

from pydantic import BaseModel

from app.ingestion.document import Block, PageContent

MAX_CHARS = 900
OVERLAP_CHARS = 150
_NAMESPACE = uuid.UUID("6f1c2f0e-3b6a-4a55-9d3e-4b8f2c1a7e10")


class DocChunk(BaseModel):
    id: uuid.UUID
    chunk_index: int
    page_number: int
    section: str | None
    text: str
    content_type: str = "text"  # text | table | figure | ocr
    extraction_confidence: float | None = None  # OCR only


def chunk_id(evidence_id: uuid.UUID, chunk_index: int) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"{evidence_id}:doc:{chunk_index}")


def _split_long(text: str) -> list[str]:
    """Split text longer than MAX_CHARS on word boundaries with a small overlap."""
    if len(text) <= MAX_CHARS:
        return [text]
    words, parts, current = text.split(), [], ""
    for w in words:
        if len(current) + len(w) + 1 > MAX_CHARS and current:
            parts.append(current)
            current = current[-OVERLAP_CHARS:].split(" ", 1)[-1] + " " + w
        else:
            current = f"{current} {w}".strip()
    if current:
        parts.append(current)
    return parts


def _split_table(text: str) -> list[str]:
    """Pack whole rows into chunks; every chunk repeats the 'Columns:' line so a row is never
    separated from its column names."""
    if len(text) <= MAX_CHARS:
        return [text]
    header, *rows = text.split("\n")
    parts: list[str] = []
    current = header
    for row in rows:
        if len(current) + len(row) + 1 > MAX_CHARS and current != header:
            parts.append(current)
            current = header
        current = f"{current}\n{row}"
    parts.append(current)
    return parts


class _Chunker:
    """Accumulates paragraphs of one kind within one page and section, then emits chunks."""

    def __init__(self, evidence_id: uuid.UUID) -> None:
        self.evidence_id = evidence_id
        self.chunks: list[DocChunk] = []
        self._text = ""
        self._kind = "text"
        self._confidences: list[float] = []

    def emit(self, page: int, section: str | None, text: str, kind: str = "text",
             confidence: float | None = None) -> None:
        parts = _split_table(text) if kind == "table" else _split_long(text)
        for part in parts:
            idx = len(self.chunks)
            self.chunks.append(DocChunk(
                id=chunk_id(self.evidence_id, idx), chunk_index=idx, page_number=page,
                section=section, text=part, content_type=kind, extraction_confidence=confidence))

    def flush(self, page: int, section: str | None) -> None:
        if self._text:
            mean = (round(sum(self._confidences) / len(self._confidences), 3)
                    if self._confidences else None)
            self.emit(page, section, self._text, self._kind, mean)
        self._text, self._confidences = "", []

    def add_text(self, page: int, section: str | None, block: Block) -> None:
        if self._text and (len(self._text) + len(block.text) + 1 > MAX_CHARS
                           or block.kind != self._kind):
            self.flush(page, section)
        self._kind = block.kind
        self._text = f"{self._text} {block.text}".strip()
        if block.confidence is not None:
            self._confidences.append(block.confidence)


def chunk_pages(evidence_id: uuid.UUID, pages: list[PageContent]) -> list[DocChunk]:
    chunker = _Chunker(evidence_id)
    section: str | None = None  # carries across pages until the next heading
    for page in pages:
        for block in page.blocks:
            if block.is_heading:
                chunker.flush(page.page_number, section)
                section = block.text
            elif block.kind in ("table", "figure"):  # always a chunk of their own
                chunker.flush(page.page_number, section)
                chunker.emit(page.page_number, section, block.text, block.kind)
            else:
                chunker.add_text(page.page_number, section, block)
        chunker.flush(page.page_number, section)  # chunks never cross a page
    return chunker.chunks
