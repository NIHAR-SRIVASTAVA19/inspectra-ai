"""PDF extraction: text, tables, figures and scanned pages, with page numbers and sections.

What each kind of content becomes (every block records where it came from):

* ordinary digital text: the PDF's own text layer, exact (block kind `text`)
* a ruled table: found by PyMuPDF and written as "Column=value" row lines (`table`)
* a chart, photo or drawing: rendered and described by the vision model; its printed labels and
  caption are taken from the text layer, so they are exact (`figure`)
* a scanned page (a big image and almost no text): local OCR with per-line confidence (`ocr`)

Figure descriptions and OCR text are machine-made, so they are labelled as such all the way to the
answer. Anything that could not be read (OCR off, vision unavailable, page limits) is returned as
a warning instead of being dropped silently.
"""
import re
from dataclasses import dataclass, field
from statistics import median
from typing import Literal, Protocol

import pymupdf
from pydantic import BaseModel

from app.ingestion.ocr import OcrEngine, OcrLine

HEADER_FOOTER_FRACTION = 0.07  # ignore text in the top/bottom 7% of the page
_NUMBERED = re.compile(r"^\d+(\.\d+)*\.?\s+\S")
_TABLE_CAPTION = re.compile(r"^(table|tab\.)\s*\d+", re.IGNORECASE)
_FIGURE_CAPTION = re.compile(r"^(figure|fig\.)\s*\d+", re.IGNORECASE)
CAPTION_REACH_PT = 45.0  # a caption sits this close above/below its table or figure
MAX_LABEL_CHARS = 400
FIGURE_MARGIN_PT = 18.0  # titles and axis labels sit just outside the drawn area
_MAX_LABEL_LEN = 60

BlockKind = Literal["text", "table", "figure", "ocr"]


class DocumentExtractionError(ValueError):
    pass


class Block(BaseModel):
    text: str
    is_heading: bool = False
    kind: BlockKind = "text"
    confidence: float | None = None  # OCR only: mean line confidence, 0..1


class PageContent(BaseModel):
    page_number: int  # 1-based, as printed
    blocks: list[Block]


class Extraction(BaseModel):
    pages: list[PageContent]
    warnings: list[str] = []


class FigureDescriber(Protocol):
    def describe_figure(self, image_png: bytes) -> str: ...


@dataclass(frozen=True)
class ExtractionLimits:
    max_pages: int = 200
    max_ocr_pages: int = 40  # OCR costs a few seconds per page on CPU
    max_figures: int = 20  # each one is a vision-model call
    ocr_dpi: int = 150
    figure_dpi: int = 150
    ocr_min_confidence: float = 0.5  # OCR lines below this are dropped (and counted)
    min_figure_fraction: float = 0.03  # smaller than 3% of the page = icon/logo, not a figure
    scanned_max_text_chars: int = 40  # a page with less text than this and a big image is scanned
    scanned_min_image_cover: float = 0.6


@dataclass
class _Line:
    text: str
    bold: bool
    size: float
    bbox: pymupdf.Rect


@dataclass
class _Ctx:
    ocr: OcrEngine | None
    describer: FigureDescriber | None
    limits: ExtractionLimits
    warnings: list[str] = field(default_factory=list)
    ocr_pages: int = 0
    figures: int = 0


def _is_bold(span: dict[str, object]) -> bool:
    flags = int(span.get("flags", 0))  # type: ignore[call-overload]
    return bool(flags & 16) or "bold" in str(span.get("font", "")).lower()


# ---- geometry helpers --------------------------------------------------------------------
def _center_in(rect: pymupdf.Rect, inside: list[pymupdf.Rect]) -> bool:
    cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
    return any(r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1 for r in inside)


def _overlap_fraction(rect: pymupdf.Rect, other: pymupdf.Rect) -> float:
    inter = rect & other
    return 0.0 if inter.is_empty or rect.get_area() == 0 else inter.get_area() / rect.get_area()


def _merge_overlapping(rects: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    merged: list[pymupdf.Rect] = []
    for r in sorted(rects, key=lambda x: (x.y0, x.x0)):
        for i, m in enumerate(merged):
            if m.intersects(r):
                merged[i] = m | r
                break
        else:
            merged.append(pymupdf.Rect(r))
    return merged


def _image_cover(page: pymupdf.Page) -> float:
    area = page.rect.get_area()
    covered = sum((pymupdf.Rect(i["bbox"]) & page.rect).get_area() for i in page.get_image_info())
    return min(1.0, covered / area) if area else 0.0


# ---- digital pages -----------------------------------------------------------------------
def _text_lines(page: pymupdf.Page) -> list[_Line]:
    height = page.rect.height
    out: list[_Line] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            bbox = pymupdf.Rect(line["bbox"])
            if bbox.y0 < height * HEADER_FOOTER_FRACTION or bbox.y0 > height * (
                    1 - HEADER_FOOTER_FRACTION):
                continue
            out.append(_Line(" ".join(s["text"].strip() for s in spans),
                             all(_is_bold(s) for s in spans),
                             max(float(s["size"]) for s in spans), bbox))
    return out


def _table_block(rows: list[list[str | None]], title: str) -> Block | None:
    cleaned = [[(c or "").replace("\n", " ").strip() for c in row] for row in rows]
    cleaned = [r for r in cleaned if any(r)]
    if len(cleaned) < 2 or max(len(r) for r in cleaned) < 2:
        return None
    header = [h or f"Column {i + 1}" for i, h in enumerate(cleaned[0])]
    lines = [f"{title + '. ' if title else ''}Columns: {' | '.join(header)}"]
    for n, row in enumerate(cleaned[1:], 1):
        cells = [f"{header[i] if i < len(header) else f'Column {i + 1}'}={v}"
                 for i, v in enumerate(row) if v]
        lines.append(f"Row {n}: {'; '.join(cells)}")
    return Block(text="\n".join(lines), kind="table")


def _take_caption(lines: list[_Line], rect: pymupdf.Rect, pattern: re.Pattern[str]) -> str:
    """Remove and return a 'Table 1 ...' / 'Figure 2 ...' line just above or below `rect`."""
    for line in lines:
        near_above = 0 <= rect.y0 - line.bbox.y1 <= CAPTION_REACH_PT
        near_below = 0 <= line.bbox.y0 - rect.y1 <= CAPTION_REACH_PT
        if (near_above or near_below) and pattern.match(line.text):
            lines.remove(line)
            return line.text
    return ""


def _figure_rects(page: pymupdf.Page, tables: list[pymupdf.Rect],
                  limits: ExtractionLimits) -> list[pymupdf.Rect]:
    page_area = page.rect.get_area()
    found = [pymupdf.Rect(i["bbox"]) & page.rect for i in page.get_image_info()]
    try:
        found += [pymupdf.Rect(r) for r in page.cluster_drawings()]  # vector charts
    except Exception:  # an odd drawing must not stop the whole document
        pass
    keep: list[pymupdf.Rect] = []
    for rect in _merge_overlapping([r for r in found if not r.is_empty]):
        area = rect.get_area()
        if not limits.min_figure_fraction * page_area <= area <= 0.85 * page_area:
            continue
        if rect.width < 40 or rect.height < 40:
            continue
        if any(_overlap_fraction(rect, t) > 0.3 for t in tables):  # table ruling lines
            continue
        keep.append(rect)
    return keep


def _looks_like_label(line: _Line) -> bool:
    """A short title/axis label, not a heading or a sentence of body text."""
    text = line.text
    return (len(text) <= _MAX_LABEL_LEN and not line.bold and not _NUMBERED.match(text)
            and not text.endswith((".", ":", "?")))


def _digital_blocks(page: pymupdf.Page, ctx: _Ctx, body_size: float) -> list[Block]:
    lines = _text_lines(page)
    blocks: list[tuple[float, Block]] = []  # (y position, block) restores reading order

    table_rects: list[pymupdf.Rect] = []
    try:
        for table in page.find_tables().tables:
            rect = pymupdf.Rect(table.bbox)
            block = _table_block(table.extract(), _take_caption(lines, rect, _TABLE_CAPTION))
            if block:
                table_rects.append(rect)
                blocks.append((rect.y0, block))
    except Exception as exc:
        ctx.warnings.append(f"page {page.number + 1}: table detection failed ({exc})")
    lines = [line for line in lines if not _center_in(line.bbox, table_rects)]

    for rect in _figure_rects(page, table_rects, ctx.limits):
        caption = _take_caption(lines, rect, _FIGURE_CAPTION)
        zone = pymupdf.Rect(rect.x0 - 6, rect.y0 - FIGURE_MARGIN_PT, rect.x1 + 6,
                            rect.y1 + FIGURE_MARGIN_PT) & page.rect
        inside = [line for line in lines if _center_in(line.bbox, [rect])
                  or (_center_in(line.bbox, [zone]) and _looks_like_label(line))]
        lines = [line for line in lines if line not in inside]
        block = _describe_figure(page, zone, caption, inside, ctx)
        if block:
            blocks.append((rect.y0, block))

    return _merge_text_lines(blocks, lines, body_size)


def _describe_figure(page: pymupdf.Page, rect: pymupdf.Rect, caption: str,
                     labels: list[_Line], ctx: _Ctx) -> Block | None:
    where = f"page {page.number + 1}"
    if ctx.describer is None:
        ctx.warnings.append(f"{where}: a figure was skipped (no vision service configured)")
        return None
    if ctx.figures >= ctx.limits.max_figures:
        ctx.warnings.append(f"{where}: a figure was skipped (limit of "
                            f"{ctx.limits.max_figures} figures per document)")
        return None
    ctx.figures += 1
    png = page.get_pixmap(dpi=ctx.limits.figure_dpi, clip=rect).tobytes("png")
    try:
        description = ctx.describer.describe_figure(png).strip()
    except Exception as exc:  # one unreadable figure must not fail the whole document
        ctx.warnings.append(f"{where}: a figure could not be described ({type(exc).__name__})")
        return None
    if not description:
        return None
    text = f"{caption + ' ' if caption else ''}Figure description (AI-generated): {description}"
    text_in_figure = " ".join(line.text for line in labels)[:MAX_LABEL_CHARS]
    if text_in_figure:
        text += f" Text printed in the figure: {text_in_figure}"
    return Block(text=text, kind="figure")


def _merge_text_lines(blocks: list[tuple[float, Block]], lines: list[_Line],
                      body: float) -> list[Block]:
    """Turn the loose text lines into headings and paragraphs, interleaved with the tables and
    figures in top-to-bottom order."""
    out: list[tuple[float, Block]] = list(blocks)  # tables and figures, with their y position
    para: list[str] = []
    para_y = 0.0

    def flush() -> None:
        if para:
            out.append((para_y, Block(text=" ".join(para))))
            para.clear()

    for line in sorted(lines, key=lambda x: (x.bbox.y0, x.bbox.x0)):
        heading = line.bold and len(line.text) <= 100 and (
            bool(_NUMBERED.match(line.text)) or line.size > body * 1.1)
        if heading:
            flush()
            out.append((line.bbox.y0, Block(text=line.text, is_heading=True)))
            continue
        if not para:
            para_y = line.bbox.y0
        para.append(line.text)
        if line.text.endswith((".", ":", "?")):  # a line ending a sentence closes the paragraph
            flush()
    flush()
    return [b for _, b in sorted(out, key=lambda item: item[0])]


# ---- scanned pages -----------------------------------------------------------------------
def _is_scanned(page: pymupdf.Page, limits: ExtractionLimits) -> bool:
    text_chars = len(re.sub(r"\s", "", page.get_text()))
    return (text_chars < limits.scanned_max_text_chars
            and _image_cover(page) >= limits.scanned_min_image_cover)


def _ocr_blocks(page: pymupdf.Page, ctx: _Ctx) -> list[Block]:
    where = f"page {page.number + 1}"
    if ctx.ocr is None:
        ctx.warnings.append(f"{where}: looks scanned but OCR is disabled, so it was skipped")
        return []
    if ctx.ocr_pages >= ctx.limits.max_ocr_pages:
        ctx.warnings.append(f"{where}: scanned page skipped (limit of "
                            f"{ctx.limits.max_ocr_pages} OCR pages per document)")
        return []
    ctx.ocr_pages += 1
    pix = page.get_pixmap(dpi=ctx.limits.ocr_dpi)
    try:
        found = ctx.ocr.recognize(pix.tobytes("png"))
    except Exception as exc:
        ctx.warnings.append(f"{where}: OCR failed ({type(exc).__name__}: {exc})")
        return []
    height = float(pix.height)
    usable = [ln for ln in found if height * HEADER_FOOTER_FRACTION <= ln.y0
              <= height * (1 - HEADER_FOOTER_FRACTION)]
    kept = [ln for ln in usable if ln.confidence >= ctx.limits.ocr_min_confidence]
    if len(kept) < len(usable):
        ctx.warnings.append(f"{where}: {len(usable) - len(kept)} low-confidence OCR line(s) "
                            f"were dropped")
    return _ocr_paragraphs(kept)


def _is_ocr_heading(line: OcrLine, typical_char_width: float) -> bool:
    text = line.text.strip()
    larger = line.char_width > typical_char_width * 1.25  # clearly bigger type than the body
    numbered_title = (bool(_NUMBERED.match(text)) and len(text) <= 80
                      and not text.endswith((".", ":", "?")))
    return len(text) <= 100 and (larger or numbered_title)


def _ocr_paragraphs(lines: list[OcrLine]) -> list[Block]:
    """OCR gives lines, not paragraphs. Headings are detected per line (bigger type or a numbered
    title); a paragraph ends at a sentence end or after a clearly bigger vertical gap."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda ln: (ln.y0, ln.x0))
    typical = median(ln.char_width for ln in ordered)
    pitches = [b.y0 - a.y0 for a, b in zip(ordered, ordered[1:], strict=False) if b.y0 > a.y0]
    pitch = median(pitches) if pitches else 1.0
    blocks: list[Block] = []
    para: list[OcrLine] = []

    def flush() -> None:
        text = " ".join(ln.text.strip() for ln in para if ln.text.strip())
        if text:
            confidence = round(sum(ln.confidence for ln in para) / len(para), 3)
            blocks.append(Block(text=text, kind="ocr", confidence=confidence))
        para.clear()

    previous: OcrLine | None = None
    for line in ordered:
        if _is_ocr_heading(line, typical):
            flush()
            blocks.append(Block(text=line.text.strip(), is_heading=True, kind="ocr",
                                confidence=round(line.confidence, 3)))
        else:
            if previous is not None and para and line.y0 - previous.y0 > 1.6 * pitch:
                flush()  # a visible gap between paragraphs
            para.append(line)
            if line.text.rstrip().endswith((".", ":", "?")):
                flush()
        previous = line
    flush()
    return blocks


# ---- entry point -------------------------------------------------------------------------
def extract_pages(
    content: bytes,
    *,
    ocr: OcrEngine | None = None,
    describer: FigureDescriber | None = None,
    limits: ExtractionLimits = ExtractionLimits(),  # noqa: B008 - frozen, safe to share
) -> Extraction:
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise DocumentExtractionError(f"Cannot open PDF: {exc}") from exc
    if doc.needs_pass:
        doc.close()
        raise DocumentExtractionError("The PDF is password protected")
    if doc.page_count == 0:
        raise DocumentExtractionError("The PDF has no pages")

    ctx = _Ctx(ocr, describer, limits)
    if doc.page_count > limits.max_pages:
        ctx.warnings.append(f"only the first {limits.max_pages} of {doc.page_count} pages "
                            "were read")
    read = list(doc)[:limits.max_pages]
    scanned = {p.number: _is_scanned(p, limits) for p in read}
    sizes = [ln.size for p in read if not scanned[p.number] for ln in _text_lines(p)]
    body_size = median(sizes) if sizes else 0.0  # one body size for the whole document
    pages: list[PageContent] = []
    for page in read:
        blocks = (_ocr_blocks(page, ctx) if scanned[page.number]
                  else _digital_blocks(page, ctx, body_size))
        pages.append(PageContent(page_number=page.number + 1, blocks=blocks))
    doc.close()

    if not any(b.text.strip() for p in pages for b in p.blocks):
        detail = f": {'; '.join(ctx.warnings)}" if ctx.warnings else ""
        raise DocumentExtractionError(
            f"No extractable content (blank, or scanned with OCR unavailable){detail}")
    return Extraction(pages=pages, warnings=ctx.warnings)
