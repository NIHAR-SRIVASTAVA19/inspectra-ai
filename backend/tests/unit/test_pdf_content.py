"""PDF reading beyond plain text: tables, figures (raster + vector), scanned pages, limits."""
import json
import uuid
from pathlib import Path

import pymupdf
import pytest

from app.ingestion.chunking import MAX_CHARS, chunk_pages
from app.ingestion.document import (
    Block,
    DocumentExtractionError,
    ExtractionLimits,
    PageContent,
    extract_pages,
)
from app.ingestion.ocr import FakeOcr, OcrLine
from app.services.vlm_service import FakeVision

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3] / "data" / "synthetic"
EXTRA = ROOT / "docs_extra"
TABLES_PDF = (EXTRA / "R12_Fan_Log_Tables_and_Charts.pdf").read_bytes()
SCANNED_PDF = (EXTRA / "R12_Scanned_Service_Record.pdf").read_bytes()
EV = uuid.UUID("22222222-2222-2222-2222-222222222222")


def _line(text: str, y: float, conf: float = 0.95, width_per_char: float = 10.0) -> OcrLine:
    return OcrLine(text=text, confidence=conf, x0=100, y0=y, x1=100 + width_per_char * len(text),
                   y1=y + 40)


class Broken:
    """A describer that always fails."""

    def describe_figure(self, image_png: bytes) -> str:
        raise RuntimeError("vision down")


# ---- tables ------------------------------------------------------------------------------
def test_ruled_table_becomes_rows_with_column_names_and_its_caption() -> None:
    pages = extract_pages(TABLES_PDF, describer=FakeVision()).pages
    tables = [b for b in pages[0].blocks if b.kind == "table"]
    assert len(tables) == 1
    lines = tables[0].text.split("\n")
    assert lines[0] == ("Table 1. Fan speed readings on 18 November 2026. "
                        "Columns: Fan | Position | Speed (rpm) | Limit (rpm) | Status")
    assert lines[3] == ("Row 3: Fan=Fan 3; Position=Rear left; Speed (rpm)=2400; "
                        "Limit (rpm)=3000; Status=BELOW LIMIT")
    assert len(lines) == 5  # header + 4 data rows
    # the table's cells are NOT also read as loose text, and the caption is not duplicated
    loose = " ".join(b.text for b in pages[0].blocks if b.kind == "text")
    assert "6090" not in loose and "Rear left" not in loose and "Table 1. Fan" not in loose
    assert "Fan 3 is the only fan below its 3000 rpm limit." in loose


def test_every_table_number_matches_the_ground_truth() -> None:
    truth = json.loads((EXTRA / "ground_truth.json").read_text())[
        "R12_Fan_Log_Tables_and_Charts.pdf"]["table_rows"]
    table = next(b for b in extract_pages(TABLES_PDF, describer=FakeVision()).pages[0].blocks
                 if b.kind == "table")
    for row in truth[1:]:
        assert any(all(cell in line for cell in row) for line in table.text.split("\n"))


def test_long_tables_split_by_rows_and_repeat_the_column_names() -> None:
    rows = "\n".join(f"Row {i}: Fan=Fan {i}; Speed (rpm)={6000 + i}" for i in range(1, 60))
    text = f"Columns: Fan | Speed (rpm)\n{rows}"
    chunks = chunk_pages(EV, [PageContent(page_number=1, blocks=[
        Block(text=text, kind="table")])])
    assert len(chunks) > 1 and all(c.content_type == "table" for c in chunks)
    assert all(c.text.startswith("Columns: Fan | Speed (rpm)\n") and len(c.text) <= MAX_CHARS
               for c in chunks)
    rebuilt = "\n".join(line for c in chunks for line in c.text.split("\n")[1:])
    assert rebuilt == rows  # no row lost, none duplicated


# ---- figures -----------------------------------------------------------------------------
def test_raster_and_vector_charts_are_described_with_captions_and_printed_labels() -> None:
    out = extract_pages(TABLES_PDF, describer=FakeVision())
    figures = [b for b in out.pages[1].blocks if b.kind == "figure"]
    assert len(figures) == 2 and out.warnings == []
    raster, vector = figures
    assert raster.text.startswith("Figure 1. Fan 3 speed fell below the 3000 rpm limit")
    assert "Figure description (AI-generated)" in raster.text
    assert vector.text.startswith("Figure 2. Exhaust temperature rose")
    # the vector chart's printed values come from the text layer, so they are exact
    assert "Text printed in the figure:" in vector.text and "41.9" in vector.text


def test_figures_are_skipped_with_a_warning_when_no_vision_service() -> None:
    out = extract_pages(TABLES_PDF, describer=None)
    assert not any(b.kind == "figure" for p in out.pages for b in p.blocks)
    assert sum("no vision service" in w for w in out.warnings) == 2
    assert any(b.kind == "table" for b in out.pages[0].blocks)  # the rest still works


def test_a_failing_vision_service_does_not_fail_the_document() -> None:
    out = extract_pages(TABLES_PDF, describer=Broken())
    assert sum("could not be described" in w for w in out.warnings) == 2
    assert any(b.kind == "table" for b in out.pages[0].blocks)


def test_figure_limit_is_enforced() -> None:
    out = extract_pages(TABLES_PDF, describer=FakeVision(),
                        limits=ExtractionLimits(max_figures=1))
    assert sum(b.kind == "figure" for p in out.pages for b in p.blocks) == 1
    assert any("limit of 1 figures" in w for w in out.warnings)


def test_ruling_lines_of_a_table_are_not_mistaken_for_a_figure() -> None:
    page_one = extract_pages(TABLES_PDF, describer=FakeVision()).pages[0]
    assert not any(b.kind == "figure" for b in page_one.blocks)


# ---- scanned pages -----------------------------------------------------------------------
def test_scanned_page_is_read_by_ocr_with_headings_and_confidence() -> None:
    ocr = FakeOcr([
        _line("Service Record SR-2026-118", 200, width_per_char=18),  # bigger type
        _line("Fan 3 bearing was replaced.", 280),
        _line("Torque was set to 1.2 Nm.", 345, conf=0.85),
    ])
    out = extract_pages(SCANNED_PDF, ocr=ocr)
    assert ocr.calls == 1 and out.warnings == []
    page = out.pages[0]
    assert [(b.text, b.is_heading, b.kind) for b in page.blocks] == [
        ("Service Record SR-2026-118", True, "ocr"),
        ("Fan 3 bearing was replaced.", False, "ocr"),
        ("Torque was set to 1.2 Nm.", False, "ocr")]
    chunk = chunk_pages(EV, out.pages)[0]
    assert chunk.content_type == "ocr" and chunk.section == "Service Record SR-2026-118"
    assert chunk.extraction_confidence == pytest.approx(0.9)  # mean of 0.95 and 0.85


def test_low_confidence_ocr_lines_are_dropped_and_reported() -> None:
    ocr = FakeOcr([_line("Clear sentence here.", 280), _line("x#@~ ;;", 345, conf=0.2)])
    out = extract_pages(SCANNED_PDF, ocr=ocr)
    assert [b.text for b in out.pages[0].blocks] == ["Clear sentence here."]
    assert any("1 low-confidence OCR line" in w for w in out.warnings)


def test_scanned_pdf_without_ocr_is_rejected_with_a_clear_message() -> None:
    with pytest.raises(DocumentExtractionError, match="scanned with OCR unavailable"):
        extract_pages(SCANNED_PDF, ocr=None)


def test_ocr_crash_is_reported_not_silent() -> None:
    with pytest.raises(DocumentExtractionError):
        extract_pages(SCANNED_PDF, ocr=FakeOcr(fail=True))  # nothing else to read


def test_ocr_page_limit_is_enforced() -> None:
    doc = pymupdf.open(stream=SCANNED_PDF, filetype="pdf")
    doc.insert_pdf(pymupdf.open(stream=SCANNED_PDF, filetype="pdf"))
    ocr = FakeOcr([_line("Some readable sentence.", 280)])
    out = extract_pages(doc.tobytes(), ocr=ocr, limits=ExtractionLimits(max_ocr_pages=1))
    assert ocr.calls == 1 and any("limit of 1 OCR pages" in w for w in out.warnings)
    assert len(out.pages[1].blocks) == 0  # the second scanned page was skipped, not invented


def test_a_mixed_document_reads_digital_and_scanned_pages_each_their_own_way() -> None:
    doc = pymupdf.open(stream=TABLES_PDF, filetype="pdf")
    doc.insert_pdf(pymupdf.open(stream=SCANNED_PDF, filetype="pdf"))
    out = extract_pages(doc.tobytes(), ocr=FakeOcr([_line("Scanned sentence here.", 280)]),
                        describer=FakeVision())
    kinds = [sorted({b.kind for b in p.blocks}) for p in out.pages]
    assert kinds == [["table", "text"], ["figure", "text"], ["ocr"]]
    assert [p.page_number for p in out.pages] == [1, 2, 3]


def test_digital_pdfs_never_trigger_ocr() -> None:
    ocr = FakeOcr([_line("should never be used", 280)])
    extract_pages(TABLES_PDF, ocr=ocr, describer=FakeVision())
    assert ocr.calls == 0


# ---- safety ------------------------------------------------------------------------------
def test_password_protected_pdf_is_rejected() -> None:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "secret", fontname="helv")
    locked = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(DocumentExtractionError, match="password protected"):
        extract_pages(locked)


def test_page_limit_is_enforced_and_reported() -> None:
    doc = pymupdf.open()
    for i in range(5):
        doc.new_page().insert_text((72, 100), f"Page {i + 1} has a sentence.", fontname="helv")
    out = extract_pages(doc.tobytes(), limits=ExtractionLimits(max_pages=3))
    assert len(out.pages) == 3 and any("first 3 of 5 pages" in w for w in out.warnings)


def test_original_documents_are_read_exactly_as_before() -> None:
    """Regression: table/figure detection must not invent content in plain documents."""
    total = 0
    for pdf in sorted((ROOT / "docs").glob("*.pdf")):
        out = extract_pages(pdf.read_bytes(), describer=FakeVision())
        assert out.warnings == []
        chunks = chunk_pages(EV, out.pages)
        assert {c.content_type for c in chunks} == {"text"}
        total += len(chunks)
    assert total == 40  # the corpus the retrieval evaluation was run on
