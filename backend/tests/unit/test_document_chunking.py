import uuid
from pathlib import Path

import pymupdf
import pytest

from app.ingestion.chunking import MAX_CHARS, chunk_id, chunk_pages
from app.ingestion.document import Block, DocumentExtractionError, PageContent, extract_pages
from app.telemetry.thresholds import load_thresholds

pytestmark = pytest.mark.unit
EV = uuid.UUID("11111111-1111-1111-1111-111111111111")
DOCS = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "docs"


def _page(n: int, *blocks: tuple[str, bool]) -> PageContent:
    return PageContent(page_number=n, blocks=[Block(text=t, is_heading=h) for t, h in blocks])


def test_chunks_keep_page_and_section_and_carry_section_across_pages() -> None:
    pages = [
        _page(1, ("4 Limits", True), ("Inlet max 27.", False), ("4.2 Exhaust", True),
              ("Exhaust max 38.", False)),
        _page(2, ("Sustained heat means low airflow.", False), ("5 Cooling", True),
              ("Fan min 3000 rpm.", False)),
    ]
    chunks = chunk_pages(EV, pages)
    got = [(c.page_number, c.section, c.text) for c in chunks]
    assert got == [
        (1, "4 Limits", "Inlet max 27."),
        (1, "4.2 Exhaust", "Exhaust max 38."),
        (2, "4.2 Exhaust", "Sustained heat means low airflow."),  # section carried over
        (2, "5 Cooling", "Fan min 3000 rpm."),
    ]
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]


def test_ids_are_deterministic() -> None:
    pages = [_page(1, ("A", True), ("text one.", False))]
    assert chunk_pages(EV, pages)[0].id == chunk_pages(EV, pages)[0].id == chunk_id(EV, 0)
    assert chunk_id(EV, 0) != chunk_id(uuid.uuid4(), 0)


def test_long_text_is_split_within_limit_and_page() -> None:
    long = " ".join(f"word{i}" for i in range(600))
    chunks = chunk_pages(EV, [_page(3, ("S", True), (long, False))])
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHARS + 20 and c.page_number == 3 for c in chunks)
    # no content lost
    assert "word0" in chunks[0].text and "word599" in chunks[-1].text


def test_extractor_detects_headings_and_ignores_header_footer() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((56, 30), "RUNNING HEADER", fontname="helv", fontsize=8)
    page.insert_text((56, 100), "2 Cooling", fontname="hebo", fontsize=14)
    page.insert_text((56, 130), "Fans must run above minimum speed.", fontname="helv",
                     fontsize=10)
    page.insert_text((250, 820), "Page 1 of 1", fontname="helv", fontsize=8)
    pages = extract_pages(doc.tobytes()).pages
    assert [(b.text, b.is_heading) for b in pages[0].blocks] == [
        ("2 Cooling", True), ("Fans must run above minimum speed.", False)]


def test_blank_or_invalid_pdf_is_rejected() -> None:
    doc = pymupdf.open()
    doc.new_page()
    with pytest.raises(DocumentExtractionError, match="No extractable content"):
        extract_pages(doc.tobytes())
    with pytest.raises(DocumentExtractionError):
        extract_pages(b"not a pdf")


def test_manual_sections_and_limits_match_threshold_config() -> None:
    """The synthetic manual and thresholds.yaml must state the same limits."""
    pages = extract_pages((DOCS / "R12_Cooling_Power_Environmental_Manual.pdf").read_bytes()).pages
    chunks = chunk_pages(EV, pages)
    by_section = {c.section: c.text for c in chunks if c.section}
    th = load_thresholds()
    assert f"{th['temperature_inlet'].max:g}" in by_section["4.1 Inlet temperature limit"]
    assert f"{th['temperature_exhaust'].max:g}" in by_section["4.2 Exhaust temperature limit"]
    assert f"{th['fan_speed'].min:g}" in by_section["5.1 Fan speed"]
    assert f"{th['power_draw'].max:g}" in by_section["6.1 Circuit power limit"]
    hum = by_section["4.3 Humidity range"]
    assert f"{th['humidity'].min:g}" in hum and f"{th['humidity'].max:g}" in hum
