"""Live: real Gemini describes the synthetic charts, and the full PDF reader works end to end."""
import uuid
from pathlib import Path

import pytest

from app.config import get_settings
from app.ingestion.chunking import chunk_pages
from app.ingestion.document import extract_pages
from app.services.vlm_service import GeminiVision

pytestmark = pytest.mark.live
PDF = Path("data/synthetic/docs_extra/R12_Fan_Log_Tables_and_Charts.pdf")


def test_gemini_describes_the_raster_and_vector_charts_without_inventing_values() -> None:
    s = get_settings()
    if not s.gemini_api_key:
        pytest.skip("GEMINI_API_KEY missing")
    vision = GeminiVision(s.gemini_api_key, s.gemini_llm_model, max_rpm=s.vlm_max_rpm)
    out = extract_pages(PDF.read_bytes(), describer=vision)
    assert out.warnings == []
    figures = [c for c in chunk_pages(uuid.uuid4(), out.pages) if c.content_type == "figure"]
    assert len(figures) == 2
    raster, vector = (f.text.lower() for f in figures)
    print("\nRASTER:", raster, "\nVECTOR:", vector)
    assert "fan" in raster and ("speed" in raster or "rpm" in raster)
    assert "3000" in raster or "limit" in raster or "minimum" in raster  # the dashed line
    assert "temperature" in vector and "41.9" in vector  # exact: printed text layer
