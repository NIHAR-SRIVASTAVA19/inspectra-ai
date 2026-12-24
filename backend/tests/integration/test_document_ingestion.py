import io
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import DocumentChunk
from app.db.session import get_session
from app.main import app

pytestmark = pytest.mark.integration
DOCS = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "docs"
MANUAL = DOCS / "R12_Cooling_Power_Environmental_Manual.pdf"


def _start(client: TestClient) -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    return str(iid)


def _ingest(
    client: TestClient, iid: str, name: str, data: bytes, role: str = "manual"
) -> str:
    eid = client.post(f"/api/v1/inspections/{iid}/evidence",
                      files={"file": (name, io.BytesIO(data), "application/pdf")},
                      data={"document_role": role}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")
    return str(eid)


def _chunks(eid: str) -> list[DocumentChunk]:
    db = next(app.dependency_overrides[get_session]())
    try:
        return list(db.scalars(select(DocumentChunk).where(DocumentChunk.evidence_id == eid)
                               .order_by(DocumentChunk.chunk_index)))
    finally:
        db.close()  # an open transaction would block the next test's TRUNCATE


def test_manual_chunks_trace_to_correct_pdf_page_and_section(client: TestClient) -> None:
    iid = _start(client)
    eid = _ingest(client, iid, MANUAL.name, MANUAL.read_bytes())
    ev = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert ev["processing_status"] == "processed", ev["processing_error"]

    chunks = _chunks(eid)
    assert len(chunks) >= 10
    # independent oracle: ask PyMuPDF which page really contains the sentence
    doc = pymupdf.open(MANUAL)
    true_page = next(p.number + 1 for p in doc if p.search_for("minimum permitted fan speed"))
    hit = next(c for c in chunks if "minimum permitted fan speed is 3000 rpm" in c.chunk_text)
    assert hit.page_number == true_page
    assert hit.section == "5.1 Fan speed"
    assert all(c.page_number and c.chunk_text.strip() for c in chunks)


def test_reprocessing_is_idempotent(client: TestClient) -> None:
    iid = _start(client)
    eid = _ingest(client, iid, MANUAL.name, MANUAL.read_bytes())
    before = [(c.id, c.chunk_text) for c in _chunks(eid)]

    db = next(app.dependency_overrides[get_session]())
    from app.db.models import EvidenceFile  # noqa: PLC0415
    db.get(EvidenceFile, eid).processing_status = "failed"  # type: ignore[union-attr]
    db.commit()
    db.close()
    assert client.post(f"/api/v1/evidence/{eid}/retry").status_code == 202
    after = [(c.id, c.chunk_text) for c in _chunks(eid)]
    assert after == before


def test_historical_report_is_ingested(client: TestClient) -> None:
    iid = _start(client)
    path = DOCS / "IR-2026-0719_Incident_Inspection.pdf"
    eid = _ingest(client, iid, path.name, path.read_bytes(), "historical_report")
    chunks = _chunks(eid)
    root = next(c for c in chunks if "bearing wear combined" in c.chunk_text)
    assert root.section == "3 Root Cause" and root.page_number == 1


def test_blank_pdf_marks_evidence_failed(client: TestClient) -> None:
    iid = _start(client)
    doc = pymupdf.open()
    doc.new_page()
    _ingest(client, iid, "scan.pdf", doc.tobytes())
    ev = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert ev["processing_status"] == "failed"
    assert "No extractable content" in ev["processing_error"]
