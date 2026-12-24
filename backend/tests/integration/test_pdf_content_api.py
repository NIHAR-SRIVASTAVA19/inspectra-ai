"""Tables, figures and scanned pages through the real API and PostgreSQL. The scanned file is read
by the REAL local OCR engine (skipped when the OCR models are not installed)."""
import io
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import DocumentChunk
from app.db.session import get_session
from app.ingestion.ocr import FakeOcr
from app.main import app
from tests.helpers import EchoLLM

pytestmark = pytest.mark.integration
EXTRA = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "docs_extra"
TABLES = EXTRA / "R12_Fan_Log_Tables_and_Charts.pdf"
SCANNED = EXTRA / "R12_Scanned_Service_Record.pdf"


class RowQuotingLLM(EchoLLM):
    """Like EchoLLM, but for multi-line evidence (tables) it quotes the line mentioning Fan 3."""

    def generate_json(self, system: str, user: str) -> str:
        statements = []
        for key, body in re.findall(r"^\[(E\d+)\] \([^)]*\) (.*?)(?=^\[E\d+\] |\Z)", user,
                                    flags=re.MULTILINE | re.DOTALL):
            lines = [x for x in body.strip().split("\n") if x]
            line = next((x for x in lines if "Fan 3" in x and "Row" in x), lines[0])
            statements.append({"text": line, "evidence_keys": [key]})
        return json.dumps({"statements": statements[:4], "insufficient_evidence": False})


def _inspection(client: TestClient) -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    return str(iid)


def _upload(client: TestClient, iid: str, pdf: Path,
            role: str = "historical_report") -> dict[str, object]:
    eid = client.post(f"/api/v1/inspections/{iid}/evidence",
                      files={"file": (pdf.name, io.BytesIO(pdf.read_bytes()), "application/pdf")},
                      data={"document_role": role}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")
    return next(e for e in client.get(f"/api/v1/inspections/{iid}/evidence").json()
                if e["id"] == eid)


def _chunks(evidence_id: str) -> list[DocumentChunk]:
    db = next(app.dependency_overrides[get_session]())
    try:
        return list(db.scalars(select(DocumentChunk)
                               .where(DocumentChunk.evidence_id == evidence_id)
                               .order_by(DocumentChunk.chunk_index)))
    finally:
        db.close()


def test_table_and_figures_are_stored_with_their_kind_and_notes(client: TestClient) -> None:
    iid = _inspection(client)
    ev = _upload(client, iid, TABLES)
    assert ev["processing_status"] == "processed", ev["processing_error"]
    kinds = [c.content_type for c in _chunks(str(ev["id"]))]
    assert kinds.count("table") == 1 and kinds.count("figure") == 2 and "text" in kinds
    assert "1 table chunk(s)" in str(ev["processing_notes"])
    assert "2 figure chunk(s)" in str(ev["processing_notes"])


def test_answers_cite_the_table_and_mark_how_it_was_read(
        client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: RowQuotingLLM())
    iid = _inspection(client)
    _upload(client, iid, TABLES, role="manual")
    r = client.post(f"/api/v1/inspections/{iid}/chat", json={
        "text": "What does the fan speed table say about Fan 3 and its limit?"}).json()
    table = next(e for e in r["evidence"] if "Speed (rpm)=2400" in e["text"])
    assert table["label"].endswith("· table") and "Limit (rpm)=3000" in table["text"]
    assert "2400" in r["text"]  # the exact cell value reaches the answer


def test_scanned_pdf_is_read_by_real_ocr_and_is_searchable(
        client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("rapidocr")
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: EchoLLM())
    iid = _inspection(client)
    ev = _upload(client, iid, SCANNED, role="manual")
    assert ev["processing_status"] == "processed", ev["processing_error"]
    chunks = _chunks(str(ev["id"]))
    assert chunks and all(c.content_type == "ocr" for c in chunks)
    assert all((c.extraction_confidence or 0) > 0.8 for c in chunks)
    text = " ".join(f"{c.section} {c.chunk_text}" for c in chunks)  # heading + body
    phrases = json.loads((EXTRA / "ground_truth.json").read_text())[SCANNED.name]["phrases"]
    assert all(p in text for p in phrases), [p for p in phrases if p not in text]
    assert "ocr chunk(s)" in str(ev["processing_notes"])

    r = client.post(f"/api/v1/inspections/{iid}/chat", json={
        "text": "What torque should the fan mounting screws be set to?"}).json()
    hit = next(e for e in r["evidence"] if "1.2 Nm" in e["text"])
    assert "scanned page, OCR confidence" in hit["label"]


def test_scanned_pdf_with_ocr_switched_off_fails_with_a_clear_reason(
        client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings  # noqa: PLC0415

    monkeypatch.setattr("app.ingestion.registry.get_settings",
                        lambda: get_settings().model_copy(update={"pdf_ocr_enabled": False}))
    iid = _inspection(client)
    ev = _upload(client, iid, SCANNED)
    assert ev["processing_status"] == "failed"
    assert "OCR is disabled" in str(ev["processing_error"])


def test_ocr_engine_failure_marks_the_file_failed_not_processed(
        client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.providers.get_ocr_engine", lambda: FakeOcr(fail=True))
    iid = _inspection(client)
    ev = _upload(client, iid, SCANNED)
    assert ev["processing_status"] == "failed" and "OCR failed" in str(ev["processing_error"])
