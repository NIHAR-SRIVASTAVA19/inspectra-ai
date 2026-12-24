import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db.session import get_session
from app.main import app
from app.retrieval.indexer import evidence_vector_ids
from app.retrieval.text_retriever import retrieve_documents
from app.services import providers

pytestmark = pytest.mark.integration
DOCS = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "docs"
MANUAL = DOCS / "R12_Cooling_Power_Environmental_Manual.pdf"
REPORT = DOCS / "IR-2026-0719_Incident_Inspection.pdf"


def _inspection(client: TestClient, code: str = "ASSET-012") -> tuple[str, str]:
    aid = client.post("/api/v1/assets", json={
        "asset_code": code, "name": "Rack", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    return str(aid), str(iid)


def _ingest(client: TestClient, iid: str, path: Path, role: str) -> str:
    eid = client.post(f"/api/v1/inspections/{iid}/evidence",
                      files={"file": (path.name, io.BytesIO(path.read_bytes()), "application/pdf")},
                      data={"document_role": role}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")
    return str(eid)


def test_pdf_requires_valid_document_role(client: TestClient) -> None:
    _, iid = _inspection(client)
    pdf = ("a.pdf", io.BytesIO(MANUAL.read_bytes()), "application/pdf")
    assert client.post(f"/api/v1/inspections/{iid}/evidence", files={"file": pdf}
                       ).status_code == 422
    bad = ("b.pdf", io.BytesIO(MANUAL.read_bytes()), "application/pdf")
    assert client.post(f"/api/v1/inspections/{iid}/evidence", files={"file": bad},
                       data={"document_role": "novel"}).status_code == 422
    csv = ("t.csv", io.BytesIO(b"timestamp,humidity_pct\n"), "text/csv")
    assert client.post(f"/api/v1/inspections/{iid}/evidence", files={"file": csv},
                       data={"document_role": "manual"}).status_code == 422


def test_indexing_and_role_filtered_retrieval(client: TestClient) -> None:
    _, iid = _inspection(client)
    m = _ingest(client, iid, MANUAL, "manual")
    r = _ingest(client, iid, REPORT, "historical_report")
    ev = {e["id"]: e for e in client.get(f"/api/v1/inspections/{iid}/evidence").json()}
    assert ev[m]["document_role"] == "manual" and ev[m]["processing_status"] == "processed"
    assert ev[r]["processing_status"] == "processed"

    embedder, store = providers.get_embedding_service(), providers.get_vector_store()
    hits = retrieve_documents("minimum permitted fan speed", embedder, store, roles=["manual"])
    assert hits and hits[0].section == "5.1 Fan speed" and "3000 rpm" in hits[0].text
    assert all(h.document_role == "manual" for h in hits)
    assert hits[0].page_number and hits[0].file_name == MANUAL.name

    past = retrieve_documents("fan bearing grinding noise incident", embedder, store,
                              roles=["historical_report"])
    assert past and all(h.document_role == "historical_report" for h in past)
    assert past[0].file_name == REPORT.name


def test_scope_by_inspection_and_idempotent_reindex(client: TestClient) -> None:
    _, i1 = _inspection(client, "ASSET-012")
    _, i2 = _inspection(client, "ASSET-013")
    e1 = _ingest(client, i1, MANUAL, "manual")
    _ingest(client, i2, MANUAL, "manual")
    embedder, store = providers.get_embedding_service(), providers.get_vector_store()
    total = store.count()

    only1 = retrieve_documents("fan speed", embedder, store, inspection_id=__import__(
        "uuid").UUID(i1), k=50)
    assert only1 and {str(h.evidence_id) for h in only1} == {e1}

    from app.db.models import EvidenceFile  # noqa: PLC0415
    db = next(app.dependency_overrides[get_session]())
    db.get(EvidenceFile, e1).processing_status = "failed"  # type: ignore[union-attr]
    db.commit()
    db.close()
    client.post(f"/api/v1/evidence/{e1}/retry")
    assert store.count() == total  # re-ingest did not duplicate vectors
    assert evidence_vector_ids(store, __import__("uuid").UUID(e1)) > 0


def test_embedding_failure_marks_failed_and_leaves_no_chunks(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services.embedding_service import EmbeddingError  # noqa: PLC0415

    class Broken:
        name = "broken"

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingError("quota exceeded")

        def embed_query(self, text: str) -> list[float]:
            raise EmbeddingError("quota exceeded")

    monkeypatch.setattr("app.services.providers.get_embedding_service", lambda: Broken())
    _, iid = _inspection(client)
    eid = _ingest(client, iid, MANUAL, "manual")
    ev = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert ev["processing_status"] == "failed" and "quota exceeded" in ev["processing_error"]

    from sqlalchemy import func, select  # noqa: PLC0415

    from app.db.models import DocumentChunk  # noqa: PLC0415
    db = next(app.dependency_overrides[get_session]())
    n = db.scalar(select(func.count()).select_from(DocumentChunk).where(
        DocumentChunk.evidence_id == eid))
    db.close()
    assert n == 0  # rolled back: Postgres and Chroma stay consistent
    assert providers.get_vector_store().count() == 0
