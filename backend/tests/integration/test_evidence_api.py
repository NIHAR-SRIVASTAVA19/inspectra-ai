import io
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.db.models import EvidenceFile
from app.ingestion import pipeline

pytestmark = pytest.mark.integration


def _inspection(client: TestClient, start: bool = True) -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    if start:
        client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    return str(iid)


def _upload(client: TestClient, iid: str, name: str = "pic.png", data: bytes = b"\x89PNG-1"):  # type: ignore[no-untyped-def]
    return client.post(f"/api/v1/inspections/{iid}/evidence",
                       files={"file": (name, io.BytesIO(data), "image/png")})


@pytest.fixture(autouse=True)
def fake_image_processor() -> Iterator[None]:
    """The app has no image processor, so these generic upload tests register one."""
    def ok(db: Session, evidence: EvidenceFile) -> None:
        return None

    pipeline.register("image", ok)
    yield
    pipeline.unregister("image")


def test_upload_registers_file_without_processing(client: TestClient) -> None:
    iid = _inspection(client)
    r = _upload(client, iid)
    assert r.status_code == 201
    body = r.json()
    assert body["file_type"] == "image" and body["processing_status"] == "uploaded"
    assert len(body["file_hash"]) == 64
    assert "storage_path" not in body
    assert len(client.get(f"/api/v1/inspections/{iid}/evidence").json()) == 1


def test_duplicate_upload_is_idempotent(client: TestClient) -> None:
    iid = _inspection(client)
    first = _upload(client, iid).json()
    again = _upload(client, iid, name="renamed.png")
    assert again.status_code == 200
    assert again.json()["id"] == first["id"]
    assert len(client.get(f"/api/v1/inspections/{iid}/evidence").json()) == 1
    # different content is a new record
    assert _upload(client, iid, data=b"\x89PNG-2").status_code == 201


def test_rejects_unsupported_type_and_inactive_inspection(client: TestClient) -> None:
    iid = _inspection(client)
    assert _upload(client, iid, name="notes.exe").status_code == 415
    draft = _inspection_draft(client)
    assert _upload(client, draft).status_code == 409


def _inspection_draft(client: TestClient) -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-099", "name": "Other", "asset_type": "server_rack"}).json()["id"]
    r = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "d"})
    return str(r.json()["id"])


def test_unknown_inspection_is_404(client: TestClient) -> None:
    r = _upload(client, "00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404


def test_process_success_lifecycle(client: TestClient) -> None:
    iid = _inspection(client)
    eid = _upload(client, iid).json()["id"]
    assert client.post(f"/api/v1/evidence/{eid}/process").status_code == 202
    item = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert item["processing_status"] == "processed" and item["processed_at"] is not None
    # processing again is rejected (no duplicate ingestion)
    assert client.post(f"/api/v1/evidence/{eid}/process").status_code == 409
    assert client.post(f"/api/v1/evidence/{eid}/retry").status_code == 409


def test_failed_processing_can_be_retried(client: TestClient) -> None:
    def broken(db: Session, evidence: EvidenceFile) -> None:
        raise RuntimeError("model offline")

    iid = _inspection(client)
    eid = _upload(client, iid).json()["id"]
    pipeline.register("image", broken)
    client.post(f"/api/v1/evidence/{eid}/process")
    item = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert item["processing_status"] == "failed"
    assert item["processing_error"] == "RuntimeError: model offline"

    pipeline.register("image", lambda db, ev: None)
    assert client.post(f"/api/v1/evidence/{eid}/retry").status_code == 202
    item = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert item["processing_status"] == "processed" and item["processing_error"] is None
