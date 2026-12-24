import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

ASSET = {"asset_code": "ASSET-012", "name": "Server Rack R-12", "asset_type": "server_rack"}


def _asset(client: TestClient) -> str:
    r = client.post("/api/v1/assets", json=ASSET)
    assert r.status_code == 201
    return str(r.json()["id"])


def test_asset_create_duplicate_search_update(client: TestClient) -> None:
    aid = _asset(client)
    assert client.post("/api/v1/assets", json=ASSET).status_code == 409
    assert len(client.get("/api/v1/assets", params={"q": "r-12"}).json()) == 1
    assert client.get("/api/v1/assets", params={"q": "zzz"}).json() == []
    r = client.patch(f"/api/v1/assets/{aid}", json={"status": "under_maintenance"})
    assert r.json()["status"] == "under_maintenance"
    assert client.patch(f"/api/v1/assets/{aid}", json={"status": "bogus"}).status_code == 422


def test_inspection_lifecycle_and_asset_history(client: TestClient) -> None:
    aid = _asset(client)
    r = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "Q4 check"})
    assert r.status_code == 201
    insp = r.json()
    assert insp["status"] == "draft" and insp["started_at"] is None

    url = f"/api/v1/inspections/{insp['id']}"
    assert client.patch(url, json={"status": "completed"}).status_code == 409
    started = client.patch(url, json={"status": "in_progress"}).json()
    assert started["started_at"] is not None
    client.patch(url, json={"status": "findings_review"})
    # only an approved report completes an inspection (tested in test_reports.py)
    early = client.patch(url, json={"status": "completed"})
    assert early.status_code == 409 and "Approve a report first" in early.text

    history = client.get(f"/api/v1/assets/{aid}").json()["inspections"]
    assert [i["id"] for i in history] == [insp["id"]]
    assert len(client.get("/api/v1/inspections", params={"status": "findings_review"}).json()) == 1


def test_inspection_requires_existing_asset(client: TestClient) -> None:
    r = client.post(
        "/api/v1/inspections",
        json={"asset_id": "00000000-0000-0000-0000-000000000000", "title": "x"},
    )
    assert r.status_code == 404
