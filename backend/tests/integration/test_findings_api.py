import io
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.services.llm_service import FakeLLM, LLMError

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3] / "data" / "synthetic"
MANUAL = ROOT / "docs" / "R12_Cooling_Power_Environmental_Manual.pdf"


def _inspection(client: TestClient, code: str = "ASSET-012") -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": code, "name": "Rack R-12", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    return str(iid)


def _upload_manual(client: TestClient, iid: str) -> None:
    eid = client.post(f"/api/v1/inspections/{iid}/evidence", files={
        "file": (MANUAL.name, io.BytesIO(MANUAL.read_bytes()), "application/pdf")},
        data={"document_role": "manual"}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")


def _chunk_id(iid: str) -> str:
    from sqlalchemy import select  # noqa: PLC0415

    from app.db.models import DocumentChunk  # noqa: PLC0415
    from app.db.session import get_session  # noqa: PLC0415
    from app.main import app  # noqa: PLC0415

    db = next(app.dependency_overrides[get_session]())
    try:
        return str(db.scalars(select(DocumentChunk.id)).first())
    finally:
        db.close()


def test_manual_finding_is_confirmed_and_evidence_must_exist(client: TestClient) -> None:
    iid = _inspection(client)
    _upload_manual(client, iid)
    ref = {"source_type": "document_chunk", "source_record_id": _chunk_id(iid)}
    ok = client.post(f"/api/v1/inspections/{iid}/findings", json={
        "title": "Fan 3 noisy", "description": "Grinding noise from fan 3.",
        "severity": "high", "evidence": [ref]})
    assert ok.status_code == 201, ok.text
    f = ok.json()
    assert (f["status"], f["generated_by"], f["provenance"]) == (
        "confirmed", "inspector", "human_confirmed")
    assert f["reviewed_by"] and f["evidence"][0]["label"].startswith("R12_Cooling")

    ghost = {"source_type": "document_chunk", "source_record_id": str(uuid4())}
    bad = client.post(f"/api/v1/inspections/{iid}/findings", json={
        "title": "x", "description": "y", "evidence": [ghost]})
    assert bad.status_code == 422 and "does not exist" in bad.text
    # evidence of ANOTHER inspection is not valid here
    other = _inspection(client, "ASSET-099")
    cross = client.post(f"/api/v1/inspections/{other}/findings", json={
        "title": "x", "description": "y", "evidence": [ref]})
    assert cross.status_code == 422


def _capture(client: TestClient, monkeypatch: pytest.MonkeyPatch, iid: str,
             reply: str | Exception, text: str = "Log a finding that fan 3 is grinding"
             ) -> dict[str, Any]:
    monkeypatch.setattr("app.services.providers.get_llm_service",
                        lambda: FakeLLM([reply, reply]))
    r = client.post(f"/api/v1/inspections/{iid}/chat", json={"text": text})
    assert r.status_code == 200, r.text
    return dict(r.json())


def test_chat_capture_creates_a_pending_ai_suggestion_never_confirmed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    iid = _inspection(client)
    out = _capture(client, monkeypatch, iid, json.dumps({
        "title": "Fan 3 grinding", "description": "Fan 3 is grinding."}))
    assert out["route"] == "finding" and out["finding_id"]
    assert "not part of the report until you confirm" in out["text"]
    f = client.get(f"/api/v1/inspections/{iid}/findings").json()[0]
    assert f["id"] == out["finding_id"]
    assert (f["status"], f["generated_by"], f["provenance"]) == (
        "pending_review", "ai", "llm_interpretation")
    assert f["original_text"] == "Fan 3 is grinding." and f["reviewed_by"] is None
    assert f["source_message_id"] and f["severity"] is None  # the AI never sets severity
    assert [e["source_type"] for e in f["evidence"]] == ["chat_message"]


def test_chat_capture_without_llm_saves_the_inspectors_words_pending(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    iid = _inspection(client)
    _capture(client, monkeypatch, iid, LLMError("down"))
    f = client.get(f"/api/v1/inspections/{iid}/findings").json()[0]
    assert f["status"] == "pending_review" and f["generated_by"] == "inspector"
    assert f["description"] == "Log a finding that fan 3 is grinding"


def test_capture_links_evidence_cited_by_the_previous_answer(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    iid = _inspection(client)
    _upload_manual(client, iid)

    class Cite(FakeLLM):
        def generate_json(self, system: str, user: str) -> str:
            import re  # noqa: PLC0415

            key, text = re.findall(r"^\[(E\d+)\] \([^)]*\) (.*)$", user, re.M)[0]
            return json.dumps({"statements": [{"text": text, "evidence_keys": [key]}]})

    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: Cite())
    first = client.post(f"/api/v1/inspections/{iid}/chat", json={
        "text": "What is the procedure when a fan fails?"}).json()
    assert first["answer_status"] == "answered"
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: FakeLLM([
        json.dumps({"title": "Fan fault", "description": "Fan is faulty."})]))
    client.post(f"/api/v1/inspections/{iid}/chat", json={
        "text": "Log a finding that fan 3 is grinding",
        "conversation_id": first["conversation_id"]})
    f = client.get(f"/api/v1/inspections/{iid}/findings").json()[0]
    kinds = [e["source_type"] for e in f["evidence"]]
    assert kinds[0] == "chat_message" and "document_chunk" in kinds


def _pending(client: TestClient, monkeypatch: pytest.MonkeyPatch, iid: str) -> str:
    return str(_capture(client, monkeypatch, iid, json.dumps({
        "title": "Fan 3 grinding", "description": "Fan 3 is grinding."}))["finding_id"])


def test_review_actions_and_audit_trail(client: TestClient,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    iid = _inspection(client)
    fid = _pending(client, monkeypatch, iid)
    edit = client.patch(f"/api/v1/findings/{fid}", json={
        "action": "edit", "description": "Fan 3 bearing is grinding.", "severity": "high"})
    assert edit.status_code == 200
    f = edit.json()
    assert (f["status"], f["provenance"], f["severity"]) == (
        "edited", "human_confirmed", "high")
    assert f["description"] == "Fan 3 bearing is grinding."
    assert f["original_text"] == "Fan 3 is grinding."  # the AI wording is preserved
    assert f["reviewed_by"] and f["reviewed_at"]
    again = client.patch(f"/api/v1/findings/{fid}", json={"action": "confirm"})
    assert again.status_code == 409

    second = _pending(client, monkeypatch, iid)
    conf = client.patch(f"/api/v1/findings/{second}", json={"action": "confirm"}).json()
    assert (conf["status"], conf["provenance"]) == ("confirmed", "human_confirmed")
    third = _pending(client, monkeypatch, iid)
    rej = client.patch(f"/api/v1/findings/{third}", json={"action": "reject"}).json()
    assert rej["status"] == "rejected" and rej["provenance"] == "llm_interpretation"
    only_pending = client.get(f"/api/v1/inspections/{iid}/findings?status=pending_review")
    assert only_pending.json() == []


def test_review_validation_and_guards(client: TestClient,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    iid = _inspection(client)
    fid = _pending(client, monkeypatch, iid)
    assert client.patch(f"/api/v1/findings/{fid}", json={"action": "edit"}).status_code == 422
    assert client.patch(f"/api/v1/findings/{fid}", json={
        "action": "reject", "title": "x"}).status_code == 422
    assert client.patch(f"/api/v1/findings/{uuid4()}", json={
        "action": "confirm"}).status_code == 404
    # unreviewed AI suggestions are never presented as human-confirmed
    listed = client.get(f"/api/v1/inspections/{iid}/findings").json()
    assert all(f["provenance"] != "human_confirmed" for f in listed
               if f["status"] == "pending_review")
    # complete the inspection the only way there is: an approved report on another finding
    client.post(f"/api/v1/inspections/{iid}/findings", json={"title": "x", "description": "y"})
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "findings_review"})
    report = client.post(f"/api/v1/inspections/{iid}/reports/generate").json()["id"]
    assert client.post(f"/api/v1/reports/{report}/approve").status_code == 200
    assert client.patch(f"/api/v1/findings/{fid}", json={"action": "confirm"}).status_code == 409


def _upload_csv(client: TestClient, iid: str, name: str, data: bytes) -> None:
    eid = client.post(f"/api/v1/inspections/{iid}/evidence", files={
        "file": (name, io.BytesIO(data), "text/csv")}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")


def test_readings_outside_their_limits_are_suggested_once_and_wait_for_review(
        client: TestClient) -> None:
    iid = _inspection(client)
    url = f"/api/v1/inspections/{iid}/findings"
    assert client.post(f"{url}/suggestions").json() == []  # nothing uploaded, nothing invented
    _upload_csv(client, iid, "t.csv", (ROOT / "telemetry_r12.csv").read_bytes())
    made = client.post(f"{url}/suggestions").json()
    assert {f["title"] for f in made} == {
        "Exhaust temperature above its limit", "Inlet temperature above its limit",
        "Fan speed below its limit", "Power draw above its limit", "Humidity above its limit"}
    assert {(f["status"], f["generated_by"], f["provenance"]) for f in made} == {
        ("pending_review", "system", "observed")}
    exhaust = next(f for f in made if f["title"].startswith("Exhaust"))
    assert "19 readings" in exhaust["description"] and "41.9 C at 10:50" in exhaust["description"]
    assert [e["label"] for e in exhaust["evidence"]] == ["telemetry analysis: temperature_exhaust"]

    client.patch(f"/api/v1/findings/{exhaust['id']}", json={"action": "reject"})
    assert client.post(f"{url}/suggestions").json() == []  # a rejected one does not come back
    assert len(client.get(url).json()) == 5


def test_healthy_readings_suggest_nothing(client: TestClient) -> None:
    iid = _inspection(client)
    _upload_csv(client, iid, "ok.csv", b"timestamp,fan_speed_rpm,humidity_pct\n"
                b"2026-12-10T14:00:00Z,6100,48\n2026-12-10T14:01:00Z,6120,47\n")
    assert client.post(f"/api/v1/inspections/{iid}/findings/suggestions").json() == []


def test_suggestions_are_closed_with_the_inspection(client: TestClient) -> None:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "A-9", "name": "R", "asset_type": "server_rack"}).json()["id"]
    draft = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    assert client.post(f"/api/v1/inspections/{draft}/findings/suggestions").status_code == 409
    assert client.post(f"/api/v1/inspections/{uuid4()}/findings/suggestions").status_code == 404
