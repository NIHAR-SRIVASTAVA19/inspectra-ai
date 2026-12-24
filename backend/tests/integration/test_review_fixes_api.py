"""Regressions for the strict review of 24/12/2026, through the API and a real database."""
import io
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.db.session import get_session
from app.ingestion import pipeline
from app.main import app
from app.services.llm_service import FakeLLM
from tests.helpers import EchoLLM

pytestmark = pytest.mark.integration
CSV = (Path(__file__).resolve().parents[3] / "data" / "synthetic" / "telemetry_r12.csv")


def _inspection(client: TestClient) -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    return str(iid)


def _upload(client: TestClient, iid: str, name: str = "t.csv", data: bytes | None = None) -> Any:
    return client.post(f"/api/v1/inspections/{iid}/evidence", files={
        "file": (name, io.BytesIO(CSV.read_bytes() if data is None else data), "text/csv")})


def _ask(client: TestClient, iid: str, q: str, conv: str | None = None) -> dict[str, Any]:
    r = client.post(f"/api/v1/inspections/{iid}/chat", json={"text": q, "conversation_id": conv})
    assert r.status_code == 200, r.text
    return dict(r.json())


@pytest.fixture()
def loaded(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: EchoLLM())
    iid = _inspection(client)
    client.post(f"/api/v1/evidence/{_upload(client, iid).json()['id']}/process")
    return iid


def _telemetry(r: dict[str, Any]) -> list[str]:
    return [e["text"] for e in r["evidence"] if e["kind"] == "telemetry_analysis"]


@pytest.mark.parametrize("question", [
    "What was the fan speed after 2:15 pm?",
    "What was the average fan speed between 1:00 pm and 2:00 pm?",
    "What was the average fan speed on 19 November after 10:30?",
])
def test_a_time_outside_the_data_gives_no_readings(client: TestClient, loaded: str,
                                                   question: str) -> None:
    r = _ask(client, loaded, question)
    assert _telemetry(r) == [] and "no_readings_in_window" in r["warnings"]


def test_am_times_and_dates_select_the_right_readings(client: TestClient, loaded: str) -> None:
    for q in ("What was the average fan speed between 10:15 am and 10:30 am?",
              "What was the average fan speed on 18 November between 10:15 and 10:30?"):
        assert "mean 5746" in _telemetry(_ask(client, loaded, q))[0]


def test_a_question_about_a_moment_returns_that_reading_and_its_row(client: TestClient,
                                                                    loaded: str) -> None:
    r = _ask(client, loaded, "What was the exhaust temperature at 10:20?")
    assert _telemetry(r) == ["temperature_exhaust (C) reading at 2026-11-18 10:20 UTC: 33.3 "
                             "(CSV row 83); maximum allowed 38, so within the limit."]
    assert r["answer_status"] == "answered" and "33.3" in r["text"]


def test_an_unreadable_time_is_said_and_no_other_period_is_used(client: TestClient,
                                                                loaded: str) -> None:
    r = _ask(client, loaded, "What was the average fan speed in the last 30 minutes?")
    assert _telemetry(r) == [] and "time_not_understood" in r["warnings"]
    assert "I could not read the time" in r["text"]


def test_a_finding_does_not_inherit_unrelated_evidence(
        client: TestClient, loaded: str, monkeypatch: pytest.MonkeyPatch) -> None:
    conv = _ask(client, loaded, "What was the highest exhaust temperature?")["conversation_id"]
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: FakeLLM([json.dumps(
        {"title": "Fan 3 noise", "description": "Fan 3 makes a grinding noise."})]))
    _ask(client, loaded, "Record a finding: fan 3 makes a grinding noise", conv)
    f = client.get(f"/api/v1/inspections/{loaded}/findings").json()[0]
    assert [e["label"] for e in f["evidence"]] == ["inspector message"]


def test_files_cut_off_by_a_restart_can_be_retried(client: TestClient, engine: Engine) -> None:
    iid = _inspection(client)
    eid = _upload(client, iid).json()["id"]
    with engine.begin() as c:  # the API died while this file was being processed
        c.execute(text("UPDATE evidence_files SET processing_status = 'processing'"))
    assert client.post(f"/api/v1/evidence/{eid}/retry").status_code == 409
    assert pipeline.recover_interrupted(sessionmaker(bind=engine)) == 1
    row = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert row["processing_status"] == "failed" and "restart" in row["processing_error"]
    assert client.post(f"/api/v1/evidence/{eid}/retry").status_code == 202
    row = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert row["processing_status"] == "processed"


def test_files_that_cannot_be_used_are_refused_at_upload(client: TestClient) -> None:
    iid = _inspection(client)
    image = _upload(client, iid, "photo.png", b"\x89PNG")
    assert image.status_code == 415 and ".png" not in image.json()["detail"].split("Allowed")[1]
    empty = _upload(client, iid, "empty.csv", b"")
    assert empty.status_code == 422 and "empty" in empty.json()["detail"]
    assert client.get(f"/api/v1/inspections/{iid}/evidence").json() == []


def test_a_database_outage_is_a_clear_503(client: TestClient) -> None:
    def down() -> Any:
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    before = app.dependency_overrides[get_session]
    app.dependency_overrides[get_session] = down
    try:
        r = client.get("/api/v1/assets")
    finally:
        app.dependency_overrides[get_session] = before
    assert r.status_code == 503 and "database is unavailable" in r.json()["detail"]
    assert "SELECT" not in r.text


def test_a_started_conversation_is_shared_and_keeps_question_before_answer(
        client: TestClient, loaded: str) -> None:
    conv = client.post(f"/api/v1/inspections/{loaded}/conversations")
    assert conv.status_code == 201 and conv.json()["messages"] == []
    for _ in range(5):
        r = _ask(client, loaded, "What was the highest humidity?", conv.json()["id"])
        assert r["conversation_id"] == conv.json()["id"]
    listed = client.get(f"/api/v1/inspections/{loaded}/conversations").json()
    assert len(listed) == 1
    assert [m["role"] for m in listed[0]["messages"]] == ["user", "assistant"] * 5


def test_token_totals_are_stored_per_turn_and_summarised(
        client: TestClient, loaded: str, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = EchoLLM()
    llm.last_usage = {"input": 120, "output": 30}  # type: ignore[attr-defined]
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: llm)
    _ask(client, loaded, "What was the highest humidity?")
    m = client.get("/api/v1/metrics/summary", params={"inspection_id": loaded}).json()
    assert (m["input_tokens"], m["output_tokens"]) == (120, 30)
