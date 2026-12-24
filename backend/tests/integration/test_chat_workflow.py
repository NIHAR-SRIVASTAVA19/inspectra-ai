"""End-to-end text chat over the synthetic demo data (fake embedder/STT/VLM/LLM, real Postgres,
real intent classifier, real LangGraph)."""
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import Message, MessageEvidence, WorkflowExecution
from app.db.session import get_session
from app.main import app
from app.services import providers
from app.services.llm_service import FakeLLM, LLMError
from app.services.stt_service import FakeSpeechToText
from app.services.vlm_service import FakeVision
from app.workflow.grounding import NO_FRAME_MESSAGE
from tests.helpers import EchoLLM

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3] / "data" / "synthetic"
DOCS, VIDEO_DIR = ROOT / "docs", ROOT / "video"
TRUTH = json.loads((VIDEO_DIR / "demo_r12_ground_truth.json").read_text(encoding="utf-8"))
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture()
def llm(monkeypatch: pytest.MonkeyPatch) -> EchoLLM:
    echo = EchoLLM()
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: echo)
    return echo


def _inspection(client: TestClient, code: str = "ASSET-012", status: str = "in_progress") -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": code, "name": "Rack R-12", "asset_type": "server_rack",
        "model_number": "RX-900", "location": "Hall A"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "Q1"}).json()["id"]
    if status != "draft":
        client.patch(f"/api/v1/inspections/{iid}", json={"status": status})
    return str(iid)


def _upload(client: TestClient, iid: str, path: Path, mime: str, role: str | None = None) -> None:
    eid = client.post(f"/api/v1/inspections/{iid}/evidence",
                      files={"file": (path.name, io.BytesIO(path.read_bytes()), mime)},
                      data={"document_role": role} if role else {}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")
    for ev in client.get(f"/api/v1/inspections/{iid}/evidence").json():
        assert ev["processing_status"] == "processed", ev["processing_error"]


def _load_docs_and_csv(client: TestClient, iid: str) -> None:
    _upload(client, iid, DOCS / "R12_Cooling_Power_Environmental_Manual.pdf",
            "application/pdf", "manual")
    for report in sorted(DOCS.glob("*Inspection.pdf")) + sorted(DOCS.glob("INC-*.pdf")):
        _upload(client, iid, report, "application/pdf", "historical_report")
    _upload(client, iid, ROOT / "telemetry_r12.csv", "text/csv")


def _ask(client: TestClient, iid: str, text: str, conv: str | None = None) -> dict[str, Any]:
    r = client.post(f"/api/v1/inspections/{iid}/chat",
                    json={"text": text, "conversation_id": conv})
    assert r.status_code == 200, r.text
    return dict(r.json())


@pytest.fixture()
def loaded(client: TestClient, llm: EchoLLM) -> str:
    iid = _inspection(client)
    _load_docs_and_csv(client, iid)
    return iid


def test_asset_question_is_answered_from_the_database(client: TestClient, loaded: str,
                                                      llm: EchoLLM) -> None:
    r = _ask(client, loaded, "What is the model number and location of this rack?")
    assert r["intent"]["label"] == "asset_information" and r["route"] == "asset_info"
    assert r["answer_status"] == "answered"
    assert {e["kind"] for e in r["evidence"]} == {"asset_record", "inspection_record"}
    assert "RX-900" in r["text"] and "[E1]" in r["text"]
    assert all(s["provenance"] == "llm_interpretation" for s in r["statements"])


def test_procedure_question_retrieves_only_manual_chunks_with_page_and_section(
    client: TestClient, loaded: str
) -> None:
    r = _ask(client, loaded, "What is the procedure when a fan fails?")
    assert r["route"] == "documents" and r["answer_status"] == "answered"
    assert r["evidence"] and all(e["kind"] == "document_chunk" for e in r["evidence"])
    assert all(e["label"].startswith("R12_Cooling_Power_Environmental_Manual.pdf, p.")
               for e in r["evidence"])


def test_history_question_uses_past_reports_not_the_manual(client: TestClient,
                                                           loaded: str) -> None:
    r = _ask(client, loaded, "Have we had a similar fan issue in past inspections?")
    assert r["route"] == "history" and r["answer_status"] == "answered"
    assert r["evidence"]
    assert not any("Manual" in e["label"] for e in r["evidence"])
    assert all(e["label"].startswith(("IR-2026", "INC-2026")) for e in r["evidence"])


def test_telemetry_answer_quotes_stored_analysis_numbers_only(client: TestClient,
                                                              loaded: str) -> None:
    r = _ask(client, loaded, "Did the fan speed drop below the limit and when?")
    assert r["route"] == "telemetry" and r["answer_status"] == "answered"
    tele = [e for e in r["evidence"] if e["kind"] == "telemetry_analysis"]
    assert [e["label"] for e in tele] == ["telemetry analysis: fan_speed"]  # only the asked sensor
    stored = next(a for a in client.get(f"/api/v1/inspections/{loaded}/telemetry").json()[
        "analysis"] if a["sensor_name"] == "fan_speed")
    assert f"min {stored['min_value']:g}" in tele[0]["text"]
    assert f"{stored['exceedance_count']} readings outside the limit" in tele[0]["text"]
    assert tele[0]["cited"]


@needs_ffmpeg
def test_visual_question_cites_only_frames_that_really_show_the_led(
    client: TestClient, loaded: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.services.providers.get_stt_service",
                        lambda: FakeSpeechToText())
    _upload(client, loaded, VIDEO_DIR / "demo_r12.mp4", "video/mp4")
    r = _ask(client, loaded, "Is the amber LED visible anywhere in the video?")
    assert r["route"] == "history"
    frames = [e for e in r["evidence"] if e["kind"] == "video_frame"]
    assert frames, r["evidence"]
    for e in frames:  # every cited frame lies in an interval where amber is really drawn
        assert any(a <= e["timestamp_seconds"] < b
                   for a, b in TRUTH["amber_led_visible_intervals"])
    assert all(f["status"] == "interpreted" for f in r["frames"])


@needs_ffmpeg
def test_vlm_outage_returns_frames_without_claims(
    client: TestClient, loaded: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _upload(client, loaded, VIDEO_DIR / "demo_r12.mp4", "video/mp4")
    monkeypatch.setattr("app.services.providers.get_vlm_service",
                        lambda: FakeVision(fail=True))
    r = _ask(client, loaded, "Is the amber LED visible anywhere in the video?")
    assert "frames_not_interpreted" in r["warnings"]
    assert r["frames"] and all(f["status"] == "not_interpreted" for f in r["frames"])
    assert not any(e["kind"] == "video_frame" for e in r["evidence"])
    assert "vision model was unavailable" in r["text"]


def test_missing_evidence_refuses_and_never_calls_the_llm(client: TestClient,
                                                          llm: EchoLLM) -> None:
    iid = _inspection(client)  # nothing uploaded
    r = _ask(client, iid, "What is the procedure when a fan fails?")
    assert r["answer_status"] == "insufficient_evidence" and r["evidence"] == []
    assert "won't guess" in r["text"] and "no_manuals" in r["warnings"]
    assert llm.calls == []


def test_telemetry_question_without_telemetry_says_so(client: TestClient, llm: EchoLLM) -> None:
    iid = _inspection(client)
    _upload(client, iid, DOCS / "R12_Cooling_Power_Environmental_Manual.pdf",
            "application/pdf", "manual")
    r = _ask(client, iid, "Did the fan speed drop below the limit and when?")
    assert "no_telemetry" in r["warnings"]
    assert "No telemetry data is available" in r["text"]
    assert not any(e["kind"] == "telemetry_analysis" for e in r["evidence"])


def test_low_confidence_asks_to_clarify_without_retrieval(client: TestClient, loaded: str,
                                                          llm: EchoLLM) -> None:
    r = _ask(client, loaded, "blue banana window")
    assert r["intent"]["is_fallback"] and r["route"] == "clarify"
    assert r["answer_status"] == "clarification" and "outside this inspection" in r["text"]
    assert r["evidence"] == [] and llm.calls == []


def test_negated_report_request_creates_nothing(client: TestClient, loaded: str,
                                                llm: EchoLLM) -> None:
    r = _ask(client, loaded, "Don't generate the inspection report")
    assert r["route"] in ("clarify", "general") and llm.calls == []
    assert client.get(f"/api/v1/inspections/{loaded}/reports").json() == []


@pytest.mark.parametrize(("text", "route", "needle"), [
    ("Thanks, that helps!", "general", "I can help"),
    ("Generate the inspection report", "report", "can't generate a report yet"),
])
def test_direct_routes_do_not_use_the_llm(client: TestClient, loaded: str, llm: EchoLLM,
                                          text: str, route: str, needle: str) -> None:
    r = _ask(client, loaded, text)
    assert r["route"] == route and needle in r["text"] and llm.calls == []


def test_llm_outage_returns_evidence_not_an_invented_answer(
    client: TestClient, loaded: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.services.providers.get_llm_service",
                        lambda: FakeLLM([LLMError("down")]))
    r = _ask(client, loaded, "What is the procedure when a fan fails?")
    assert r["answer_status"] == "llm_unavailable" and r["statements"] == []
    assert r["evidence"] and "unavailable" in r["text"]


def test_vector_store_outage_is_reported_not_hidden(
    client: TestClient, loaded: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("chroma down")

    monkeypatch.setattr(providers.get_vector_store(), "query", boom)
    r = _ask(client, loaded, "What is the procedure when a fan fails?")
    assert "retrieval_unavailable" in r["warnings"]
    assert r["answer_status"] == "insufficient_evidence" and "unavailable" in r["text"]


def test_turns_are_persisted_with_evidence_and_execution_timings(
    client: TestClient, loaded: str
) -> None:
    first = _ask(client, loaded, "What is the procedure when a fan fails?")
    second = _ask(client, loaded, "Thanks, that helps!", first["conversation_id"])
    assert second["conversation_id"] == first["conversation_id"]
    convs = client.get(f"/api/v1/inspections/{loaded}/conversations").json()
    assert len(convs) == 1
    msgs = convs[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[0]["intent_label"] == "procedure_lookup" and msgs[0]["intent_confidence"] > 0.6
    assert msgs[1]["answer_status"] == "answered" and msgs[1]["evidence"]
    assert any(e["cited"] for e in msgs[1]["evidence"])
    assert set(first["step_timings_ms"]) == {
        "input", "intent", "context", "documents", "frames", "generate", "persist"}
    db = next(app.dependency_overrides[get_session]())
    try:
        execs = list(db.scalars(select(WorkflowExecution).order_by(WorkflowExecution.created_at)))
        assert [e.route for e in execs] == ["documents", "general"]
        assert all(e.status == "success" and e.total_ms and e.step_timings_ms for e in execs)
        stored = db.scalars(select(MessageEvidence)).all()
        assert len(stored) == len(first["evidence"])
        assert db.scalar(select(Message).where(Message.role == "assistant")) is not None
    finally:
        db.close()


def test_chat_guards(client: TestClient) -> None:
    draft = _inspection(client, "ASSET-020", status="draft")
    r = client.post(f"/api/v1/inspections/{draft}/chat", json={"text": "hello"})
    assert r.status_code == 409
    live = _inspection(client, "ASSET-021")
    bad = client.post(f"/api/v1/inspections/{live}/chat", json={
        "text": "hello", "conversation_id": "00000000-0000-0000-0000-000000000000"})
    assert bad.status_code == 404
    assert client.post(f"/api/v1/inspections/{live}/chat", json={"text": ""}).status_code == 422
    other = _ask(client, live, "Thanks!")["conversation_id"]
    elsewhere = _inspection(client, "ASSET-022")  # a conversation of another inspection
    assert client.post(f"/api/v1/inspections/{elsewhere}/chat", json={
        "text": "hello", "conversation_id": other}).status_code == 404


def test_metrics_summary_counts_turns_and_latency(client: TestClient, loaded: str) -> None:
    _ask(client, loaded, "What is the procedure when a fan fails?")
    _ask(client, loaded, "blue banana window")
    _ask(client, loaded, "Thanks, that helps!")
    m = client.get(f"/api/v1/metrics/summary?inspection_id={loaded}").json()
    assert m["turns"] == 3 and m["errors"] == 0
    assert m["answered"] == 1 and m["clarifications"] == 1
    assert m["by_route"] == {"documents": 1, "clarify": 1, "general": 1}
    assert m["latency_ms_p50"] and m["latency_ms_p95"] >= m["latency_ms_p50"]
    assert {"input", "intent", "context"} <= set(m["step_ms_avg"])  # persist writes these
    assert client.get("/api/v1/metrics/summary").json()["turns"] == 3


@needs_ffmpeg
def test_frame_image_is_served_and_unknown_frame_404s(
    client: TestClient, loaded: str
) -> None:
    _upload(client, loaded, VIDEO_DIR / "demo_r12.mp4", "video/mp4")
    r = _ask(client, loaded, "Is the amber LED visible anywhere in the video?")
    fid = r["frames"][0]["frame_id"]
    img = client.get(f"/api/v1/frames/{fid}/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert img.content[:2] == b"\xff\xd8"
    assert client.get("/api/v1/frames/00000000-0000-0000-0000-000000000000/image"
                      ).status_code == 404


FAN_QUESTION = "Did fan 3 drop below its minimum speed during this inspection?"


def test_follow_up_uses_the_earlier_turn(client: TestClient, loaded: str, llm: EchoLLM) -> None:
    first = _ask(client, loaded, FAN_QUESTION)
    assert "Earlier in this conversation" not in llm.calls[-1][1]
    r = _ask(client, loaded, "When did that start?", first["conversation_id"])
    assert r["route"] == "telemetry" and r["answer_status"] == "answered"
    assert any("fan_speed" in e["label"] for e in r["evidence"])
    prompt = llm.calls[-1][1]
    history = prompt.split("Earlier in this conversation")[1].split("Evidence:")[0]
    assert FAN_QUESTION in history and "[E1]" not in history


def test_the_same_follow_up_in_a_new_conversation_asks_to_clarify(client: TestClient,
                                                                  loaded: str) -> None:
    assert _ask(client, loaded, "When did that start?")["answer_status"] == "clarification"


def test_question_about_a_time_window_quotes_only_that_window(client: TestClient,
                                                              loaded: str) -> None:
    url = f"/api/v1/inspections/{loaded}/telemetry"
    listed = client.get(url).json()["analysis"]
    r = _ask(client, loaded, "What was the fan speed between 09:00 and 09:30?")
    [reading] = [e for e in r["evidence"] if e["kind"] == "telemetry_analysis"]
    rows = (ROOT / "telemetry_r12.csv").read_text(encoding="utf-8").splitlines()
    column = rows[0].split(",").index("fan_speed_rpm")
    speeds = [float(v[column]) for v in (row.split(",") for row in rows[1:])
              if "T09:00" <= v[0][10:16] <= "T09:30" and v[column].strip()]
    assert "between 2026-11-18 09:00 and 09:30 UTC" in reading["text"]
    assert f"min {min(speeds):g}, max {max(speeds):g}" in reading["text"]
    assert client.get(url).json()["analysis"] == listed  # not added to the inspection's list
    _ask(client, loaded, "What was the fan speed between 09:00 and 09:30?")  # reuses the row


def test_window_without_readings_is_said_so(client: TestClient, loaded: str) -> None:
    r = _ask(client, loaded, "What was the fan speed between 20:00 and 21:00?")
    assert "no_readings_in_window" in r["warnings"]
    assert not any(e["kind"] == "telemetry_analysis" for e in r["evidence"])


@needs_ffmpeg
def test_answer_says_when_no_frame_shows_what_was_asked(client: TestClient,
                                                        loaded: str) -> None:
    _upload(client, loaded, VIDEO_DIR / "demo_r12.mp4", "video/mp4")
    smoke = _ask(client, loaded, "Is there any smoke visible on the rack in the video?")
    assert smoke["text"].startswith(NO_FRAME_MESSAGE)
    assert "no_supporting_frame" in smoke["warnings"]


@needs_ffmpeg
def test_video_question_on_a_manual_route_still_searches_frames(client: TestClient,
                                                                loaded: str) -> None:
    _upload(client, loaded, VIDEO_DIR / "demo_r12.mp4", "video/mp4")
    r = _ask(client, loaded, "What is the procedure for the amber LED seen in the video?")
    assert r["route"] == "documents" and r["frames"]
    assert any(e["kind"] == "video_frame" for e in r["evidence"])


def test_video_question_without_a_video_says_so(client: TestClient, loaded: str) -> None:
    r = _ask(client, loaded, "Is there any smoke visible on the rack in the video?")
    assert "no_video" in r["warnings"] and "nothing can be confirmed from video" in r["text"]


def test_health_is_ok_with_a_real_database(client: TestClient) -> None:
    assert client.get("/health").json()["checks"]["database"] is True
