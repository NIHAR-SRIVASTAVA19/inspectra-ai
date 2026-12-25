"""Drives the real Streamlit app (AppTest) against the real API + Postgres, over the text flow:
asset -> inspection -> evidence (PDFs, telemetry, video) -> copilot (procedure, telemetry,
history, visual) -> findings -> report -> approve. All models are fakes, so this checks the
wiring, routing and citations, not the quality of any model's answers."""
import json
import re
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import streamlit as st
from fastapi.testclient import TestClient
from frontend import api_client
from streamlit.testing.v1 import AppTest

from app.main import app
from app.services.stt_service import FakeSpeechToText, TranscriptSegment
from app.workflow.grounding import NO_FRAME_MESSAGE
from tests.helpers import EchoLLM

pytestmark = [pytest.mark.e2e,
              pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")]
ROOT = Path(__file__).resolve().parents[3]
APP = str(ROOT / "frontend" / "app.py")
SYN = ROOT / "data" / "synthetic"
TRUTH = json.loads((SYN / "video" / "demo_r12_ground_truth.json").read_text(encoding="utf-8"))


class FrameFirstLLM(EchoLLM):
    """EchoLLM cites only the first four items and frames are listed last, so move interpreted
    frames to the front to exercise a visual citation."""

    def generate_json(self, system: str, user: str) -> str:
        if "Evidence:\n" not in user:  # finding capture, not a question
            return super().generate_json(system, user)
        head, evidence = user.split("Evidence:\n")
        lines = sorted(evidence.split("\n"), key=lambda ln: "(video_frame;" not in ln)
        return super().generate_json(system, head + "Evidence:\n" + "\n".join(lines))


def _plain_bar(iid: str, _conversation_id: str) -> dict[str, Any] | None:
    """AppTest cannot run the bar's browser code, so a plain field reports what was typed."""
    text = st.chat_input("Ask", key=f"chat_input_{iid}")
    return {"id": str(uuid4()), "kind": "text", "text": text} if text else None


@pytest.fixture()
def ui(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> tuple[AppTest, TestClient]:
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: FrameFirstLLM())
    narration = [TranscriptSegment(**n) for n in TRUTH["narration"]]
    monkeypatch.setattr("app.services.providers.get_stt_service",
                        lambda: FakeSpeechToText(narration))
    api_client.use_client(TestClient(app, base_url="http://testserver/api/v1"))
    monkeypatch.setattr("frontend.chat_bar.render", _plain_bar)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at, client


def _button(at: AppTest, label: str):  # type: ignore[no-untyped-def]
    matches = [b for b in at.button if b.label == label]
    assert matches, f"no button '{label}' among {[b.label for b in at.button]}"
    return matches[0]


def _by_label(elements, label: str):  # type: ignore[no-untyped-def]
    matches = [e for e in elements if e.label == label]
    assert matches, f"no element '{label}' among {[e.label for e in elements]}"
    return matches[0]


def _go(at: AppTest, page: str) -> None:
    at.sidebar.radio(key="nav").set_value(page).run()
    assert not at.exception, at.exception


def _upload_in_ui(at: AppTest, iid: str, path: Path, mime: str, options: list[str],
                  choose: str | None = None) -> None:
    """Use the upload dialog: pick a file, check what it can be, upload it."""
    _button(at, ":material/add: Upload evidence").click().run()
    at.file_uploader(key=f"file_{iid}").set_value((path.name, path.read_bytes(), mime)).run()
    kind = _by_label(at.selectbox, "What is this file?")
    assert kind.options == options
    if choose:
        kind.select(choose).run()
    before = _tabs_position(at)
    at.button(key=f"upload_{iid}").click().run()
    assert not at.exception, at.exception
    assert f"Uploaded {path.name}" in _text(at)
    assert _tabs_position(at) == before  # if the tabs move, the browser jumps to Overview


def _tabs_position(at: AppTest) -> list[int]:
    """Where the workspace tabs sit on the page."""
    return [i for i, block in at.main.children.items() if block.type == "tab_container"]


def _ask(at: AppTest, api: TestClient, iid: str, question: str) -> dict[str, Any]:
    """Type a question in the UI; return the stored turn with its intent and evidence."""
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    messages = api.get(f"/api/v1/inspections/{iid}/conversations").json()[-1]["messages"]
    user, answer = messages[-2], messages[-1]
    assert user["content"] == question
    return {**answer, "intent": user["intent_label"]}


def _cited(turn: dict[str, Any], source_type: str) -> list[dict[str, Any]]:
    return [e for e in turn["evidence"] if e["cited"] and e["source_type"] == source_type]


def _text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [h.value for h in at.subheader] + [h.value for h in at.header]
    parts += [s.value for s in at.success] + [i.value for i in at.info]
    parts += [e.value for e in at.error] + [w.value for w in at.warning]
    return "\n".join(str(p) for p in parts)


def test_full_inspection_by_text_in_the_ui(ui: tuple[AppTest, TestClient]) -> None:
    at, api = ui

    # 1. register an asset and start an inspection from the UI
    _go(at, "Assets")
    _button(at, ":material/add: New asset").click().run()
    _by_label(at.text_input, "Asset code").set_value("ASSET-012")
    _by_label(at.text_input, "Name").set_value("Server Rack R-12")
    _by_label(at.text_input, "Model number").set_value("RX-900")
    _button(at, "Create asset").click().run()
    assert "Created ASSET-012" in _text(at)

    # the list opens one asset at a time, and "back" returns to the list
    [view] = [b for b in at.button if str(b.key).startswith("asset_view_")]
    view.click().run()
    assert "Inspection history" in _text(at)
    at.button(key="asset_back").click().run()
    assert "Inspection history" not in _text(at)

    _go(at, "Inspections")
    _button(at, ":material/add: New inspection").click().run()
    _by_label(at.text_input, "Title").set_value("Quarterly cooling inspection")
    _button(at, "Create inspection").click().run()
    assert "(draft)" in _text(at)
    _button(at, "Open").click().run()
    assert at.sidebar.radio(key="nav").value == "Workspace"
    iid = at.session_state["inspection_id"]
    assert "Quarterly cooling inspection" in at.header[0].value

    # 2. start the inspection (Overview tab), which opens step 1
    step = f"step_{iid}"
    assert _text(at).count("Press **Start inspection**") == 4 and not at.chat_input
    at.button(key=f"advance_{iid}").click().run()
    assert at.session_state[step] == "1. Evidence"
    assert api.get(f"/api/v1/inspections/{iid}").json()["status"] == "in_progress"

    # 3. evidence: manual + past report + video + telemetry, each through the upload dialog,
    #    which offers only what that file can be; telemetry is processed from the UI button
    pdf_kinds = ["Manual (procedures, explanations)", "Past inspection / incident report"]
    _upload_in_ui(at, iid, SYN / "docs" / "R12_Cooling_Power_Environmental_Manual.pdf",
                  "application/pdf", pdf_kinds)
    _upload_in_ui(at, iid, SYN / "docs" / "IR-2026-0719_Incident_Inspection.pdf",
                  "application/pdf", pdf_kinds, choose="historical_report")
    _upload_in_ui(at, iid, SYN / "video" / "demo_r12.mp4", "video/mp4",
                  ["Inspection video (frames and narration)"])
    _upload_in_ui(at, iid, SYN / "telemetry_r12.csv", "text/csv",
                  ["Telemetry readings (sensor data)"])
    files = api.get(f"/api/v1/inspections/{iid}/evidence").json()
    assert sorted((f["file_type"], f["document_role"]) for f in files if f["document_role"]) == [
        ("document", "historical_report"), ("document", "manual")]
    [csv_id] = [f["id"] for f in files if f["file_type"] == "csv"]
    assert "4 file(s) are not processed yet" in _text(at) and not at.chat_input
    assert at.button(key=f"to_copilot_{iid}").disabled
    for e in files:
        if e["id"] != csv_id:
            api.post(f"/api/v1/evidence/{e['id']}/process")
    at.run()
    at.button(key=f"process_{csv_id}").click().run()
    states = {e["processing_status"] for e in api.get(f"/api/v1/inspections/{iid}/evidence").json()}
    assert states == {"processed"}
    assert any(len(d.value) for d in at.dataframe)  # telemetry analysis table is shown
    at.button(key=f"to_copilot_{iid}").click().run()
    assert at.session_state[step] == "2. AI Copilot" and at.chat_input
    assert _text(at).count("Finish your questions in step 2 first.") == 2

    # 4a. procedure question: answered from the manual
    turn = _ask(at, api, iid, "What is the procedure when a fan fails?")
    assert turn["intent"] == "procedure_lookup" and turn["answer_status"] == "answered"
    assert any("Manual" in e["label"] for e in _cited(turn, "document_chunk"))
    joined = _text(at)
    assert "[E1]" in joined and "AI-written - not verified" in joined
    assert "Intent: procedure lookup" in joined

    # 4b. telemetry question: the cited numbers are the stored analysis of the uploaded CSV
    turn = _ask(at, api, iid, "Did fan 3 drop below its minimum speed during this inspection?")
    assert turn["intent"] == "telemetry_investigation" and turn["answer_status"] == "answered"
    [reading] = _cited(turn, "telemetry_analysis")
    assert reading["label"] == "telemetry analysis: fan_speed"
    rows = (SYN / "telemetry_r12.csv").read_text(encoding="utf-8").splitlines()
    column = rows[0].split(",").index("fan_speed_rpm")
    speeds = [float(v) for v in (r.split(",")[column] for r in rows[1:]) if v.strip()]
    assert f"min {min(speeds):g}," in reading["text"]
    assert "outside the limit" in reading["text"]

    # 4c. historical question: answered from the past report
    turn = _ask(at, api, iid,
                "Have we seen a similar fan problem on this rack in past inspections?")
    assert turn["intent"] == "historical_investigation" and turn["answer_status"] == "answered"
    assert any("IR-2026-0719" in e["label"] for e in _cited(turn, "document_chunk"))

    # 4d. visual question about something the video never shows: no frame is offered as proof
    turn = _ask(at, api, iid, "Is there any smoke visible on the rack in the video?")
    assert not [e for e in turn["evidence"] if e["source_type"] == "video_frame"]
    assert "does not show it" in _text(at)  # the examined frames are still shown to the user
    assert turn["content"].startswith(NO_FRAME_MESSAGE)  # and the answer says so

    # 4e. visual question: an interpreted frame is cited at a time when amber really is on screen
    turn = _ask(at, api, iid, "When does the amber LED appear on the fan tray in the video?")
    assert turn["intent"] == "historical_investigation" and turn["answer_status"] == "answered"
    frames = _cited(turn, "video_frame")
    assert frames
    for frame in frames:
        assert any(a <= frame["timestamp_seconds"] < b
                   for a, b in TRUTH["amber_led_visible_intervals"])
    assert "interpreted from the image itself" in str(at)
    assert NO_FRAME_MESSAGE not in turn["content"]
    frame_ids = {f["source_record_id"] for f in frames}

    # 4f. a finding about what the frame shows keeps the frame the previous answer cited
    _ask(at, api, iid, "Log a finding that the amber status LED is lit on the fan tray")
    assert "A pending finding was saved" in _text(at)

    # 5. findings: pending (AI/chat) -> confirmed by the inspector
    at.button(key=f"advance_{iid}").click().run()
    assert api.get(f"/api/v1/inspections/{iid}").json()["status"] == "findings_review"
    assert at.session_state[step] == "3. Findings" and at.chat_input  # can still go back and ask
    assert at.button(key=f"to_report_{iid}").disabled
    pending = api.get(f"/api/v1/inspections/{iid}/findings?status=pending_review").json()
    # the one said in chat, and one for each of the five sensors that left its limits
    assert [f["generated_by"] for f in pending] == ["inspector"] + ["system"] * 5
    assert "Pending your review (suggestions) (6)" in _text(at)
    assert "automatic check of the readings" in _text(at)
    at.button(key=f"confirm_{pending[0]['id']}").click().run()
    confirmed = api.get(f"/api/v1/inspections/{iid}/findings").json()
    assert confirmed[0]["status"] == "confirmed" and confirmed[0]["provenance"] == "human_confirmed"

    # 6. generate and approve the report
    at.button(key=f"to_report_{iid}").click().run()
    assert at.session_state[step] == "4. Report"
    at.button(key=f"gen_{iid}").click().run()
    assert not at.exception, at.exception
    report = api.get(f"/api/v1/inspections/{iid}/reports").json()[0]
    assert report["version"] == 1 and report["status"] == "draft"
    shown = _text(at)
    full = api.get(f"/api/v1/reports/{report['id']}").json()["content"]
    refs = [r for sec in full["sections"] for st in sec["statements"] for r in st["evidence_refs"]]
    assert frame_ids & {r["source_record_id"] for r in refs}  # the frame reaches the report
    assert "Inspector-confirmed" in shown and "AI-written - not verified" in shown
    at.button(key=f"approve_{report['id']}").click().run()
    assert api.get(f"/api/v1/inspections/{iid}").json()["status"] == "completed"
    assert api.get(f"/api/v1/reports/{report['id']}").json()["status"] == "approved"

    # 7. metrics tab reflects the six chat turns
    at.button(key=f"to_metrics_{iid}").click().run()
    assert at.session_state[step] == "5. Metrics"
    assert any(m.label == "Chat turns" and str(m.value) == "6" for m in at.metric)
    at.run()
    assert re.search(r"completed", _text(at), re.I)
