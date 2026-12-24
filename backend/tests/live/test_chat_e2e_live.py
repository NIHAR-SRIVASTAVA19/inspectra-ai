"""Live end-to-end: real Gemini (embeddings, VLM, LLM) + Groq STT through the chat API,
on the synthetic demo data. Slow (~4 min, rate-limited free tier). Run: pytest -m live."""
import io
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.services.embedding_service import build_embedding_service
from app.services.llm_service import GeminiLLM
from app.services.stt_service import GroqSpeechToText
from app.services.vlm_service import GeminiVision

pytestmark = pytest.mark.live
ROOT = Path(__file__).resolve().parents[3] / "data" / "synthetic"
TRUTH = json.loads((ROOT / "video" / "demo_r12_ground_truth.json").read_text(encoding="utf-8"))


@pytest.fixture()
def live_client(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    s = get_settings()
    if not (s.gemini_api_key and s.groq_api_key):
        pytest.skip("GEMINI_API_KEY and GROQ_API_KEY are required")
    embedder = build_embedding_service(s)
    vlm = GeminiVision(s.gemini_api_key, s.gemini_llm_model, max_rpm=s.vlm_max_rpm)
    llm = GeminiLLM(s.gemini_api_key, s.gemini_llm_model, max_rpm=s.llm_max_rpm)
    stt = GroqSpeechToText(s.groq_api_key, s.groq_stt_model)
    for name, obj in [("embedding", embedder), ("vlm", vlm), ("llm", llm), ("stt", stt)]:
        monkeypatch.setattr(f"app.services.providers.get_{name}_service", lambda o=obj: o)
    # use the real relevance cut-off
    monkeypatch.setattr("app.services.workflow_deps.get_settings", get_settings)
    return client


def _upload(c: TestClient, iid: str, path: Path, mime: str, role: str | None = None) -> None:
    eid = c.post(f"/api/v1/inspections/{iid}/evidence",
                 files={"file": (path.name, io.BytesIO(path.read_bytes()), mime)},
                 data={"document_role": role} if role else {}).json()["id"]
    c.post(f"/api/v1/evidence/{eid}/process")


def _ask(c: TestClient, iid: str, q: str) -> dict[str, Any]:
    r = c.post(f"/api/v1/inspections/{iid}/chat", json={"text": q})
    assert r.status_code == 200, r.text
    out = dict(r.json())
    print(f"\nQ: {q}\n  intent={out['intent']['label']} ({out['intent']['confidence']}) "
          f"route={out['route']} status={out['answer_status']}\n  A: {out['text'][:300]}")
    return out


def test_all_question_types_with_real_models(live_client: TestClient) -> None:
    c = live_client
    aid = c.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Server Rack R-12", "asset_type": "server_rack",
        "manufacturer": "Synthetic Systems", "model_number": "RX-900",
        "location": "Data Hall A"}).json()["id"]
    iid = c.post("/api/v1/inspections", json={"asset_id": aid, "title": "Q4"}).json()["id"]
    c.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    _upload(c, iid, ROOT / "docs" / "R12_Cooling_Power_Environmental_Manual.pdf",
            "application/pdf", "manual")
    for report in sorted((ROOT / "docs").glob("I*.pdf")):
        _upload(c, iid, report, "application/pdf", "historical_report")
    _upload(c, iid, ROOT / "telemetry_r12.csv", "text/csv")
    _upload(c, iid, ROOT / "video" / "demo_r12.mp4", "video/mp4")
    statuses = [e["processing_status"] for e in c.get(f"/api/v1/inspections/{iid}/evidence").json()]
    assert set(statuses) == {"processed"}, statuses

    asset = _ask(c, iid, "What is the model number and location of this rack?")
    assert asset["answer_status"] == "answered" and "RX-900" in asset["text"]

    proc = _ask(c, iid, "What is the procedure when a fan fails?")
    assert proc["answer_status"] == "answered" and proc["evidence"]

    tele = _ask(c, iid, "Did the fan speed drop below the limit and when?")
    assert tele["answer_status"] == "answered"
    assert any(e["kind"] == "telemetry_analysis" and e["cited"] for e in tele["evidence"])

    hist = _ask(c, iid, "Have we had a similar fan issue in past inspections?")
    assert hist["answer_status"] == "answered"

    vis = _ask(c, iid, "Is the amber LED visible anywhere in the video?")
    cited_frames = [e for e in vis["evidence"] if e["kind"] == "video_frame"]
    assert cited_frames
    assert all(any(a <= e["timestamp_seconds"] < b
                   for a, b in TRUTH["amber_led_visible_intervals"]) for e in cited_frames)

    refuse = _ask(c, iid, "What is the procedure for replacing the water cooling pump?")
    assert refuse["statements"] == [] or refuse["answer_status"] != "answered"
