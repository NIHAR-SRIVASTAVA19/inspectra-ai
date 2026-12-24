"""Live check against the local Langfuse v2 container (docker compose up -d langfuse):
a real chat turn is traced, then the stored trace is read back through Langfuse's own API."""
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app.observability.tracing import build_tracer
from tests.helpers import EchoLLM

pytestmark = pytest.mark.live
HOST, PK, SK = "http://localhost:3000", "pk-lf-inspectra-dev", "sk-lf-inspectra-dev"


def test_trace_arrives_in_langfuse_with_step_spans_and_no_personal_data(
        client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        httpx.get(f"{HOST}/api/public/health", timeout=3).raise_for_status()
    except Exception:
        pytest.skip("local Langfuse is not running")
    tracer = build_tracer(HOST, PK, SK, ["Nihar Srivastava"])
    assert tracer.enabled
    monkeypatch.setattr("app.services.providers.get_tracer", lambda: tracer)
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: EchoLLM())
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-LF1", "name": "Rack R-12", "asset_type": "server_rack",
        "model_number": "RX-900"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    body = client.post(f"/api/v1/inspections/{iid}/chat", json={
        "text": "Nihar Srivastava asks: what is the model number of this rack?"}).json()
    tracer.flush()

    trace = None
    for _ in range(30):  # ingestion is asynchronous
        r = httpx.get(f"{HOST}/api/public/traces/{body['trace_id']}", auth=(PK, SK), timeout=10)
        if r.status_code == 200 and len(r.json().get("observations", [])) >= 6:
            trace = r.json()
            break
        time.sleep(1)
    assert trace is not None, "trace did not arrive in Langfuse"
    names = {o["name"] for o in trace["observations"]}
    assert {"input", "intent", "context", "generate", "persist", "llm_answer"} <= names
    assert "nihar" not in repr(trace).lower() and "srivastava" not in repr(trace).lower()
    assert trace["name"] == "chat_turn"
