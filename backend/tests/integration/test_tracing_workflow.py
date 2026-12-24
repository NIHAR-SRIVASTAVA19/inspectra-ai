"""A real chat turn (workflow + Postgres) traced into a recording Langfuse stub."""
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.observability.redaction import Redactor
from app.observability.tracing import LangfuseTracer
from tests.helpers import EchoLLM
from tests.unit.test_observability import StubLangfuse

pytestmark = pytest.mark.integration


def test_every_step_of_a_turn_is_traced_without_personal_data(
        client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    lf = StubLangfuse()
    inspector = get_settings().inspector_name
    tracer = LangfuseTracer(lf, Redactor([inspector, "Nihar Srivastava"]))
    monkeypatch.setattr("app.services.providers.get_tracer", lambda: tracer)
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: EchoLLM())
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack",
        "model_number": "RX-900", "location": "Hall A"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})

    r = client.post(f"/api/v1/inspections/{iid}/chat", json={
        "text": "Nihar Srivastava here, what is the model number of this rack? nihar@x.com"})
    assert r.status_code == 200
    body = r.json()
    assert body["trace_id"]

    names = [kw["name"] for k, kw in lf.calls if k == "span"]
    assert names[:3] == ["input", "intent", "context"]
    assert {"asset_info", "generate", "persist"} <= set(names)
    assert [k for k, _ in lf.calls].count("trace") == 1
    trace = next(kw for k, kw in lf.calls if k == "trace")
    assert trace["id"] == body["trace_id"]
    gen = next(kw for k, kw in lf.calls if k == "generation")
    assert gen["name"] == "llm_answer"
    intent_span = next(kw for k, kw in lf.calls if k == "span" and kw["name"] == "intent")
    assert intent_span["metadata"]["intent"] == "asset_information"
    update = next(kw for k, kw in lf.calls if k == "update")
    assert update["output"]["answer_status"] == "answered"
    blob = repr(lf.calls).lower()
    assert "nihar" not in blob and "@x.com" not in blob
    assert "rx-900" not in blob  # the answer/evidence text is never traced, only its length
    # the stored execution links back to the trace
    metrics = client.get("/api/v1/metrics/summary", params={"inspection_id": iid}).json()
    assert metrics["traced_turns"] == 1


def test_a_turn_still_works_when_langfuse_is_broken(
        client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class Down(StubLangfuse):
        def trace(self, **kw):  # type: ignore[no-untyped-def]
            raise ConnectionError("langfuse unreachable")

    monkeypatch.setattr("app.services.providers.get_tracer",
                        lambda: LangfuseTracer(Down(), Redactor([])))
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: EchoLLM())
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-014", "name": "R", "asset_type": "server_rack",
        "model_number": "RX-900"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    r = client.post(f"/api/v1/inspections/{iid}/chat", json={"text": "model number of this rack?"})
    assert r.status_code == 200 and r.json()["answer_status"] == "answered"


def test_evaluation_endpoint_reports_saved_model_results(client: TestClient) -> None:
    e = client.get("/api/v1/metrics/evaluation").json()
    assert e["intent"]["test_examples"] == 675 and 0 < e["intent"]["threshold"] < 1
    assert 0.85 < e["intent"]["accuracy"] <= 1.0
    assert set(e["intent"]["per_class"]["procedure_lookup"]) == {"precision", "recall", "f1"}
    assert e["retrieval"]["runs"]["role_filter"]["recall@5"] >= 0.9
    assert e["visual"]["false_groundings_on_absent_things"] == 0
