import io
import json
import unicodedata
from pathlib import Path
from typing import Any
from uuid import uuid4

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import DocumentChunk, Message, ReportEvidence, TelemetryAnalysisResult
from app.db.session import get_session
from app.main import app
from app.schemas.provenance import Provenance
from app.schemas.report import EvidenceRef, InspectionReport, ReportSection, ReportStatement
from app.services.llm_service import FakeLLM, LLMError
from app.services.report_validator import validate_report
from tests.helpers import EchoLLM

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3] / "data" / "synthetic"
DOCS = ROOT / "docs"


@pytest.fixture()
def llm(monkeypatch: pytest.MonkeyPatch) -> EchoLLM:
    echo = EchoLLM()
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: echo)
    return echo


def _upload(client: TestClient, iid: str, path: Path, mime: str, role: str | None = None) -> None:
    eid = client.post(f"/api/v1/inspections/{iid}/evidence",
                      files={"file": (path.name, io.BytesIO(path.read_bytes()), mime)},
                      data={"document_role": role} if role else {}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")


def _db():  # type: ignore[no-untyped-def]
    return next(app.dependency_overrides[get_session]())


def _ids(model: Any, **where: Any) -> list[Any]:
    db = _db()
    try:
        stmt = select(model.id)
        for k, v in where.items():
            stmt = stmt.where(getattr(model, k) == v)
        return list(db.scalars(stmt))
    finally:
        db.close()


@pytest.fixture()
def prepared(client: TestClient, llm: EchoLLM) -> dict[str, Any]:
    """In findings_review with: 1 confirmed manual finding (with evidence), 1 pending AI
    suggestion, 1 rejected one."""
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Server Rack R-12", "asset_type": "server_rack",
        "model_number": "RX-900"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "Q4"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    _upload(client, iid, DOCS / "R12_Cooling_Power_Environmental_Manual.pdf",
            "application/pdf", "manual")
    _upload(client, iid, DOCS / "IR-2026-0719_Incident_Inspection.pdf",
            "application/pdf", "historical_report")
    _upload(client, iid, ROOT / "telemetry_r12.csv", "text/csv")
    fan = next(a for a in client.get(f"/api/v1/inspections/{iid}/telemetry").json()["analysis"]
               if a["sensor_name"] == "fan_speed")
    confirmed = client.post(f"/api/v1/inspections/{iid}/findings", json={
        "title": "Fan 3 degraded", "description": "Fan 3 ran below the minimum speed.",
        "severity": "high", "evidence": [{"source_type": "telemetry_analysis",
                                          "source_record_id": fan["id"]}]}).json()

    def suggest(text: str) -> str:
        return str(_suggest(client, iid, text))

    pending = suggest("Log a finding: filter looks dusty")
    rejected = suggest("Log a finding: label is missing")
    client.patch(f"/api/v1/findings/{rejected}", json={"action": "reject"})
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "findings_review"})
    return {"iid": iid, "aid": aid, "confirmed": confirmed, "pending": pending,
            "rejected": rejected, "fan": fan}


def _suggest(client: TestClient, iid: str, text: str) -> str:
    # LLM down -> the inspector's own words are saved verbatim as a pending suggestion
    from _pytest.monkeypatch import MonkeyPatch  # noqa: PLC0415

    mp = MonkeyPatch()
    mp.setattr("app.services.providers.get_llm_service", lambda: FakeLLM([LLMError("x")]))
    try:
        r = client.post(f"/api/v1/inspections/{iid}/chat", json={"text": text})
    finally:
        mp.undo()
    return str(r.json()["finding_id"])


def _generate(client: TestClient, iid: str) -> Any:
    return client.post(f"/api/v1/inspections/{iid}/reports/generate")


def _sections(report: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return {s["key"]: s["statements"] for s in report["content"]["sections"]}


def test_generation_rules(client: TestClient, llm: EchoLLM) -> None:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-050", "name": "R", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    early = _generate(client, iid)
    assert early.status_code == 409 and "findings_review" in early.text
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "findings_review"})
    empty = _generate(client, iid)
    assert empty.status_code == 409 and "No confirmed or edited findings" in empty.text
    assert client.post(f"/api/v1/inspections/{uuid4()}/reports/generate").status_code == 404


def test_report_content_provenance_and_evidence(client: TestClient,
                                                prepared: dict[str, Any]) -> None:
    r = _generate(client, prepared["iid"])
    assert r.status_code == 201, r.text
    rep = r.json()
    assert rep["version"] == 1 and rep["status"] == "draft" and rep["is_partial"] is False
    assert [i for i in rep["validation_issues"] if i["severity"] == "error"] == []
    sec = _sections(rep)

    obs = sec["observations"]
    assert len(obs) == 1 and obs[0]["provenance"] == "human_confirmed"
    assert "Fan 3 degraded" in obs[0]["text"]
    assert "severity set by inspector: high" in obs[0]["text"]
    assert obs[0]["finding_id"] == prepared["confirmed"]["id"]

    pending_text = " ".join(s["text"] for s in sec["unresolved_items"])
    assert "NOT confirmed" in pending_text and "filter looks dusty" in pending_text
    assert all(s["provenance"] != "human_confirmed" for s in sec["unresolved_items"])
    everything = json.dumps(rep["content"])
    assert "label is missing" not in everything  # rejected suggestions never appear

    assert sec["summary"] and sec["follow_up_actions"]
    for st in [*sec["summary"], *sec["follow_up_actions"]]:
        assert st["provenance"] == "llm_interpretation" and st["evidence_refs"]

    fan = prepared["fan"]
    tele = next(s for s in sec["telemetry_findings"] if "fan_speed" in s["text"])
    assert tele["provenance"] == "observed"
    assert f"min {fan['min_value']:g}" in tele["text"]
    assert f"{fan['exceedance_count']} readings outside the limit" in tele["text"]
    assert any("IR-2026-0719" in s["text"] for s in sec["historical_references"])
    signals = sec["model_signals"]
    assert signals and all(s["provenance"] == "ml_signal" and s["evidence_refs"]
                           for s in signals)
    assert any("finding recording predicted for 2 message(s)" in s["text"] for s in signals)
    assert rep["content"]["asset"]["asset_code"] == "ASSET-012"
    assert {f["file_name"] for f in rep["content"]["supporting_files"]} >= {
        "telemetry_r12.csv", "IR-2026-0719_Incident_Inspection.pdf"}
    assert rep["content"]["system_metrics"]["turns"] == 2

    refs = {(r_["source_type"], r_["source_record_id"]) for s in sum(sec.values(), [])
            for r_ in s["evidence_refs"]}
    stored = _ids(ReportEvidence, report_id=rep["id"])
    assert len(stored) == len(refs) > 0


def test_pdf_is_written_downloadable_and_labels_provenance(
    client: TestClient, prepared: dict[str, Any]
) -> None:
    rep = _generate(client, prepared["iid"]).json()
    dl = client.get(f"/api/v1/reports/{rep['id']}/download")
    assert dl.status_code == 200 and dl.headers["content-type"] == "application/pdf"
    raw = "".join(p.get_text() for p in pymupdf.open(stream=dl.content, filetype="pdf"))
    # line wrapping may split phrases and the PDF font uses ligatures (fi, ffi)
    text = "".join(unicodedata.normalize("NFKC", raw).split())
    for needle in ("Inspection Report", "Inspector-confirmed", "LLM interpretation",
                   "NOT confirmed", "Fan 3 degraded", "ASSET-012"):
        assert "".join(needle.split()) in text, needle


def test_versions_and_lifecycle_complete_the_inspection(client: TestClient,
                                                        prepared: dict[str, Any]) -> None:
    iid = prepared["iid"]
    v1 = _generate(client, iid).json()
    v2 = _generate(client, iid).json()
    assert (v1["version"], v2["version"]) == (1, 2)
    listed = client.get(f"/api/v1/inspections/{iid}/reports").json()
    assert [r["version"] for r in listed] == [2, 1]
    assert client.post(f"/api/v1/reports/{v1['id']}/submit").status_code == 409  # superseded
    assert client.post(f"/api/v1/reports/{v2['id']}/approve").status_code == 409  # not reviewed
    sub = client.post(f"/api/v1/reports/{v2['id']}/submit")
    assert sub.status_code == 200 and sub.json()["status"] == "under_review"
    assert client.post(f"/api/v1/reports/{v2['id']}/submit").status_code == 409
    ok = client.post(f"/api/v1/reports/{v2['id']}/approve")
    assert ok.status_code == 200
    assert ok.json()["status"] == "approved" and ok.json()["approved_by"]
    assert client.get(f"/api/v1/inspections/{iid}").json()["status"] == "completed"
    assert client.post(f"/api/v1/reports/{v2['id']}/approve").status_code == 409
    # past reports are reachable from the asset
    asset = client.get(f"/api/v1/assets/{prepared['aid']}").json()
    assert [r["version"] for r in asset["reports"]] == [2, 1]
    assert client.get(f"/api/v1/reports/{uuid4()}").status_code == 404


def test_llm_failure_gives_a_marked_partial_report_not_invented_text(
    client: TestClient, prepared: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.services.providers.get_llm_service",
                        lambda: FakeLLM([LLMError("down")] * 4))
    rep = _generate(client, prepared["iid"]).json()
    sec = _sections(rep)
    assert rep["is_partial"] is True and sec["summary"] == [] and sec["follow_up_actions"] == []
    assert sec["observations"] and sec["telemetry_findings"]  # deterministic parts remain
    assert any(i["code"] == "partial_report" for i in rep["validation_issues"])
    dl = client.get(f"/api/v1/reports/{rep['id']}/download")
    pdf_text = "".join(unicodedata.normalize("NFKC", "".join(p.get_text().split()))
                       for p in pymupdf.open(stream=dl.content, filetype="pdf"))
    assert "PARTIALREPORT" in pdf_text


def test_invalid_llm_output_cannot_reach_the_report(
    client: TestClient, prepared: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = json.dumps({"statements": [
        {"text": "Everything is fine and the fan runs at 9999 rpm.", "evidence_keys": ["E1"]},
        {"text": "An uncited claim.", "evidence_keys": []}]})
    monkeypatch.setattr("app.services.providers.get_llm_service",
                        lambda: FakeLLM([bad] * 6))
    rep = _generate(client, prepared["iid"]).json()
    assert rep["is_partial"] is True
    assert "9999" not in json.dumps(rep["content"]) and "uncited claim" not in json.dumps(
        rep["content"])


def _report_with(statement: ReportStatement, key: str = "observations") -> InspectionReport:
    base = InspectionReport.model_validate_json(json.dumps({
        "metadata": {"version": 1, "inspection_code": "X", "title": "t", "inspector": "i",
                     "inspection_date": "2026-01-01T00:00:00Z", "inspection_status": "x",
                     "generated_at": "2026-01-01T00:00:00Z", "generated_by": "i"},
        "asset": {"asset_code": "A", "name": "n", "asset_type": "t", "manufacturer": None,
                  "model_number": None, "serial_number": None, "location": None,
                  "status": "operational"},
        "sections": [], "supporting_files": [], "system_metrics": {}}))
    base.sections = [ReportSection(key=key, title=key, statements=[statement])]  # type: ignore[arg-type]
    return base


def _codes(iid: str, st: ReportStatement, key: str = "observations") -> list[str]:
    db = _db()
    try:
        from uuid import UUID  # noqa: PLC0415

        issues = validate_report(db, UUID(iid), _report_with(st, key))
        return [f"{i.severity}:{i.code}" for i in issues]
    finally:
        db.close()


def test_validator_catches_each_kind_of_bad_statement(client: TestClient,
                                                      prepared: dict[str, Any]) -> None:
    iid = prepared["iid"]
    ghost = EvidenceRef(source_type="document_chunk", source_record_id=uuid4(), label="x")
    assert "error:missing_evidence" in _codes(iid, ReportStatement(
        text="t", provenance=Provenance.OBSERVED, evidence_refs=[ghost]))
    assert "warning:uncited" in _codes(iid, ReportStatement(
        text="no evidence", provenance=Provenance.OBSERVED))
    chunk = _ids(DocumentChunk)[0]
    ref = EvidenceRef(source_type="document_chunk", source_record_id=chunk, label="doc")
    assert "error:llm_provenance" in _codes(iid, ReportStatement(
        text="x", provenance=Provenance.OBSERVED, evidence_refs=[ref]), key="summary")
    # human_confirmed text must be a confirmed finding
    pending = prepared["pending"]
    assert "error:unconfirmed_marked_confirmed" in _codes(iid, ReportStatement(
        text="x", provenance=Provenance.HUMAN_CONFIRMED, evidence_refs=[ref],
        finding_id=pending))
    assert "error:unconfirmed_marked_confirmed" in _codes(iid, ReportStatement(
        text="x", provenance=Provenance.HUMAN_CONFIRMED, evidence_refs=[ref]))
    ana = _ids(TelemetryAnalysisResult)[0]
    tele_ref = EvidenceRef(source_type="telemetry_analysis", source_record_id=ana, label="t")
    assert "error:number_mismatch" in _codes(iid, ReportStatement(
        text="The maximum was 987654 rpm.", provenance=Provenance.OBSERVED,
        evidence_refs=[tele_ref]), key="telemetry_findings")
    assert _codes(iid, ReportStatement(
        text="Fan limit", provenance=Provenance.OBSERVED, evidence_refs=[ref])) == []


def test_chat_can_generate_a_draft_report_when_allowed(client: TestClient,
                                                       prepared: dict[str, Any]) -> None:
    r = client.post(f"/api/v1/inspections/{prepared['iid']}/chat",
                    json={"text": "Generate the inspection report"}).json()
    assert r["route"] == "report" and "Draft report v1 created" in r["text"]
    assert len(client.get(f"/api/v1/inspections/{prepared['iid']}/reports").json()) == 1


def test_report_never_states_the_inspectors_emotion(client: TestClient,
                                                     prepared: dict[str, Any]) -> None:
    with _db() as db:
        messages = list(db.scalars(select(Message).where(Message.role == "user")
                                   .order_by(Message.created_at)))
        messages[0].emotion_label, messages[0].emotion_confidence = "angry", 0.8
        db.commit()
    report = _generate(client, prepared["iid"])
    assert "angry" not in report.text  # the assignment forbids inferring a psychological state
    signals = _sections(report.json())["model_signals"]
    emotion = [s for s in signals if s["text"].startswith("Speech emotion model")]
    assert len(emotion) == 1 and "ran on 1 voice turn(s)" in emotion[0]["text"]
    assert "uncertain tone hint" in emotion[0]["text"]
    assert emotion[0]["provenance"] == "ml_signal"
