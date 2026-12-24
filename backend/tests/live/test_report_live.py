"""Live: real Gemini writes the report narrative; the validator must accept it (or the report
must be marked partial). Run: pytest -m live"""
import json

import pytest
from fastapi.testclient import TestClient

from tests.live.test_chat_e2e_live import ROOT, _upload, live_client  # noqa: F401

pytestmark = pytest.mark.live


def test_real_llm_report_passes_validation(live_client: TestClient) -> None:  # noqa: F811
    c = live_client
    aid = c.post("/api/v1/assets", json={"asset_code": "ASSET-012", "name": "Server Rack R-12",
                                         "asset_type": "server_rack"}).json()["id"]
    iid = c.post("/api/v1/inspections", json={"asset_id": aid, "title": "Q4"}).json()["id"]
    c.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    _upload(c, iid, ROOT / "docs" / "R12_Cooling_Power_Environmental_Manual.pdf",
            "application/pdf", "manual")
    _upload(c, iid, ROOT / "docs" / "IR-2026-0719_Incident_Inspection.pdf",
            "application/pdf", "historical_report")
    _upload(c, iid, ROOT / "telemetry_r12.csv", "text/csv")
    c.post(f"/api/v1/inspections/{iid}/findings", json={
        "title": "Fan 3 speed below minimum",
        "description": "Fan 3 slowed below the minimum permitted speed during the inspection.",
        "severity": "high"})
    c.patch(f"/api/v1/inspections/{iid}", json={"status": "findings_review"})
    r = c.post(f"/api/v1/inspections/{iid}/reports/generate")
    assert r.status_code == 201, r.text
    rep = r.json()
    for sec in rep["content"]["sections"]:
        print(f"\n[{sec['key']}]")
        for st in sec["statements"]:
            print(f"  ({st['provenance']}) {st['text'][:160]}")
    print("partial:", rep["is_partial"], "| issues:", [i["code"] for i in rep["validation_issues"]])
    assert not [i for i in rep["validation_issues"] if i["severity"] == "error"]
    narrative = [s for sec in rep["content"]["sections"]
                 if sec["key"] in ("summary", "follow_up_actions") for s in sec["statements"]]
    assert all(s["provenance"] == "llm_interpretation" for s in narrative)
    assert "human_confirmed" in json.dumps(rep["content"])
