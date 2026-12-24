import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

SYNTHETIC = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "telemetry_r12.csv"


def _setup(client: TestClient, content: bytes, name: str = "telemetry.csv") -> tuple[str, str]:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    eid = client.post(f"/api/v1/inspections/{iid}/evidence",
                      files={"file": (name, io.BytesIO(content), "text/csv")}).json()["id"]
    assert client.post(f"/api/v1/evidence/{eid}/process").status_code == 202
    return str(iid), str(eid)


def test_synthetic_csv_end_to_end_matches_independent_calculation(client: TestClient) -> None:
    iid, eid = _setup(client, SYNTHETIC.read_bytes())
    ev = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert ev["processing_status"] == "processed", ev["processing_error"]

    body = client.get(f"/api/v1/inspections/{iid}/telemetry", params={"limit": 10000}).json()
    # 121 data lines - 1 bad timestamp - 1 duplicate = 119 rows x 5 sensors
    assert body["reading_count"] == 119 * 5
    invalid = [r for r in body["readings"] if not r["is_valid"]]
    assert len(invalid) == 6 and all(r["value"] is None for r in invalid)

    # independent oracle: same rejection rules (bad timestamp, duplicate) applied with pandas
    df = pd.read_csv(SYNTHETIC)
    good_ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).notna()
    df2 = df[good_ts].drop_duplicates("timestamp")
    results = {a["sensor_name"]: a for a in body["analysis"]}
    ex = results["temperature_exhaust"]
    ex_valid = pd.to_numeric(df2["temperature_exhaust_c"], errors="coerce").dropna()
    assert ex["max_value"] == ex_valid.max() and ex["min_value"] == ex_valid.min()
    assert ex["exceedance_count"] == int((ex_valid > 38.0).sum()) > 0
    fn_valid = pd.to_numeric(df2["fan_speed_rpm"], errors="coerce").dropna()
    assert results["fan_speed"]["exceedance_count"] == int((fn_valid < 3000).sum()) > 0
    assert results["fan_speed"]["analysis_data"]["invalid_count"] == 3
    assert abs(results["power_draw"]["mean_value"]
               - pd.to_numeric(df2["power_draw_w"], errors="coerce").dropna().mean()) < 1e-3


def test_reprocessing_does_not_duplicate_readings(client: TestClient) -> None:
    csv = b"timestamp,humidity_pct\n2026-01-01T00:00:00Z,40\n2026-01-01T00:01:00Z,90\n"
    iid, eid = _setup(client, csv)
    first = client.get(f"/api/v1/inspections/{iid}/telemetry").json()
    # force a second ingestion of the same evidence: mark failed then retry
    from app.db.models import EvidenceFile  # noqa: PLC0415
    from app.db.session import get_session  # noqa: PLC0415
    from app.main import app  # noqa: PLC0415

    db = next(app.dependency_overrides[get_session]())
    row = db.get(EvidenceFile, eid)
    row.processing_status = "failed"  # type: ignore[union-attr]
    db.commit()
    db.close()
    assert client.post(f"/api/v1/evidence/{eid}/retry").status_code == 202
    second = client.get(f"/api/v1/inspections/{iid}/telemetry").json()
    assert second["reading_count"] == first["reading_count"] == 2
    assert len(second["analysis"]) == len(first["analysis"]) == 1
    assert second["analysis"][0]["exceedance_count"] == 1  # 90 > 80


def test_analyze_endpoint_window_and_validation(client: TestClient) -> None:
    csv = (b"timestamp,fan_speed_rpm\n2026-01-01T10:00:00Z,6000\n2026-01-01T10:01:00Z,2000\n"
           b"2026-01-01T10:02:00Z,1000\n")
    iid, _ = _setup(client, csv)
    r = client.post(f"/api/v1/inspections/{iid}/telemetry/analyze", json={
        "window_start": "2026-01-01T10:01:00Z", "window_end": "2026-01-01T10:02:00Z"})
    assert r.status_code == 200
    (res,) = r.json()
    assert res["min_value"] == 1000 and res["max_value"] == 2000 and res["mean_value"] == 1500
    assert res["exceedance_count"] == 2
    bad = client.post(f"/api/v1/inspections/{iid}/telemetry/analyze", json={
        "window_start": "2026-01-01T10:02:00Z", "window_end": "2026-01-01T10:01:00Z"})
    assert bad.status_code == 422
    # a sensor filter on the stored results
    only = client.get(f"/api/v1/inspections/{iid}/telemetry", params={"sensor": "fan_speed"}).json()
    assert only["reading_count"] == 3


def test_bad_csv_marks_evidence_failed(client: TestClient) -> None:
    iid, _ = _setup(client, b"time,foo\n1,2\n")
    ev = client.get(f"/api/v1/inspections/{iid}/evidence").json()[0]
    assert ev["processing_status"] == "failed"
    assert "timestamp" in ev["processing_error"]
    assert client.post(f"/api/v1/inspections/{iid}/telemetry/analyze", json={}).status_code == 409
