"""Seed the demo: asset ASSET-012 (Server Rack R-12), an in-progress inspection, and all synthetic
evidence uploaded and processed through the public API.

    docker compose exec api python scripts/seed_demo.py [--skip-video]

Video processing makes ~33 Gemini caption calls and takes a few minutes on the free tier
(12 requests/minute). Everything uploaded here is synthetic."""
import argparse
import sys
import time
from pathlib import Path

import httpx

DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic"
FILES = [  # (path, mime, document_role)
    (DATA / "telemetry_r12.csv", "text/csv", None),
    (DATA / "docs" / "R12_Cooling_Power_Environmental_Manual.pdf", "application/pdf", "manual"),
    (DATA / "docs" / "IR-2026-0214_Quarterly_Inspection.pdf", "application/pdf",
     "historical_report"),
    (DATA / "docs" / "IR-2026-0719_Incident_Inspection.pdf", "application/pdf",
     "historical_report"),
    (DATA / "docs" / "INC-2026-031_Humidity_Incident.pdf", "application/pdf",
     "historical_report"),
    (DATA / "video" / "demo_r12.mp4", "video/mp4", None),
]


def wait_done(http: httpx.Client, inspection_id: str, timeout_s: int = 900) -> list[dict]:
    end = time.time() + timeout_s
    while time.time() < end:
        rows = http.get(f"/inspections/{inspection_id}/evidence").json()
        if all(r["processing_status"] in ("processed", "failed") for r in rows):
            return rows
        time.sleep(3)
    raise SystemExit("Timed out waiting for evidence processing")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000/api/v1")
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()
    http = httpx.Client(base_url=args.api, timeout=120)
    try:
        http.get("/health").raise_for_status()
    except httpx.HTTPError as exc:
        print(f"API not reachable at {args.api}: {exc}")
        return 1

    existing = http.get("/assets", params={"q": "ASSET-012"}).json()
    asset = next((a for a in existing if a["asset_code"] == "ASSET-012"), None)
    if asset is None:
        asset = http.post("/assets", json={
            "asset_code": "ASSET-012", "name": "Server Rack R-12", "asset_type": "server_rack",
            "serial_number": "SN-R12-0042", "manufacturer": "Acme Racks",
            "model_number": "RX-900", "location": "Data Hall B, Row 4"}).json()
        print("created asset ASSET-012")
    inspection = http.post("/inspections", json={
        "asset_id": asset["id"], "title": "R-12 incident inspection (demo)"}).json()
    iid = inspection["id"]
    http.patch(f"/inspections/{iid}", json={"status": "in_progress"}).raise_for_status()
    print(f"inspection {inspection['inspection_code']} started")

    for path, mime, role in FILES:
        if args.skip_video and path.suffix == ".mp4":
            continue
        r = http.post(f"/inspections/{iid}/evidence", files={"file": (path.name, path.read_bytes(),
                      mime)}, data={"document_role": role} if role else None)
        r.raise_for_status()
        http.post(f"/evidence/{r.json()['id']}/process").raise_for_status()
        print(f"  uploaded + processing: {path.name}", flush=True)

    print("waiting for processing (the video takes a few minutes) ...", flush=True)
    rows = wait_done(http, iid)
    for r in rows:
        print(f"  {r['processing_status']:9} {r['file_name']}"
              + (f"  ({r['processing_error']})" if r["processing_error"] else ""))
    ok = all(r["processing_status"] == "processed" for r in rows)
    print(f"\nOpen http://localhost:8501 -> Inspections -> {inspection['inspection_code']}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
