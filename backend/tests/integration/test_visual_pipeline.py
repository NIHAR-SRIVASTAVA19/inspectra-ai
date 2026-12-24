import io
import json
import shutil
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.db.session import get_session
from app.main import app
from app.schemas.visual import VisualClaim
from app.services import evidence as evidence_service
from app.services import providers
from app.services.stt_service import FakeSpeechToText
from app.services.visual_service import investigate_visual_question
from app.services.vlm_service import FakeVision
from app.workflow.grounding import NO_FRAME_MESSAGE, ground_claims

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")]
VIDEO_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "video"
VIDEO = VIDEO_DIR / "demo_r12.mp4"
TRUTH = json.loads((VIDEO_DIR / "demo_r12_ground_truth.json").read_text(encoding="utf-8"))


@pytest.fixture()
def ingested(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> UUID:
    monkeypatch.setattr("app.services.providers.get_stt_service", lambda: FakeSpeechToText())
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    eid = client.post(f"/api/v1/inspections/{iid}/evidence", files={
        "file": ("demo.mp4", io.BytesIO(VIDEO.read_bytes()), "video/mp4")}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")
    assert client.get(f"/api/v1/inspections/{iid}/evidence").json()[0][
        "processing_status"] == "processed"
    return UUID(iid)


def _run(inspection_id: UUID, question: str):  # type: ignore[no-untyped-def]
    db = next(app.dependency_overrides[get_session]())
    try:
        return investigate_visual_question(
            db, question, inspection_id, providers.get_embedding_service(),
            providers.get_vector_store(), providers.get_vlm_service(),
            evidence_service.get_store(), k=5, max_interpret=3)
    finally:
        db.close()


def test_positive_question_is_retrieved_interpreted_and_grounded_at_true_timestamp(
    ingested: UUID,
) -> None:
    candidates, interps = _run(ingested, "Is the amber LED visible on the status panel?")
    assert candidates and interps and all(i.status == "interpreted" for i in interps)
    top = interps[0]
    claim = VisualClaim(text="An amber status LED is visible", frame_ids=[top.frame_id])
    result = ground_claims([claim], interps)
    g = result.claims[0]
    assert g.status == "grounded" and g.frame_id == top.frame_id
    # the cited timestamp is really inside an interval where amber is drawn
    assert any(a <= g.timestamp_seconds < b  # type: ignore[operator]
               for a, b in TRUTH["amber_led_visible_intervals"])
    assert g.video_id == top.video_id


def test_question_about_something_not_in_the_video_yields_no_grounded_claim(
    ingested: UUID,
) -> None:
    """Frames are still retrieved (nearest captions) but none shows smoke -> refuse."""
    candidates, interps = _run(ingested, "Is there smoke coming out of the rack?")
    assert candidates  # retrieval always returns the nearest frames
    claims = [VisualClaim(text="Smoke is visible", frame_ids=[i.frame_id for i in interps])]
    result = ground_claims(claims, interps)
    assert not result.any_grounded and result.message == NO_FRAME_MESSAGE


def test_vlm_outage_returns_frames_without_interpretation(
    ingested: UUID, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.services.providers.get_vlm_service", lambda: FakeVision(fail=True))
    candidates, interps = _run(ingested, "Is the amber LED visible?")
    assert candidates and len(interps) == 3
    assert all(i.status == "not_interpreted" and i.description is None for i in interps)
    result = ground_claims([VisualClaim(text="amber LED",
                                        frame_ids=[interps[0].frame_id])], interps)
    assert not result.any_grounded  # the frame can be shown, but nothing is claimed
