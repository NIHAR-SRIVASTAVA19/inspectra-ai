import io
import json
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db.models import EvidenceFile, TranscriptChunk, VideoFrame
from app.db.session import get_session
from app.main import app
from app.retrieval.text_retriever import retrieve_documents
from app.services import providers
from app.services.stt_service import FakeSpeechToText, TranscriptSegment
from app.services.vlm_service import FakeVision, VisionError
from app.storage.file_store import FileStore

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")]
VIDEO_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "video"
VIDEO = VIDEO_DIR / "demo_r12.mp4"
TRUTH = json.loads((VIDEO_DIR / "demo_r12_ground_truth.json").read_text(encoding="utf-8"))
NARRATION = [TranscriptSegment(start=n["start"], end=n["end"], text=n["text"])
             for n in TRUTH["narration"]]


def _start(client: TestClient) -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    return str(iid)


def _ingest(client: TestClient, iid: str, data: bytes, name: str = "demo.mp4") -> str:
    eid = client.post(f"/api/v1/inspections/{iid}/evidence",
                      files={"file": (name, io.BytesIO(data), "video/mp4")}).json()["id"]
    client.post(f"/api/v1/evidence/{eid}/process")
    return str(eid)


def _db():  # type: ignore[no-untyped-def]
    return next(app.dependency_overrides[get_session]())


def _status(client: TestClient, iid: str) -> dict[str, object]:
    return dict(client.get(f"/api/v1/inspections/{iid}/evidence").json()[0])


def _counts(eid: str) -> tuple[int, int]:
    db = _db()
    try:
        return (db.scalar(select(func.count()).select_from(TranscriptChunk).where(
                    TranscriptChunk.evidence_id == eid)) or 0,
                db.scalar(select(func.count()).select_from(VideoFrame).where(
                    VideoFrame.evidence_id == eid)) or 0)
    finally:
        db.close()


@pytest.fixture()
def scripted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.providers.get_stt_service",
                        lambda: FakeSpeechToText(NARRATION))


def test_video_is_ingested_with_correct_timestamps(client: TestClient, scripted: None) -> None:
    iid = _start(client)
    eid = _ingest(client, iid, VIDEO.read_bytes())
    ev = _status(client, iid)
    assert ev["processing_status"] == "processed", ev["processing_error"]

    db = _db()
    try:
        frames = list(db.scalars(select(VideoFrame).where(VideoFrame.evidence_id == eid)
                                 .order_by(VideoFrame.timestamp_seconds)))
        chunks = list(db.scalars(select(TranscriptChunk).where(
            TranscriptChunk.evidence_id == eid).order_by(TranscriptChunk.start_time_seconds)))
    finally:
        db.close()
    assert [f.timestamp_seconds for f in frames] == [float(t) for t in range(0, 65, 2)]
    assert all(f.caption for f in frames)
    root = FileStore(providers_root(client))
    for f in frames:  # frame file exists and its name encodes the same timestamp
        assert root.absolute(f.storage_path).exists()
        assert f"frame_{round(f.timestamp_seconds * 1000):08d}.jpg" in f.storage_path
    # transcript chunks keep the narration's original times
    assert chunks[0].start_time_seconds == pytest.approx(0.5)
    assert chunks[-1].end_time_seconds == pytest.approx(TRUTH["narration"][-1]["end"])
    assert all(c.end_time_seconds >= c.start_time_seconds for c in chunks)


def providers_root(client: TestClient) -> str:
    from app.services import evidence as evidence_service  # noqa: PLC0415

    return str(evidence_service.get_store().root)


def test_visual_retrieval_returns_frames_when_amber_led_is_really_visible(
    client: TestClient, scripted: None
) -> None:
    iid = _start(client)
    _ingest(client, iid, VIDEO.read_bytes())
    emb, store = providers.get_embedding_service(), providers.get_vector_store()
    hits = store.query(emb.embed_query("amber status LED visible"), 8,
                       {"source_type": "video_frame"})
    assert hits
    stamps = [h.metadata["timestamp_seconds"] for h in hits]
    amber = [a <= t < b for t in stamps for a, b in [(18.0, 50.0)]]
    assert all(amber), stamps  # every top hit is inside the interval where amber is drawn
    assert all(h.metadata["video_id"] == hits[0].metadata["video_id"] for h in hits)

    text_hits = retrieve_documents("grinding noise from the fan", emb, store,
                                   source_types=["transcript_chunk"], k=2)
    assert text_hits and text_hits[0].start_time is not None
    assert 15.9 <= text_hits[0].start_time <= 30.0  # narration about fan three starts ~16 s


def test_reprocessing_is_idempotent(client: TestClient, scripted: None) -> None:
    iid = _start(client)
    eid = _ingest(client, iid, VIDEO.read_bytes())
    before = _counts(eid)
    vec_before = providers.get_vector_store().count()
    db = _db()
    ids_before = sorted(str(f) for f in db.scalars(select(VideoFrame.id).where(
        VideoFrame.evidence_id == eid)))
    db.get(EvidenceFile, eid).processing_status = "failed"  # type: ignore[union-attr]
    db.commit()
    db.close()
    assert client.post(f"/api/v1/evidence/{eid}/retry").status_code == 202
    assert _counts(eid) == before
    assert providers.get_vector_store().count() == vec_before
    db = _db()
    ids_after = sorted(str(f) for f in db.scalars(select(VideoFrame.id).where(
        VideoFrame.evidence_id == eid)))
    db.close()
    assert ids_after == ids_before


def test_stt_failure_fails_evidence_and_persists_nothing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.services.providers.get_stt_service",
                        lambda: FakeSpeechToText(error="Groq STT HTTP 401: bad key"))
    iid = _start(client)
    eid = _ingest(client, iid, VIDEO.read_bytes())
    ev = _status(client, iid)
    assert ev["processing_status"] == "failed" and "401" in str(ev["processing_error"])
    assert _counts(eid) == (0, 0)
    assert providers.get_vector_store().count() == 0


def test_vision_failure_handling(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.providers.get_stt_service",
                        lambda: FakeSpeechToText(NARRATION))

    class Flaky(FakeVision):
        def __init__(self) -> None:
            super().__init__()
            self.n = 0

        def caption(self, image_jpeg: bytes) -> str:
            self.n += 1
            if self.n % 2 == 0:
                raise VisionError("rate limited")
            return super().caption(image_jpeg)

    monkeypatch.setattr("app.services.providers.get_vlm_service", lambda: Flaky())
    iid = _start(client)
    eid = _ingest(client, iid, VIDEO.read_bytes())
    assert _status(client, iid)["processing_status"] == "processed"  # partial captions are kept
    db = _db()
    caps = [f.caption for f in db.scalars(select(VideoFrame).where(VideoFrame.evidence_id == eid))]
    db.close()
    assert any(c is None for c in caps) and any(c for c in caps)
    # only captioned frames were indexed
    hits = providers.get_vector_store().query(
        providers.get_embedding_service().embed_query("led"), 50, {"source_type": "video_frame"})
    assert len(hits) == sum(1 for c in caps if c)

    monkeypatch.setattr("app.services.providers.get_vlm_service",
                        lambda: FakeVision(fail=True))
    iid2 = _start_second(client)
    _ingest(client, iid2, VIDEO.read_bytes())
    ev = client.get(f"/api/v1/inspections/{iid2}/evidence").json()[0]
    assert ev["processing_status"] == "failed" and "every frame" in ev["processing_error"]


def _start_second(client: TestClient) -> str:
    aid = client.post("/api/v1/assets", json={
        "asset_code": f"ASSET-{uuid.uuid4().hex[:4]}", "name": "Other",
        "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t2"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
    return str(iid)


def test_silent_video_still_yields_frames(
    client: TestClient, tmp_path: Path, scripted: None
) -> None:
    silent = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(VIDEO), "-t", "6", "-an",
                    "-c:v", "libx264", str(silent)], check=True)
    iid = _start(client)
    eid = _ingest(client, iid, silent.read_bytes(), "silent.mp4")
    assert _status(client, iid)["processing_status"] == "processed"
    assert _counts(eid) == (0, 3)  # no audio -> no transcript; frames at 0, 2, 4 s
