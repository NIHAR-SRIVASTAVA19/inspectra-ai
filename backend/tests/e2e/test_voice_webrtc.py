"""Real WebRTC round trip: an aiortc client (standing in for the browser) talks to the real
FastAPI app served by uvicorn. Spoken question (Piper) goes up as RTP audio; transcript, answer
events and the spoken reply must come back. STT/LLM/TTS are fakes, so no network is needed."""
import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import httpx
import numpy as np
import pytest
import uvicorn
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from fastapi.testclient import TestClient

from app.main import app
from app.services.stt_service import FakeSpeechToText, TranscriptSegment
from app.services.tts_service import FakeTts
from app.voice.audio import float_to_int16, resample
from tests.helpers import EchoLLM

pytestmark = pytest.mark.e2e
VOICE = Path("models/piper/en_US-lessac-medium.onnx")
QUESTION = "What is the model number and location of this rack?"


def question_audio() -> np.ndarray:
    """48 kHz int16: 0.4 s quiet, the spoken question, 1.6 s quiet."""
    if VOICE.exists():
        from piper import PiperVoice  # noqa: PLC0415

        voice = PiperVoice.load(str(VOICE))
        pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(QUESTION))
        speech = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
        speech = resample(speech, voice.config.sample_rate, 48_000)
    else:  # fall back to a synthetic voiced burst
        t = np.arange(48_000 * 2) / 48_000
        speech = (0.3 * np.sin(2 * np.pi * 200 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
                  ).astype(np.float32)
    rng = np.random.default_rng(1)
    quiet = lambda s: (rng.standard_normal(int(48_000 * s)) * 1e-4).astype(np.float32)  # noqa: E731
    return float_to_int16(np.concatenate([quiet(0.4), speech, quiet(1.6)]))


class MicTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, pcm: np.ndarray) -> None:
        super().__init__()
        self._pcm, self._pos, self._t0 = pcm, 0, None

    async def recv(self) -> av.AudioFrame:
        n = 960
        if self._t0 is None:
            self._t0 = time.time()
        wait = self._t0 + self._pos / 48_000 - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        chunk = self._pcm[self._pos:self._pos + n]
        if chunk.size < n:
            chunk = np.pad(chunk, (0, n - chunk.size))
        frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate, frame.pts, frame.time_base = 48_000, self._pos, Fraction(1, 48_000)
        self._pos += n
        return frame


@pytest.fixture()
def server(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    llm = EchoLLM()
    monkeypatch.setattr("app.services.providers.get_llm_service", lambda: llm)
    monkeypatch.setattr("app.services.providers.get_stt_service", lambda: FakeSpeechToText(
        [TranscriptSegment(start=0, end=3, text=QUESTION)]))
    monkeypatch.setattr("app.services.providers.get_emotion_service", lambda: None)
    monkeypatch.setattr("app.services.providers.get_tts_service", lambda: FakeTts())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/api/v1"
    srv.should_exit = True
    thread.join(timeout=10)


def test_browser_style_voice_round_trip(client: TestClient, server: str) -> None:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-012", "name": "Rack R-12", "asset_type": "server_rack",
        "model_number": "RX-900", "location": "Hall A"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})

    async def run() -> tuple[list[dict[str, Any]], int, int]:
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        events: list[dict[str, Any]] = []
        received = {"frames": 0, "loud": 0}
        pc.addTrack(MicTrack(question_audio()))
        channel = pc.createDataChannel("events")
        channel.on("message", lambda m: events.append(json.loads(m)))

        @pc.on("track")
        def on_track(track: MediaStreamTrack) -> None:
            async def drain() -> None:
                try:
                    while True:
                        frame = await track.recv()
                        received["frames"] += 1
                        if np.abs(frame.to_ndarray()).max() > 500:
                            received["loud"] += 1
                except Exception:
                    return
            asyncio.ensure_future(drain())

        await pc.setLocalDescription(await pc.createOffer())
        async with httpx.AsyncClient(timeout=60) as http:
            t0 = time.time()
            r = await http.post(f"{server}/inspections/{iid}/voice/offer", json={
                "sdp": pc.localDescription.sdp, "type": pc.localDescription.type})
            assert time.time() - t0 < 3, "offer/answer should be quick without STUN"
            assert r.status_code == 200, r.text
            body = r.json()
            await pc.setRemoteDescription(RTCSessionDescription(body["sdp"], body["type"]))
            end = time.time() + 40
            while time.time() < end and not any(
                    e["type"] == "state" and e["value"] == "listening"
                    and any(x["type"] == "answer" for x in events) for e in events):
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.5)
            gone = await http.delete(f"{server}/inspections/{iid}/voice/sessions/"
                                     f"{body['session_id']}")
            assert gone.status_code == 204
        await pc.close()
        return events, received["frames"], received["loud"]

    events, frames, loud = asyncio.run(run())
    kinds = [e["type"] for e in events]
    assert "transcript" in kinds and "answer" in kinds, kinds
    assert next(e for e in events if e["type"] == "transcript")["text"] == QUESTION
    answer = next(e for e in events if e["type"] == "answer")
    assert answer["status"] == "answered" and "RX-900" in answer["text"]
    assert [e["value"] for e in events if e["type"] == "state"][:3] == [
        "listening", "processing", "speaking"]
    assert frames > 50 and loud > 5, (frames, loud)  # the spoken answer came back as audio


def test_voice_is_refused_for_a_draft_inspection(client: TestClient, server: str) -> None:
    aid = client.post("/api/v1/assets", json={
        "asset_code": "ASSET-013", "name": "R", "asset_type": "server_rack"}).json()["id"]
    iid = client.post("/api/v1/inspections", json={"asset_id": aid, "title": "t"}).json()["id"]
    r = httpx.post(f"{server}/inspections/{iid}/voice/offer", json={"sdp": "x", "type": "offer"})
    assert r.status_code == 409
