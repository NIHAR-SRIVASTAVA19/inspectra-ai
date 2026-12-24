import json
import shutil
import subprocess
import uuid
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from app.ingestion.transcript_chunking import chunk_transcript
from app.ingestion.video import (
    VideoProcessingError,
    extract_audio,
    extract_frames,
    has_audio_stream,
)
from app.services.stt_service import GroqSpeechToText, SttError, TranscriptSegment

pytestmark = pytest.mark.unit
VIDEO_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "video"
VIDEO = VIDEO_DIR / "demo_r12.mp4"
TRUTH = json.loads((VIDEO_DIR / "demo_r12_ground_truth.json").read_text(encoding="utf-8"))
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _amber_pixels(jpeg: bytes) -> int:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).astype(int)
    r, g, b = TRUTH["amber_rgb"]
    return int((np.abs(img - np.array([b, g, r])).sum(axis=2) < 60).sum())


def _amber_expected(t: float) -> bool:
    return any(a <= t < b for a, b in TRUTH["amber_led_visible_intervals"])


@needs_ffmpeg
def test_frame_timestamps_match_ground_truth_visually() -> None:
    """Independent of any model: amber pixels must appear exactly when the video shows them."""
    frames = extract_frames(VIDEO, interval_s=2.0, max_frames=60)
    assert [f.timestamp_seconds for f in frames] == [float(t) for t in range(0, 65, 2)]
    mismatches = [f.timestamp_seconds for f in frames
                  if (_amber_pixels(f.jpeg) > 400) != _amber_expected(f.timestamp_seconds)]
    assert mismatches == []
    # the LED change is not skipped: the 16 s frame has none, the 18 s frame has it
    by_t = {f.timestamp_seconds: f for f in frames}
    assert _amber_pixels(by_t[16.0].jpeg) < 400 < _amber_pixels(by_t[18.0].jpeg)


@needs_ffmpeg
def test_frame_count_is_capped_by_widening_interval() -> None:
    frames = extract_frames(VIDEO, interval_s=1.0, max_frames=10)
    assert 8 <= len(frames) <= 11
    stamps = [f.timestamp_seconds for f in frames]
    assert stamps == sorted(stamps) and stamps[0] == 0.0


@needs_ffmpeg
def test_audio_extraction_and_silent_video_detection(tmp_path: Path) -> None:
    assert has_audio_stream(VIDEO)
    audio = extract_audio(VIDEO, tmp_path / "a.mp3")
    assert audio.stat().st_size > 10_000
    silent = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(VIDEO), "-t", "4", "-an",
                    "-c:v", "copy", str(silent)], check=True)
    assert not has_audio_stream(silent)


def test_unreadable_video_is_an_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(VideoProcessingError):
        extract_frames(bad, 2.0, 10)


def _seg(a: float, b: float, text: str = "x") -> TranscriptSegment:
    return TranscriptSegment(start=a, end=b, text=text)


def test_transcript_chunking_keeps_original_times_and_is_deterministic() -> None:
    ev = uuid.uuid4()
    segs = [_seg(0, 3, "a"), _seg(3, 6, "b"), _seg(6, 9, "c"), _seg(20, 23, "d"),
            _seg(23, 26, "e")]
    chunks = chunk_transcript(ev, segs)
    assert [(c.start, c.end, c.text) for c in chunks] == [
        (0, 9, "a b c"), (20, 26, "d e")]
    assert [c.id for c in chunks] == [c.id for c in chunk_transcript(ev, segs)]
    assert chunk_transcript(ev, []) == []
    # a long silence splits chunks even when the first one is still short
    gap = chunk_transcript(ev, [_seg(0.5, 6.5, "one"), _seg(16, 21, "two")])
    assert [(c.start, c.end) for c in gap] == [(0.5, 6.5), (16, 21)]
    # out-of-order input is sorted; very long gaps never merge past 30 s
    far = chunk_transcript(ev, [_seg(100, 101, "late"), _seg(0, 1, "early")])
    assert far[0].text.startswith("early")


def _groq(handler, key: str = "k") -> GroqSpeechToText:  # type: ignore[no-untyped-def]
    return GroqSpeechToText(key, "whisper-large-v3-turbo",
                            httpx.Client(transport=httpx.MockTransport(handler)))


def test_groq_request_and_parsing(tmp_path: Path) -> None:
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"123")
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = request.content
        return httpx.Response(200, json={"language": "en", "segments": [
            {"start": 0.0, "end": 2.5, "text": " Hello rack. "},
            {"start": 2.5, "end": 3.0, "text": "   "}]})

    out = _groq(handler).transcribe_file(audio)
    assert seen["auth"] == "Bearer k"
    assert b"verbose_json" in seen["body"] and b"whisper-large-v3-turbo" in seen["body"]  # type: ignore[operator]
    assert [(s.start, s.end, s.text) for s in out.segments] == [(0.0, 2.5, "Hello rack.")]


def test_groq_retries_rate_limit_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.services.retry.time.sleep", lambda s: None)
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"123")
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, json={"segments": []})

    assert _groq(handler).transcribe_file(audio).segments == []
    assert calls["n"] == 3


def test_groq_errors_are_reported_not_hidden(tmp_path: Path) -> None:
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"123")
    with pytest.raises(SttError, match="HTTP 401"):
        _groq(lambda r: httpx.Response(401, text="bad key")).transcribe_file(audio)
    with pytest.raises(SttError, match="GROQ_API_KEY"):
        GroqSpeechToText("", "m")
