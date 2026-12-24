"""Live tests against the real free-tier APIs (synthetic demo video only). Run: pytest -m live"""
import json
import tempfile
from pathlib import Path

import pytest

from app.config import get_settings
from app.ingestion.video import extract_audio, extract_frames
from app.services.stt_service import GroqSpeechToText
from app.services.vlm_service import GeminiVision

pytestmark = pytest.mark.live
VIDEO_DIR = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "video"
VIDEO = VIDEO_DIR / "demo_r12.mp4"
TRUTH = json.loads((VIDEO_DIR / "demo_r12_ground_truth.json").read_text(encoding="utf-8"))


def test_groq_transcribes_demo_narration_with_plausible_timestamps() -> None:
    s = get_settings()
    if not s.groq_api_key:
        pytest.skip("GROQ_API_KEY not set")
    with tempfile.TemporaryDirectory() as tmp:
        audio = extract_audio(VIDEO, Path(tmp) / "a.mp3")
        out = GroqSpeechToText(s.groq_api_key, s.groq_stt_model).transcribe_file(audio)
    text = " ".join(seg.text for seg in out.segments).lower()
    assert "fan" in text and "amber" in text
    first_fan = next(seg for seg in out.segments if "fan" in seg.text.lower())
    # narration about the fan tray starts at 16 s in the ground truth (allow STT tolerance)
    assert 12.0 <= first_fan.start <= 30.0


def test_gemini_caption_mentions_amber_led_only_when_frame_shows_it() -> None:
    s = get_settings()
    if not s.gemini_api_key:
        pytest.skip("GEMINI_API_KEY not set")
    vision = GeminiVision(s.gemini_api_key, s.gemini_llm_model)
    frames = {f.timestamp_seconds: f for f in extract_frames(VIDEO, 2.0, 60)}
    with_amber = vision.caption(frames[24.0].jpeg).lower()
    without = vision.caption(frames[4.0].jpeg).lower()
    assert "amber" in with_amber or "orange" in with_amber
    assert "amber" not in without and "orange" not in without
