"""Real wav2vec2 emotion model smoke test (skipped when models/ser is not downloaded).
Checks it loads, returns a valid label + probability, ignores too-short clips, and records the
numbers quoted in the docs (load time, latency, memory). It does NOT claim accuracy: there is no
labelled emotional speech in this project, so the label is only ever a tone hint."""
import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from app.services.ser_service import Wav2Vec2Emotion
from app.voice.audio import int16_to_float, resample

pytestmark = pytest.mark.integration
MODEL = Path("models/ser/model.safetensors")
CLIP = Path("data/synthetic/video/demo_r12_narration.wav")


@pytest.mark.skipif(not (MODEL.exists() and CLIP.exists()), reason="SER model/clip missing")
def test_real_emotion_model_runs_on_cpu_and_respects_the_duration_floor() -> None:
    with wave.open(str(CLIP)) as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = resample(int16_to_float(pcm), rate)[: 16_000 * 4]
    ser = Wav2Vec2Emotion("models/ser", min_confidence=0.5)
    first = ser.analyze(audio)  # includes the one-off model load
    assert first is not None and 0.0 < first.confidence <= 1.0 and first.label
    assert first.usable == (first.confidence >= 0.5)
    start = time.perf_counter()
    ser.analyze(audio)
    warm_s = time.perf_counter() - start
    assert warm_s < 5.0  # CPU latency for a 4 s clip (about 0.2 s on the dev laptop)
    assert ser.analyze(audio[:8000]) is None  # under 1 s: too short to judge
    assert ser.load_seconds is not None and os.path.getsize(MODEL) > 100_000_000
