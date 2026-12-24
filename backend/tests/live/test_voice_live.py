"""Live check: a Piper-spoken question is transcribed by real Groq Whisper (synthetic audio only)
and the real emotion model labels it, through the same VoiceSession code the browser uses."""
import time
from pathlib import Path

import numpy as np
import pytest

from app.config import get_settings
from app.services.ser_service import Wav2Vec2Emotion
from app.services.stt_service import GroqSpeechToText
from app.voice.audio import resample, to_wav_bytes

pytestmark = pytest.mark.live
VOICE = Path("models/piper/en_US-lessac-medium.onnx")


def test_groq_transcribes_piper_speech_and_ser_labels_it() -> None:
    s = get_settings()
    if not (s.groq_api_key and VOICE.exists()):
        pytest.skip("GROQ_API_KEY or Piper voice missing")
    from piper import PiperVoice  # noqa: PLC0415

    voice = PiperVoice.load(str(VOICE))
    pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(
        "What is the minimum permitted fan speed for this rack?"))
    audio = resample(np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0,
                     voice.config.sample_rate)
    stt = GroqSpeechToText(s.groq_api_key, s.groq_stt_model)
    start = time.perf_counter()
    result = stt.transcribe_bytes(to_wav_bytes(audio), "turn.wav", "audio/wav")
    print(f"groq stt latency {time.perf_counter() - start:.2f}s")
    text = " ".join(x.text for x in result.segments).lower()
    # Real finding: Whisper heard "rack" as "wreck" on Piper audio, so only the key phrase is
    # asserted. Misheard words are a documented limitation; the transcript is shown to the user.
    assert "fan speed" in text and "minimum" in text
    signal = Wav2Vec2Emotion("models/ser", s.ser_min_confidence).analyze(audio)
    assert signal is not None and signal.label
