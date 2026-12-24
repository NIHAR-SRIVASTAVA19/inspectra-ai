"""Text-to-speech. Piper runs locally (free, offline). Failure is non-fatal: the answer text is
always delivered, speech is a bonus."""
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict


class TtsError(RuntimeError):
    pass


class TtsAudio(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    samples: np.ndarray  # int16 mono
    sample_rate: int


class TextToSpeech(Protocol):
    def synthesize(self, text: str) -> TtsAudio: ...


class PiperTts:
    def __init__(self, model_path: str | Path) -> None:
        self._path = Path(model_path)
        self._voice: Any = None
        self._lock = threading.Lock()  # one synthesis at a time on the shared voice

    def _load(self) -> None:
        if not self._path.exists():
            raise TtsError(f"Piper voice not found at {self._path} "
                           "(run scripts/download_models.py)")
        from piper import PiperVoice  # noqa: PLC0415

        self._voice = PiperVoice.load(str(self._path))

    def synthesize(self, text: str) -> TtsAudio:
        with self._lock:
            try:
                if self._voice is None:
                    self._load()
                assert self._voice is not None
                pcm = b"".join(c.audio_int16_bytes for c in self._voice.synthesize(text))
                rate = self._voice.config.sample_rate
            except TtsError:
                raise
            except Exception as exc:
                raise TtsError(f"Piper failed: {type(exc).__name__}: {exc}") from exc
        if not pcm:
            raise TtsError("Piper produced no audio")
        return TtsAudio(samples=np.frombuffer(pcm, dtype=np.int16), sample_rate=rate)


class FakeTts:
    """A short tone whose length follows the text (tests / offline dev)."""

    def __init__(self, fail: bool = False, rate: int = 22050) -> None:
        self._fail = fail
        self._rate = rate
        self.texts: list[str] = []

    def synthesize(self, text: str) -> TtsAudio:
        self.texts.append(text)
        if self._fail:
            raise TtsError("fake TTS failure")
        seconds = min(0.1 + 0.02 * len(text), 3.0)
        t = np.arange(int(seconds * self._rate)) / self._rate
        tone = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        return TtsAudio(samples=tone, sample_rate=self._rate)
