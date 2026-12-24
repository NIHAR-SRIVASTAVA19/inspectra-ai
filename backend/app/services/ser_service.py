"""Speech emotion recognition (SER): a TONE HINT only.

It never touches intent routing, severity, finding validity or any state. Output is shown as
"uncertain" and only passed to the LLM prompt when confidence is high enough (`usable`).
Failures return None and the voice turn continues without a hint."""
import logging
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel

from app.voice.audio import STT_RATE

log = logging.getLogger(__name__)
MIN_SECONDS = 1.0  # shorter clips give unreliable emotion estimates


class EmotionSignal(BaseModel):
    label: str
    confidence: float
    usable: bool  # False -> display as uncertain, do not pass to the prompt


class EmotionRecognizer(Protocol):
    def analyze(self, samples: np.ndarray) -> EmotionSignal | None: ...


class Wav2Vec2Emotion:
    """Dpngtm/wav2vec2-emotion-recognition, CPU, loaded lazily once."""

    def __init__(self, model_dir: str | Path, min_confidence: float) -> None:
        self._dir = Path(model_dir)
        self._min_conf = min_confidence
        self._model: Any = None
        self._extractor: Any = None
        self.load_seconds: float | None = None
        self._lock = threading.Lock()  # two voice sessions must not load the model twice

    def _load(self) -> None:
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            Wav2Vec2FeatureExtractor,
            Wav2Vec2ForSequenceClassification,
        )

        start = time.perf_counter()
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        self._extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(self._dir))
        self._model = Wav2Vec2ForSequenceClassification.from_pretrained(str(self._dir))
        self._model.eval()
        self.load_seconds = round(time.perf_counter() - start, 2)
        log.info("SER model loaded in %.1fs", self.load_seconds)

    def analyze(self, samples: np.ndarray) -> EmotionSignal | None:
        import torch  # noqa: PLC0415

        if samples.size < MIN_SECONDS * STT_RATE:
            return None
        with self._lock:
            if self._model is None:
                self._load()
        assert self._model is not None and self._extractor is not None
        inputs = self._extractor(samples, sampling_rate=STT_RATE, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(self._model(**inputs).logits[0], dim=-1)
        best = int(probs.argmax())
        label = str(self._model.config.id2label[best]).lower()
        confidence = round(float(probs[best]), 4)
        return EmotionSignal(label=label, confidence=confidence,
                             usable=confidence >= self._min_conf)


class FakeEmotion:
    """Test double: returns a fixed signal, or raises to simulate a SER failure."""

    def __init__(self, signal: EmotionSignal | None = None, fail: bool = False) -> None:
        self._signal = signal
        self._fail = fail
        self.calls = 0

    def analyze(self, samples: np.ndarray) -> EmotionSignal | None:
        self.calls += 1
        if self._fail:
            raise RuntimeError("fake SER failure")
        return self._signal
