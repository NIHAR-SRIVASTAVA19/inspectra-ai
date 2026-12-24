"""Typed intent inference. The LLM never replaces or overrides this classifier."""
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import sklearn
from pydantic import BaseModel, Field

from ml.artifact import ModelMismatchError, file_sha256, preprocess_sha256
from ml.build_dataset import OUT_OF_SCOPE
from ml.preprocess import has_words

ARTIFACTS = Path(__file__).parent / "artifacts"
FALLBACK_LABEL = "unknown"


class IntentPrediction(BaseModel):
    label: str                      # predicted intent (top class, even when not acted on)
    confidence: float = Field(ge=0.0, le=1.0)
    is_fallback: bool               # True -> workflow must ask a clarifying question
    threshold: float
    probabilities: dict[str, float]


class IntentClassifier:
    def __init__(self, pipeline: Any, threshold: float) -> None:
        self._pipeline = pipeline
        self.threshold = threshold

    @classmethod
    def load(cls, artifacts: Path = ARTIFACTS) -> "IntentClassifier":
        """Refuses to load a model that does not match its report, code or library. joblib
        files can run code, so the hash is checked before the file is opened."""
        report = json.loads((artifacts / "eval_report.json").read_text(encoding="utf-8"))
        model_path = artifacts / "intent_model.joblib"
        expected = report.get("artifact", {})
        actual = {"model_sha256": file_sha256(model_path),
                  "preprocess_sha256": preprocess_sha256(), "sklearn": sklearn.__version__}
        if stale := [k for k, v in actual.items() if expected.get(k) != v]:
            raise ModelMismatchError(f"intent model is stale ({', '.join(stale)} changed); "
                                     "retrain with: python -m ml.train_intent")
        return cls(joblib.load(model_path), float(report["threshold"]["value"]))

    def predict(self, text: str) -> IntentPrediction:
        if not text or not text.strip():
            return IntentPrediction(label=FALLBACK_LABEL, confidence=0.0, is_fallback=True,
                                    threshold=self.threshold, probabilities={})
        proba = self._pipeline.predict_proba([text])[0]
        classes = [str(c) for c in self._pipeline.classes_]
        best = int(proba.argmax())
        confidence = float(proba[best])
        label = classes[best]
        return IntentPrediction(
            label=label,
            confidence=round(confidence, 4),
            is_fallback=(confidence < self.threshold or label == OUT_OF_SCOPE
                         or not has_words(text)),
            threshold=self.threshold,
            probabilities={c: round(float(p), 4) for c, p in zip(classes, proba, strict=True)},
        )


@lru_cache
def get_classifier() -> IntentClassifier:
    return IntentClassifier.load()
