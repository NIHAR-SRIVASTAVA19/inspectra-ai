"""OCR for scanned PDF pages. Runs locally (RapidOCR on ONNX Runtime): no data leaves the machine,
no API quota, no system install. Behind a small Protocol so tests use a scripted fake."""
import threading
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel


class OcrError(RuntimeError):
    pass


class OcrLine(BaseModel):
    text: str
    confidence: float  # 0..1
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def char_width(self) -> float:
        """Average width of one character: larger type is wider (box heights are padded by the
        detector and do not track font size)."""
        return (self.x1 - self.x0) / max(len(self.text.strip()), 1)


class OcrEngine(Protocol):
    name: str

    def recognize(self, image_png: bytes) -> list[OcrLine]: ...


class RapidOcrEngine:
    """RapidOCR 3.x (PP-OCRv6 small models, about 31 MB, downloaded on first use: run
    `python scripts/download_models.py`). Loaded lazily and shared; calls are serialised because
    the engine is not guaranteed to be thread-safe and pages are processed one at a time."""

    name = "rapidocr-ppocrv6"

    def __init__(self) -> None:
        self._engine: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        try:
            from rapidocr import RapidOCR  # noqa: PLC0415
        except ImportError as exc:
            raise OcrError("rapidocr is not installed (pip install rapidocr)") from exc
        return RapidOCR(params={"Global.log_level": "warning"})

    def recognize(self, image_png: bytes) -> list[OcrLine]:
        import cv2  # noqa: PLC0415

        image = cv2.imdecode(np.frombuffer(image_png, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OcrError("page image could not be decoded")
        with self._lock:
            if self._engine is None:
                self._engine = self._load()
            result = self._engine(image)
        if result.txts is None or result.boxes is None or result.scores is None:
            return []  # nothing readable on the page
        lines: list[OcrLine] = []
        for box, text, conf in zip(result.boxes, result.txts, result.scores, strict=True):
            xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
            lines.append(OcrLine(text=str(text), confidence=float(conf), x0=min(xs), y0=min(ys),
                                 x1=max(xs), y1=max(ys)))
        return lines


class FakeOcr:
    """Scripted result per call, for tests. `fail` simulates an engine crash."""

    name = "fake-ocr"

    def __init__(self, lines: list[OcrLine] | None = None, fail: bool = False) -> None:
        self._lines = lines or []
        self._fail = fail
        self.calls = 0

    def recognize(self, image_png: bytes) -> list[OcrLine]:
        self.calls += 1
        if self._fail:
            raise OcrError("fake OCR failure")
        return list(self._lines)
