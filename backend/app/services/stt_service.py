"""Speech-to-text providers. Groq Whisper returns timestamped segments (needed for FR-2)."""
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel

from app.services.retry import FAST, HttpStatusError, call_with_retry, parse_retry_after

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class SttError(RuntimeError):
    pass


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    segments: list[TranscriptSegment]
    language: str | None = None


class SpeechToText(Protocol):
    name: str

    def transcribe_file(self, path: Path) -> Transcript: ...

    def transcribe_bytes(self, data: bytes, filename: str, mime: str) -> Transcript:
        """In-memory variant for live voice: audio never touches the disk."""
        ...


def _is_silence(segment: dict[str, object]) -> bool:
    """Whisper's own rule for text it made up over silence."""
    no_speech = float(str(segment.get("no_speech_prob", 0.0)))
    logprob = float(str(segment.get("avg_logprob", 0.0)))
    return no_speech > 0.6 and logprob < -1.0


class GroqSpeechToText:
    """Groq-hosted Whisper large-v3-turbo (free tier). Audio leaves the machine, so only
    synthetic recordings may be used (assignment rule); raw audio is never logged."""

    def __init__(self, api_key: str, model: str, client: httpx.Client | None = None) -> None:
        if not api_key:
            raise SttError("GROQ_API_KEY is not set")
        self._key = api_key
        self._model = model
        self._client = client or httpx.Client(timeout=120)
        self.name = f"groq:{model}"

    def _post(self, data: bytes, filename: str, mime: str) -> httpx.Response:
        resp = self._client.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {self._key}"},
            data={"model": self._model, "response_format": "verbose_json",
                  "timestamp_granularities[]": "segment", "temperature": "0"},
            files={"file": (filename, data, mime)},
        )
        if resp.status_code >= 400:  # classified by status: 429/5xx are retried, 4xx are not
            raise HttpStatusError(resp.status_code, resp.text[:200],
                                  parse_retry_after(resp.headers.get("retry-after")))
        return resp

    def transcribe_file(self, path: Path) -> Transcript:
        return self.transcribe_bytes(path.read_bytes(), path.name, "audio/mpeg")

    def transcribe_bytes(self, data: bytes, filename: str, mime: str) -> Transcript:
        try:
            resp = call_with_retry(lambda: self._post(data, filename, mime), FAST,
                                   service="groq")
        except Exception as exc:
            raise SttError(f"Groq STT failed: {type(exc).__name__}: {exc}") from exc
        body = resp.json()
        segments = [TranscriptSegment(start=float(s["start"]), end=float(s["end"]),
                                      text=str(s["text"]).strip())
                    for s in body.get("segments", [])
                    if str(s.get("text", "")).strip() and not _is_silence(s)]
        return Transcript(segments=segments, language=body.get("language"))


class FakeSpeechToText:
    """Returns scripted segments (tests / offline development)."""

    name = "fake:scripted"

    def __init__(self, segments: list[TranscriptSegment] | None = None,
                 error: str | None = None) -> None:
        self._segments = segments or []
        self._error = error

    def transcribe_file(self, path: Path) -> Transcript:
        return self.transcribe_bytes(b"", path.name, "audio/mpeg")

    def transcribe_bytes(self, data: bytes, filename: str, mime: str) -> Transcript:
        if self._error:
            raise SttError(self._error)
        return Transcript(segments=self._segments)
