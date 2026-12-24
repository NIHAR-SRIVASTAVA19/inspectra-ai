"""One live voice conversation: microphone audio in -> spoken turns -> STT (+SER in parallel)
-> the same chat workflow as text -> TTS audio out. Transport-agnostic: WebRTC only calls
`on_audio`, `pop_playback` and handles `emit`, so the whole logic is testable without a network.

Failure behaviour (assignment FR-4):
  empty audio -> ask to repeat        noisy audio -> ask for clarification (no STT call)
  STT fails   -> say so, suggest typing   SER fails -> continue without a tone hint
  TTS fails   -> text answer still delivered   LLM/retrieval trouble -> the workflow's fallbacks
  user speaks while the assistant talks -> playback stops (barge-in) and the new turn is handled
Raw audio is processed in memory only; it is never stored or logged."""
import logging
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from app.schemas.chat import ChatResponse
from app.services import metrics, providers
from app.services.chat import ChatError, run_chat_turn
from app.services.ser_service import EmotionRecognizer, EmotionSignal
from app.services.stt_service import SpeechToText, SttError
from app.services.tts_service import TextToSpeech, TtsError
from app.services.workflow_deps import build_deps
from app.voice.audio import resample, to_wav_bytes
from app.voice.turn_manager import TurnManager, assess_turn

log = logging.getLogger(__name__)
OUT_RATE = 48_000  # Opus/WebRTC native rate
CHUNK = OUT_RATE // 50  # 20 ms of output audio
Emit = Callable[[dict[str, Any]], None]

MSG_EMPTY = "I didn't hear anything. Please repeat that."
MSG_NOISY = ("The audio was too noisy for me to understand reliably. Please repeat it "
             "somewhere quieter, or type your question.")
MSG_UNCLEAR = "I couldn't make out any words. Please repeat that, or type your question."
MSG_STT = "I couldn't transcribe that. Please try again, or type your question."
MSG_CHAT = "Something went wrong while answering. Please try again or type your question."
MSG_TTS = "Speech output is unavailable, so the answer is shown as text only."
_CITATION = re.compile(r"\s*\[E\d+\]")


def spoken_text(answer: str) -> str:
    """What gets read aloud: the answer without citation markers like [E1]."""
    return " ".join(_CITATION.sub("", answer).split())


class VoiceSession:
    def __init__(
        self, session_id: str, inspection_id: UUID, conversation_id: UUID,
        session_factory: sessionmaker[Session], emit: Emit, stt: SpeechToText,
        ser: EmotionRecognizer | None, tts: TextToSpeech, *, silence_ms: int = 800,
        min_speech_ms: int = 300, max_turn_s: float = 30.0,
    ) -> None:
        self.session_id = session_id
        self._inspection_id, self._conversation_id = inspection_id, conversation_id
        self._factory, self._emit_raw = session_factory, emit
        self._stt, self._ser, self._tts = stt, ser, tts
        self._turns = TurnManager(silence_ms, min_speech_ms, max_turn_s)
        self._min_speech_ms = min_speech_ms
        self._tracer = providers.get_tracer()
        self.state = "listening"
        self.tts_enabled = True
        self._playback: deque[np.ndarray] = deque()
        self._lock = threading.Lock()
        self._turn_seq = 0  # newest turn heard; older answers are not spoken
        self._queue: queue.Queue[tuple[int, np.ndarray, float] | None] = queue.Queue()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="voice-parallel")
        self._worker = threading.Thread(target=self._run, name=f"voice-{session_id[:6]}",
                                        daemon=True)
        self._worker.start()

    # ---- events -----------------------------------------------------------------------
    def emit(self, event: dict[str, Any]) -> None:
        try:
            self._emit_raw(event)
        except Exception:  # a closed channel must never break turn processing
            log.debug("event dropped: %s", event.get("type"))

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.emit({"type": "state", "value": state})

    # ---- audio in (called by the transport for every microphone packet) ----------------
    def on_audio(self, samples16k: np.ndarray) -> None:
        for ev in self._turns.feed(samples16k):
            if ev.kind == "speech_started":
                if self.state == "speaking":
                    self._barge_in()
            elif ev.audio is not None:
                self._turn_seq += 1
                self._queue.put((self._turn_seq, ev.audio, time.perf_counter()))

    def _barge_in(self) -> None:
        self.clear_playback()
        self.emit({"type": "barge_in"})
        self._set_state("listening")

    # ---- audio out (the transport pulls 20 ms chunks) ----------------------------------
    def pop_playback(self) -> np.ndarray | None:
        with self._lock:
            chunk = self._playback.popleft() if self._playback else None
            drained = chunk is not None and not self._playback
        if drained:  # last chunk handed out
            self._set_state("listening")
        return chunk

    def playback_pending(self) -> int:
        with self._lock:
            return len(self._playback)

    def clear_playback(self) -> None:
        with self._lock:
            self._playback.clear()

    def _enqueue_playback(self, samples: np.ndarray, rate: int, seq: int) -> bool:
        pcm = (resample(samples.astype(np.float32) / 32768.0, rate, OUT_RATE) * 32767.0
               ).astype(np.int16)
        pad = (-pcm.size) % CHUNK
        pcm = np.concatenate([pcm, np.zeros(pad, np.int16)])
        with self._lock:
            if seq != self._turn_seq:  # the user already spoke again: do not talk over them
                return False
            self._playback.extend(pcm[i:i + CHUNK] for i in range(0, pcm.size, CHUNK))
        return True

    # ---- control -----------------------------------------------------------------------
    def configure(self, message: dict[str, Any]) -> None:
        if isinstance(message.get("tts"), bool):
            self.tts_enabled = message["tts"]
            if not self.tts_enabled:
                self.clear_playback()
                self._set_state("listening")

    def close(self) -> None:
        self._queue.put(None)
        self.clear_playback()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ---- turn processing (worker thread) -----------------------------------------------
    def _run(self) -> None:
        while (item := self._queue.get()) is not None:
            seq, audio, heard_at = item
            try:
                self._process_turn(seq, audio, heard_at)
            except Exception:
                log.exception("voice turn crashed")
                self._error("internal_error", MSG_CHAT)
            if self.state == "processing":
                self._set_state("listening")

    def _error(self, code: str, message: str) -> None:
        self.emit({"type": "error", "code": code, "message": message})
        if self.state == "processing":
            self._set_state("listening")

    def _process_turn(self, seq: int, audio: np.ndarray, heard_at: float) -> None:
        quality = assess_turn(audio, self._min_speech_ms)
        if quality.quality == "empty":
            return self._error("empty_audio", MSG_EMPTY)
        if quality.quality == "noisy":
            return self._error("noisy_audio", MSG_NOISY)
        self._set_state("processing")

        stt_future = self._pool.submit(self._transcribe, audio)
        ser_future = self._pool.submit(self._emotion, audio) if self._ser else None
        try:
            text, stt_ms = stt_future.result()
        except SttError as exc:
            log.warning("STT failed: %s", exc)
            return self._error("stt_failed", MSG_STT)
        if not text.strip():
            return self._error("unclear_audio", MSG_UNCLEAR)
        self.emit({"type": "transcript", "text": text})

        signal, ser_ms = ser_future.result() if ser_future else (None, 0.0)
        if signal:
            self.emit({"type": "emotion", "label": signal.label,
                       "confidence": signal.confidence, "usable": signal.usable})

        response = self._chat(text, signal, stt_ms, ser_ms if ser_future else None)
        if response is None:
            return
        self.emit({"type": "answer", "text": response.text, "status": response.answer_status,
                   "message_id": str(response.message_id),
                   "conversation_id": str(response.conversation_id),
                   "intent": response.intent.label, "confidence": response.intent.confidence,
                   "finding_id": str(response.finding_id) if response.finding_id else None,
                   "warnings": response.warnings})
        if self.tts_enabled:
            self._speak(response, seq, heard_at)

    def _transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        start = time.perf_counter()
        wav = to_wav_bytes(audio)
        transcript = self._stt.transcribe_bytes(wav, "turn.wav", "audio/wav")
        text = " ".join(s.text for s in transcript.segments)
        return text, round((time.perf_counter() - start) * 1000, 2)

    def _emotion(self, audio: np.ndarray) -> tuple[EmotionSignal | None, float]:
        """SER failure is never fatal: the turn simply continues without a tone hint."""
        start = time.perf_counter()
        assert self._ser is not None
        try:
            signal = self._ser.analyze(audio)
        except Exception as exc:
            log.warning("SER failed (continuing without it): %s: %s", type(exc).__name__, exc)
            signal = None
        return signal, round((time.perf_counter() - start) * 1000, 2)

    def _chat(self, text: str, signal: EmotionSignal | None, stt_ms: float,
              ser_ms: float | None) -> ChatResponse | None:
        timings = {"stt": stt_ms, **({"ser": ser_ms} if ser_ms is not None else {})}
        try:
            with self._factory() as db:
                response = run_chat_turn(
                    build_deps(db), self._inspection_id, self._conversation_id, text, "audio",
                    signal.label if signal else None, signal.confidence if signal else None,
                    signal.usable if signal else False, timings)
            return response
        except ChatError:
            self._error("chat_failed", MSG_CHAT)
            return None

    def _speak(self, response: ChatResponse, seq: int, heard_at: float) -> None:
        start = time.perf_counter()
        try:
            audio = self._tts.synthesize(spoken_text(response.text))
        except TtsError as exc:
            log.warning("TTS failed: %s", exc)
            self.emit({"type": "error", "code": "tts_failed", "message": MSG_TTS})
            return
        tts_ms = round((time.perf_counter() - start) * 1000, 2)
        self._set_state("speaking")  # before queueing: a very short clip may drain at once
        if not self._enqueue_playback(audio.samples, audio.sample_rate, seq):
            self._set_state("listening")
        e2e_ms = round((time.perf_counter() - heard_at) * 1000, 2)
        with self._factory() as db:
            metrics.add_step_timings(db, response.message_id,
                                     {"tts": tts_ms, "voice_e2e": e2e_ms})
            db.commit()
        if response.trace_id:
            self._tracer.late_span(response.trace_id, "tts", tts_ms)
            self._tracer.late_span(response.trace_id, "voice_e2e", e2e_ms)
