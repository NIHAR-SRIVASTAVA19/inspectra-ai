"""One live voice conversation: microphone audio in -> spoken turns -> STT (+SER in parallel)
-> the same chat workflow as text -> TTS audio out. Transport-agnostic: WebRTC only calls
`on_audio`, `pop_playback` and handles `emit`, so the whole logic is testable without a network.

Failure behaviour (assignment FR-4):
  empty audio -> ask to repeat        noisy audio -> ask for clarification (no STT call)
  STT fails   -> say so, suggest typing   SER fails -> continue without a tone hint
  TTS fails   -> text answer still delivered   LLM/retrieval trouble -> the workflow's fallbacks
  user speaks while the assistant talks -> playback pauses (barge-in); real words stop it and are
  answered, while a noise lets it carry on
Every turn with real words gets a spoken reply, in order; failures are spoken too.
Raw audio is processed in memory only; it is never stored or logged."""
import logging
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from app.schemas.chat import ChatResponse
from app.services import metrics, providers
from app.services.chat import ChatError, run_chat_turn
from app.services.ser_service import EmotionRecognizer, EmotionSignal
from app.services.stt_service import SpeechToText, SttError, Transcript, is_invented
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


@dataclass
class Turn:
    audio: np.ndarray
    heard_at: float
    interrupts: bool  # spoken over a reply, which is paused until this turn is understood


@dataclass
class Heard:
    text: str
    signal: EmotionSignal | None
    timings: dict[str, float]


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
        self._lock = threading.RLock()
        self._busy = False  # a turn is being worked on
        self._paused = False  # a reply is on hold: the user spoke over it
        self._interrupting = False  # the turn being spoken now caused that pause
        self._asked_to_repeat = False  # said aloud once, not after every noise
        self._queue: queue.Queue[Turn | None] = queue.Queue()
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

    def _update_state(self) -> None:
        """Derive the state from what is going on, so it cannot get out of step."""
        with self._lock:
            state = ("listening" if self._paused else "speaking" if self._playback
                     else "processing" if self._busy else "listening")
            if state != self.state:
                self.state = state
                self.emit({"type": "state", "value": state})

    # ---- audio in (called by the transport for every microphone packet) ----------------
    def on_audio(self, samples16k: np.ndarray) -> None:
        for ev in self._turns.feed(samples16k):
            if ev.kind == "speech_started":
                self._barge_in()
            elif ev.audio is not None:
                self._queue.put(Turn(ev.audio, time.perf_counter(), self._interrupting))
                self._interrupting = False

    def _barge_in(self) -> None:
        with self._lock:
            if self._paused or not self._playback:
                return
            self._paused = self._interrupting = True
        self.emit({"type": "barge_in"})
        self._update_state()

    def _end_interruption(self, stop: bool) -> None:
        """The words over a reply are known: real ones stop it, a noise lets it carry on."""
        with self._lock:
            self._paused = False
            if stop:
                self._playback.clear()
        self._update_state()

    # ---- audio out (the transport pulls 20 ms chunks) ----------------------------------
    def pop_playback(self) -> np.ndarray | None:
        with self._lock:
            if self._paused or self._turns.talking or not self._playback:
                return None  # never talk over the user
            chunk = self._playback.popleft()
            drained = not self._playback
        if drained:  # last chunk handed out
            self._update_state()
        return chunk

    def playback_pending(self) -> int:
        with self._lock:
            return len(self._playback)

    def clear_playback(self) -> None:
        with self._lock:
            self._playback.clear()
            self._paused = False

    def _enqueue_playback(self, samples: np.ndarray, rate: int) -> None:
        pcm = (resample(samples.astype(np.float32) / 32768.0, rate, OUT_RATE) * 32767.0
               ).astype(np.int16)
        pad = (-pcm.size) % CHUNK
        pcm = np.concatenate([pcm, np.zeros(pad, np.int16)])
        with self._lock:
            self._busy = False  # the reply is ready; what is left is bookkeeping
            self._playback.extend(pcm[i:i + CHUNK] for i in range(0, pcm.size, CHUNK))
            self._update_state()

    # ---- control -----------------------------------------------------------------------
    def configure(self, message: dict[str, Any]) -> None:
        if isinstance(message.get("tts"), bool):
            self.tts_enabled = message["tts"]
            if not self.tts_enabled:
                self.clear_playback()
                self._update_state()

    def close(self) -> None:
        self._queue.put(None)
        self.clear_playback()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ---- turn processing (worker thread) -----------------------------------------------
    def _run(self) -> None:
        while (turn := self._queue.get()) is not None:
            try:
                self._process_turn(turn)
            except Exception:
                log.exception("voice turn crashed")
                self._error("internal_error", MSG_CHAT, speak=True)
            self._busy = False
            self._update_state()

    def _error(self, code: str, message: str, *, speak: bool = False) -> None:
        self.emit({"type": "error", "code": code, "message": message})
        if speak and self.tts_enabled:
            try:
                audio = self._tts.synthesize(message)
            except TtsError as exc:
                log.warning("TTS failed: %s", exc)
                return
            self._enqueue_playback(audio.samples, audio.sample_rate)

    def _ask_to_repeat(self, code: str, message: str) -> None:
        """Aloud the first time only: in a noisy room this would otherwise never stop.
        A noise around a reply needs no comment; the reply goes on."""
        if self.playback_pending():
            self.emit({"type": "noise_ignored"})
            return
        self._error(code, message, speak=not self._asked_to_repeat)
        self._asked_to_repeat = True

    def _process_turn(self, turn: Turn) -> None:
        heard = None
        try:
            heard = self._understand(turn.audio)
        finally:
            if turn.interrupts:
                self._end_interruption(stop=heard is not None)
        if heard is None:
            return
        self._asked_to_repeat = False
        response = self._chat(heard)
        if response is None:
            return
        self.emit({"type": "answer", "text": response.text, "status": response.answer_status,
                   "message_id": str(response.message_id),
                   "conversation_id": str(response.conversation_id),
                   "intent": response.intent.label, "confidence": response.intent.confidence,
                   "finding_id": str(response.finding_id) if response.finding_id else None,
                   "warnings": response.warnings})
        if self.tts_enabled:
            self._speak(response, turn.heard_at)

    def _understand(self, audio: np.ndarray) -> Heard | None:
        """The words and tone of a turn, or None (after telling the user) if there are none."""
        quality = assess_turn(audio, self._min_speech_ms)
        if quality.quality == "empty":  # a click or a cough: shown, not spoken
            self._error("empty_audio", MSG_EMPTY)
            return None
        if quality.quality == "noisy":
            self._ask_to_repeat("noisy_audio", MSG_NOISY)
            return None
        self._busy = True
        self._update_state()

        stt_future = self._pool.submit(self._transcribe, audio)
        ser_future = self._pool.submit(self._emotion, audio) if self._ser else None
        try:
            transcript, stt_ms = stt_future.result()
        except SttError as exc:
            log.warning("STT failed: %s", exc)
            self._error("stt_failed", MSG_STT, speak=True)
            return None
        if is_invented(transcript):
            self._ask_to_repeat("unclear_audio", MSG_UNCLEAR)
            return None
        text = " ".join(s.text for s in transcript.segments)
        self.emit({"type": "transcript", "text": text})

        timings = {"stt": stt_ms}
        signal = None
        if ser_future:
            signal, timings["ser"] = ser_future.result()
        if signal:
            self.emit({"type": "emotion", "label": signal.label,
                       "confidence": signal.confidence, "usable": signal.usable})
        return Heard(text, signal, timings)

    def _transcribe(self, audio: np.ndarray) -> tuple[Transcript, float]:
        start = time.perf_counter()
        wav = to_wav_bytes(audio)
        transcript = self._stt.transcribe_bytes(wav, "turn.wav", "audio/wav")
        return transcript, round((time.perf_counter() - start) * 1000, 2)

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

    def _chat(self, heard: Heard) -> ChatResponse | None:
        signal = heard.signal
        try:
            with self._factory() as db:
                response = run_chat_turn(
                    build_deps(db), self._inspection_id, self._conversation_id, heard.text,
                    "audio",
                    signal.label if signal else None, signal.confidence if signal else None,
                    signal.usable if signal else False, heard.timings)
            return response
        except ChatError:
            self._error("chat_failed", MSG_CHAT, speak=True)
            return None

    def _speak(self, response: ChatResponse, heard_at: float) -> None:
        start = time.perf_counter()
        try:
            audio = self._tts.synthesize(spoken_text(response.text))
        except TtsError as exc:
            log.warning("TTS failed: %s", exc)
            self.emit({"type": "error", "code": "tts_failed", "message": MSG_TTS})
            return
        tts_ms = round((time.perf_counter() - start) * 1000, 2)
        self._enqueue_playback(audio.samples, audio.sample_rate)
        e2e_ms = round((time.perf_counter() - heard_at) * 1000, 2)
        with self._factory() as db:
            metrics.add_step_timings(db, response.message_id,
                                     {"tts": tts_ms, "voice_e2e": e2e_ms})
            db.commit()
        if response.trace_id:
            self._tracer.late_span(response.trace_id, "tts", tts_ms)
            self._tracer.late_span(response.trace_id, "voice_e2e", e2e_ms)
