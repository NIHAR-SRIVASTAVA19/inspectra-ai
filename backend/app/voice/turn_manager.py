"""Splits a continuous microphone stream into spoken turns and judges their quality.

Energy-based voice-activity detection (no extra model): a 20 ms frame is "speech" when it is
clearly louder than the running noise floor. A turn ends after `silence_ms` of quiet. Pure
logic on numpy arrays, so it is fully unit-testable with synthetic audio."""
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from app.voice.audio import STT_RATE, rms_db

FRAME_MS = 20
FRAME = STT_RATE * FRAME_MS // 1000
MIN_SPEECH_DB = -45.0  # frames quieter than this are never speech
MARGIN_DB = 10.0  # a frame is speech when it exceeds the noise floor by this much
# Only hopeless audio is refused here: speech-to-text still reads speech 12 dB above a -34 dB
# background correctly, and its own confidence catches what it cannot read.
NOISY_FLOOR_DB = -30.0  # a background louder than this makes recognition unreliable
LOUD_FLOOR_DB = -40.0  # above this, "nothing heard" means drowned out, not silent
MIN_SNR_DB = 12.0  # speech must stand this far above the noise to be trusted
FLOOR_RISE_DB = 0.01  # noise floor creeps up 0.5 dB/s at most, but drops at once
PRE_ROLL_FRAMES = 10  # 200 ms kept before speech starts so the first word is not clipped

TurnQuality = Literal["ok", "empty", "noisy"]


@dataclass
class TurnReport:
    quality: TurnQuality
    duration_s: float
    speech_s: float
    snr_db: float


@dataclass
class VadEvent:
    kind: Literal["speech_started", "turn_ended"]
    audio: np.ndarray | None = None  # the whole turn (16 kHz mono float32) for turn_ended


@dataclass
class TurnManager:
    silence_ms: int = 800
    min_speech_ms: int = 300
    max_turn_s: float = 30.0
    _buffer: list[np.ndarray] = field(default_factory=list)
    _pending: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    _in_speech: bool = False
    _silent_frames: int = 0
    _noise_db: float | None = None
    _recent: list[np.ndarray] = field(default_factory=list)
    _frames_in_turn: int = 0
    _speech_frames: int = 0
    talking: bool = False  # inside a turn with enough speech to be a person, not a click

    def _end_turn(self) -> None:
        """Forget the finished turn but KEEP audio already received for the next one."""
        self._buffer.clear()
        self._recent.clear()
        self._in_speech = False
        self._silent_frames = 0
        self._frames_in_turn = 0
        self._speech_frames = 0
        self.talking = False

    def reset(self) -> None:
        """Drop everything (e.g. the session was restarted)."""
        self._end_turn()
        self._pending = np.zeros(0, np.float32)

    def _is_speech(self, frame: np.ndarray) -> bool:
        """Compare with a fast-down / slow-up noise floor: it follows the quietest recent level,
        so steady background noise never counts as speech and long speech cannot lift it."""
        level = rms_db(frame)
        self._noise_db = level if self._noise_db is None else min(
            level, self._noise_db + FLOOR_RISE_DB)
        return level > max(MIN_SPEECH_DB, self._noise_db + MARGIN_DB)

    def feed(self, samples: np.ndarray) -> list[VadEvent]:
        """Feed any amount of 16 kHz mono float32 audio; returns the events it triggered."""
        events: list[VadEvent] = []
        self._pending = np.concatenate([self._pending, samples.astype(np.float32, copy=False)])
        silence_frames = self.silence_ms // FRAME_MS
        while self._pending.size >= FRAME:
            frame, self._pending = self._pending[:FRAME], self._pending[FRAME:]
            speech = self._is_speech(frame)
            if speech and not self._in_speech:
                self._in_speech = True
                self._silent_frames = 0
                self._buffer.extend(self._recent)  # pre-roll
                self._recent.clear()
            if not self._in_speech:
                self._recent.append(frame)
                del self._recent[:-PRE_ROLL_FRAMES]
            if self._in_speech:
                self._buffer.append(frame)
                self._frames_in_turn += 1
                self._silent_frames = 0 if speech else self._silent_frames + 1
                self._speech_frames += speech
                if not self.talking and self._speech_frames * FRAME_MS >= self.min_speech_ms:
                    self.talking = True
                    events.append(VadEvent("speech_started"))
                too_long = self._frames_in_turn * FRAME_MS / 1000 >= self.max_turn_s
                if self._silent_frames >= silence_frames or too_long:
                    events.append(VadEvent("turn_ended", np.concatenate(self._buffer)))
                    self._end_turn()
        return events

def assess_turn(audio: np.ndarray, min_speech_ms: int = 300) -> TurnReport:
    """Judge a finished turn.
    empty: no real speech. noisy: loud background, or speech barely above it."""
    duration = audio.size / STT_RATE
    n = audio.size // FRAME
    if n == 0:
        return TurnReport("empty", duration, 0.0, 0.0)
    levels = np.array([rms_db(audio[i * FRAME:(i + 1) * FRAME]) for i in range(n)])
    noise = float(np.percentile(levels, 10))
    speech_mask = levels > max(MIN_SPEECH_DB, noise + MARGIN_DB)
    speech_s = float(speech_mask.sum()) * FRAME_MS / 1000
    snr = float(levels[speech_mask].mean() - noise) if speech_mask.any() else 0.0
    if noise > NOISY_FLOOR_DB and duration >= 0.5:
        return TurnReport("noisy", duration, speech_s, snr)
    if speech_s * 1000 < min_speech_ms:
        drowned = noise > LOUD_FLOOR_DB and duration >= 0.5
        return TurnReport("noisy" if drowned else "empty", duration, speech_s, snr)
    if snr < MIN_SNR_DB:
        return TurnReport("noisy", duration, speech_s, snr)
    return TurnReport("ok", duration, speech_s, snr)
