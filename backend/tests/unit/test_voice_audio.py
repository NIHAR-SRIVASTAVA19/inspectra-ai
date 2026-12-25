import numpy as np
import pytest

from app.services.stt_service import Transcript, TranscriptSegment, is_invented
from app.voice.audio import STT_RATE, resample, rms_db, to_wav_bytes
from app.voice.turn_manager import TurnManager, assess_turn

pytestmark = pytest.mark.unit
RNG = np.random.default_rng(7)


def speech(seconds: float, level_db: float = -20.0) -> np.ndarray:
    """Speech-like burst: modulated tone at the given RMS level."""
    t = np.arange(int(seconds * STT_RATE)) / STT_RATE
    sig = np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    sig = sig / np.sqrt(np.mean(sig**2)) * 10 ** (level_db / 20)
    return sig.astype(np.float32)


def noise(seconds: float, level_db: float = -60.0) -> np.ndarray:
    sig = RNG.standard_normal(int(seconds * STT_RATE))
    return (sig / np.sqrt(np.mean(sig**2)) * 10 ** (level_db / 20)).astype(np.float32)


def test_resample_48k_to_16k_keeps_duration_and_tone_energy() -> None:
    t = np.arange(48_000) / 48_000
    tone = (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    out = resample(tone, 48_000)
    assert out.size == 16_000 and abs(rms_db(out) - rms_db(tone)) < 1.0
    assert resample(tone, 16_000) is not None and resample(np.zeros(0, np.float32), 8000).size == 0
    assert resample(tone[:44_100], 44_100).size == 16_000  # non-integer ratio


def test_wav_bytes_roundtrip() -> None:
    import io  # noqa: PLC0415
    import wave  # noqa: PLC0415

    data = to_wav_bytes(speech(0.5))
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16_000, 1, 8_000)


def test_turn_ends_after_silence_and_contains_the_speech() -> None:
    tm = TurnManager(silence_ms=800)
    stream = np.concatenate([noise(0.5), speech(1.5), noise(1.2)])
    events = []
    for i in range(0, stream.size, 480):  # feed in 30 ms packets like a real stream
        events += tm.feed(stream[i:i + 480])
    kinds = [e.kind for e in events]
    assert kinds == ["speech_started", "turn_ended"]
    audio = events[1].audio
    assert audio is not None and 1.5 <= audio.size / STT_RATE <= 2.6
    assert assess_turn(audio).quality == "ok"


def test_two_turns_and_short_pause_does_not_split() -> None:
    tm = TurnManager(silence_ms=800)
    one = np.concatenate([speech(1.0), noise(0.4), speech(1.0)])  # 0.4 s pause inside a turn
    stream = np.concatenate([noise(0.3), one, noise(1.0), speech(1.0), noise(1.0)])
    events = tm.feed(stream)
    assert [e.kind for e in events].count("turn_ended") == 2


def test_steady_noise_alone_never_starts_a_turn_and_speech_over_it_does() -> None:
    tm = TurnManager()
    assert tm.feed(noise(3.0, -35.0)) == []
    events = tm.feed(np.concatenate([noise(1.5, -35.0) + speech(1.5, -12.0), noise(1.2, -35.0)]))
    assert [e.kind for e in events] == ["speech_started", "turn_ended"]


def test_the_first_word_is_not_clipped_thanks_to_pre_roll() -> None:
    tm = TurnManager(silence_ms=400)
    stream = np.concatenate([noise(0.5), speech(1.0), noise(0.6)])
    audio = next(e.audio for e in tm.feed(stream) if e.audio is not None)
    assert audio is not None and audio.size / STT_RATE >= 1.0 + 0.15  # speech + >=150 ms lead


def test_maximum_turn_length_forces_an_end() -> None:
    tm = TurnManager(max_turn_s=2.0)
    events = tm.feed(speech(5.0))
    assert any(e.kind == "turn_ended" for e in events)


def test_empty_and_noisy_audio_are_detected() -> None:
    assert assess_turn(noise(2.0)).quality == "empty"
    assert assess_turn(np.zeros(0, np.float32)).quality == "empty"
    assert assess_turn(np.concatenate([noise(0.5), speech(0.1), noise(0.5)])).quality == "empty"
    # steady loud background (even with clear speech on top) is judged too noisy
    assert assess_turn(noise(2.0, -35.0) + speech(2.0, -12.0)).quality == "noisy"
    assert assess_turn(noise(2.0, -33.0)).quality == "noisy"  # loud, nothing stands out
    # speech only a little above a quiet background: not trustworthy
    assert assess_turn(noise(2.0, -55.0) + speech(2.0, -42.0)).quality == "noisy"
    assert assess_turn(np.concatenate([noise(0.5), speech(1.5), noise(0.5)])).quality == "ok"


@pytest.mark.parametrize(("text", "score", "invented"), [
    # measured with whisper-large-v3-turbo: a hum, a knock, a cough and a breath...
    ("Thank you.", -0.61, True), ("you", -1.29, True), ("you", -1.19, True), ("Sigh.", -0.66, True),
    (".", -0.84, True), ("", None, True),
    # ...and synthetic speech, some of it quiet or over noise
    ("Thank you.", -0.35, False), ("Yes.", -0.29, False),
    ("What is the procedure when a fan fails?", -0.11, False),
    ("a longer question from a strong accent", -0.7, False), ("Yes.", None, False),
])
def test_words_invented_from_noise_are_recognised(text: str, score: float | None,
                                                  invented: bool) -> None:
    segment = TranscriptSegment(start=0, end=1, text=text, avg_logprob=score)
    assert is_invented(Transcript(segments=[segment])) == invented


def test_a_click_is_not_someone_talking() -> None:
    tm = TurnManager(silence_ms=400)
    events = tm.feed(np.concatenate([noise(0.5), speech(0.06), noise(0.6)]))
    assert [e.kind for e in events] == ["turn_ended"]
