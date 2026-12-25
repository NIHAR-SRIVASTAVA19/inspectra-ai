"""Voice session logic with fake STT/SER/TTS and the real workflow + Postgres (no network)."""
import time
from collections.abc import Callable
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import Message, WorkflowExecution
from app.db.session import get_session_factory
from app.main import app
from app.repositories import conversations as conv_repo
from app.services.ser_service import EmotionSignal, FakeEmotion
from app.services.stt_service import FakeSpeechToText, SttError, Transcript, TranscriptSegment
from app.services.tts_service import FakeTts
from app.voice.session import CHUNK, VoiceSession, spoken_text
from tests.helpers import EchoLLM
from tests.unit.test_voice_audio import noise, speech

pytestmark = pytest.mark.integration
QUESTION = "What is the model number and location of this rack?"


class Harness:
    def __init__(self, client: TestClient, monkeypatch: pytest.MonkeyPatch, *,
                 stt: Any = None, ser: Any = None, tts: Any = None) -> None:
        self.llm = EchoLLM()
        monkeypatch.setattr("app.services.providers.get_llm_service", lambda: self.llm)
        aid = client.post("/api/v1/assets", json={
            "asset_code": f"ASSET-{uuid4().hex[:6]}", "name": "Rack R-12",
            "asset_type": "server_rack",
            "model_number": "RX-900", "location": "Hall A"}).json()["id"]
        iid = client.post("/api/v1/inspections",
                          json={"asset_id": aid, "title": "t"}).json()["id"]
        client.patch(f"/api/v1/inspections/{iid}", json={"status": "in_progress"})
        self.iid = UUID(iid)
        factory = app.dependency_overrides[get_session_factory]()
        with factory() as db:
            conv = conv_repo.get_or_create_conversation(db, self.iid, None)
            assert conv is not None
            self.conv_id = conv.id
            db.commit()
        self.events: list[dict[str, Any]] = []
        self.stt = stt or FakeSpeechToText([TranscriptSegment(start=0, end=2, text=QUESTION)])
        self.tts = tts or FakeTts()
        self.ser = ser
        self.session = VoiceSession("s1" * 8, self.iid, self.conv_id, factory,
                                    self.events.append, self.stt, self.ser, self.tts,
                                    silence_ms=400)

    def say(self, audio: np.ndarray) -> None:
        stream = np.concatenate([noise(0.3), audio, noise(0.8)])
        for i in range(0, stream.size, 480):
            self.session.on_audio(stream[i:i + 480])

    def wait_for(self, cond: Callable[[], bool], timeout: float = 8.0) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.02)
        raise AssertionError(f"timed out; events={[e['type'] for e in self.events]}")

    def types(self) -> list[str]:
        return [e["type"] for e in self.events]

    def error_codes(self) -> list[str]:
        return [e["code"] for e in self.events if e["type"] == "error"]

    def event(self, kind: str) -> dict[str, Any]:
        return next(e for e in self.events if e["type"] == kind)

    def drain(self) -> int:
        n = 0
        while (chunk := self.session.pop_playback()) is not None:
            assert chunk.size == CHUNK and chunk.dtype == np.int16
            n += 1
        return n


@pytest.fixture()
def make(client: TestClient, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    created: list[Harness] = []

    def build(**kw: Any) -> Harness:
        h = Harness(client, monkeypatch, **kw)
        created.append(h)
        return h

    yield build
    for h in created:
        h.session.close()


def test_spoken_text_drops_citation_markers() -> None:
    assert spoken_text("The model is RX-900. [E1]\nIt is in Hall A. [E2][E3]") == (
        "The model is RX-900. It is in Hall A.")


def test_full_voice_turn_uses_the_same_workflow_and_speaks_the_answer(make) -> None:  # type: ignore[no-untyped-def]
    h = make(ser=FakeEmotion(EmotionSignal(label="calm", confidence=0.9, usable=True)))
    h.say(speech(1.5))
    h.wait_for(lambda: h.session.playback_pending() > 0)
    assert h.event("state") == {"type": "state", "value": "processing"}
    assert h.event("transcript")["text"] == QUESTION
    assert h.event("emotion") == {"type": "emotion", "label": "calm", "confidence": 0.9,
                                  "usable": True}
    ans = h.event("answer")
    assert ans["status"] == "answered" and "RX-900" in ans["text"] and ans["intent"] == (
        "asset_information")
    assert "[E1]" not in h.tts.texts[0] and "RX-900" in h.tts.texts[0]  # spoken without markers
    assert h.session.state == "speaking" and h.drain() > 0
    assert h.session.state == "listening"  # back to listening once playback is drained
    # persisted exactly like a typed turn, but marked as audio with its emotion + timings
    factory = app.dependency_overrides[get_session_factory]()
    with factory() as db:
        user = db.scalars(select(Message).where(Message.role == "user")).one()
        assert (user.input_mode, user.emotion_label, user.content) == ("audio", "calm", QUESTION)
        ex = db.scalars(select(WorkflowExecution)).one()
        assert ex.input_mode == "audio"
        assert {"stt", "ser", "tts", "voice_e2e", "intent"} <= set(ex.step_timings_ms or {})


def test_only_a_usable_emotion_reaches_the_prompt_as_a_tone_hint(make) -> None:  # type: ignore[no-untyped-def]
    loud = make(ser=FakeEmotion(EmotionSignal(label="angry", confidence=0.9, usable=True)))
    loud.say(speech(1.5))
    loud.wait_for(lambda: "answer" in loud.types())
    assert "may sound angry" in loud.llm.calls[0][1]
    weak = make(ser=FakeEmotion(EmotionSignal(label="angry", confidence=0.2, usable=False)))
    weak.say(speech(1.5))
    weak.wait_for(lambda: "answer" in weak.types())
    assert "Tone hint" not in weak.llm.calls[0][1]  # still shown/stored, never used


def test_empty_audio_asks_to_repeat_without_calling_stt(make) -> None:  # type: ignore[no-untyped-def]
    h = make()
    stream = np.concatenate([noise(0.3), speech(0.12), noise(1.0)])  # a click, not speech
    h.session.on_audio(stream)
    h.wait_for(lambda: h.error_codes() == ["empty_audio"])
    assert "repeat" in h.event("error")["message"] and h.session.state == "listening"


def _in_a_room(level_db: float) -> np.ndarray:
    """Clear speech over a steady background."""
    return np.concatenate([noise(0.5, level_db), noise(2.0, level_db) + speech(2.0, -12.0),
                           noise(1.0, level_db)])


def test_noisy_audio_asks_for_clarification_without_calling_stt(make) -> None:  # type: ignore[no-untyped-def]
    h = make()
    h.session.on_audio(_in_a_room(-25.0))
    h.wait_for(lambda: bool(h.error_codes()))
    assert h.error_codes() == ["noisy_audio"] and "transcript" not in h.types()


def test_clear_speech_in_a_moderately_noisy_room_is_answered(make) -> None:  # type: ignore[no-untyped-def]
    h = make()  # refusing this was wrong: speech-to-text reads it without trouble
    h.session.on_audio(_in_a_room(-35.0))
    h.wait_for(lambda: "answer" in h.types())
    assert h.error_codes() == []


def test_stt_failure_is_reported_and_nothing_is_saved(make) -> None:  # type: ignore[no-untyped-def]
    h = make(stt=FakeSpeechToText(error="Groq STT HTTP 503"))
    h.say(speech(1.5))
    h.wait_for(lambda: "stt_failed" in h.error_codes())
    assert "type your question" in h.event("error")["message"]
    factory = app.dependency_overrides[get_session_factory]()
    with factory() as db:
        assert db.scalars(select(Message)).all() == []


def test_audio_with_no_words_is_unclear(make) -> None:  # type: ignore[no-untyped-def]
    h = make(stt=FakeSpeechToText([]))
    h.say(speech(1.5))
    h.wait_for(lambda: "unclear_audio" in h.error_codes())
    assert "answer" not in h.types()


def test_ser_failure_does_not_stop_the_turn(make) -> None:  # type: ignore[no-untyped-def]
    h = make(ser=FakeEmotion(fail=True))
    h.say(speech(1.5))
    h.wait_for(lambda: "answer" in h.types())
    assert "emotion" not in h.types() and h.error_codes() == []


def test_tts_failure_still_delivers_the_text_answer(make) -> None:  # type: ignore[no-untyped-def]
    h = make(tts=FakeTts(fail=True))
    h.say(speech(1.5))
    h.wait_for(lambda: "tts_failed" in h.error_codes())
    assert "answer" in h.types() and h.session.pop_playback() is None
    assert h.session.state == "listening"


def test_tts_can_be_switched_off(make) -> None:  # type: ignore[no-untyped-def]
    h = make()
    h.session.configure({"type": "config", "tts": False})
    h.say(speech(1.5))
    h.wait_for(lambda: "answer" in h.types())
    time.sleep(0.2)
    assert h.tts.texts == [] and h.session.pop_playback() is None


def test_speaking_over_the_assistant_stops_playback_and_handles_the_new_turn(make) -> None:  # type: ignore[no-untyped-def]
    h = make()
    h.say(speech(1.5))
    h.wait_for(lambda: h.session.playback_pending() > 0)
    before = h.session.playback_pending()
    assert h.session.pop_playback() is not None  # the assistant is talking
    h.say(speech(1.5))  # the inspector speaks again, mid-answer
    h.wait_for(lambda: "barge_in" in h.types())
    assert h.session.playback_pending() < before  # the old answer was cut off
    h.wait_for(lambda: h.types().count("answer") == 2)  # the new turn is processed normally
    assert h.types().index("barge_in") < [i for i, t in enumerate(h.types())
                                          if t == "answer"][1]


class ScriptedStt:
    """One transcript per turn: (text, confidence). Noise gets invented words, as in real life."""

    name = "scripted"

    def __init__(self, *turns: tuple[str, float]) -> None:
        self.turns = list(turns)

    def transcribe_bytes(self, data: bytes, filename: str, mime: str) -> Transcript:
        text, score = self.turns.pop(0)
        return Transcript(segments=[TranscriptSegment(start=0, end=1, text=text,
                                                      avg_logprob=score)])


INVENTED = ("Thank you.", -0.61)
ASKED = (QUESTION, -0.05)


def test_noise_after_a_question_does_not_cancel_its_spoken_reply(make) -> None:  # type: ignore[no-untyped-def]
    h = make(stt=ScriptedStt(ASKED, INVENTED))
    h.say(speech(1.5))
    h.say(speech(0.6))  # heard before the answer is ready
    h.wait_for(lambda: "noise_ignored" in h.types())
    assert h.types().count("answer") == 1 and h.types().count("transcript") == 1
    assert h.error_codes() == [] and len(h.tts.texts) == 1  # and nothing is said about the noise
    assert "RX-900" in h.tts.texts[0] and h.drain() > 0


def test_every_question_in_a_row_gets_a_spoken_reply(make) -> None:  # type: ignore[no-untyped-def]
    h = make(stt=ScriptedStt(ASKED, ("Where is this rack located?", -0.1)))
    h.say(speech(1.5))
    h.say(speech(1.5))
    h.wait_for(lambda: len(h.tts.texts) == 2)
    chunks = [min(0.1 + 0.02 * len(t), 3.0) / 0.02 for t in h.tts.texts]  # length of each clip
    # a clip is queued just after its text is recorded, so wait for the audio, not the text
    h.wait_for(lambda: h.session.playback_pending() >= int(sum(chunks)))
    assert "barge_in" not in h.types()
    assert h.drain() >= int(sum(chunks))  # both are played, not only the last one


def test_a_noise_over_the_reply_only_pauses_it(make) -> None:  # type: ignore[no-untyped-def]
    h = make(stt=ScriptedStt(ASKED, INVENTED))
    h.say(speech(1.5))
    h.wait_for(lambda: h.session.playback_pending() > 0)
    left = h.session.playback_pending()
    h.say(speech(0.6))
    assert "barge_in" in h.types()
    h.wait_for(lambda: "noise_ignored" in h.types() and h.session.state == "speaking")
    assert h.drain() == left and h.error_codes() == []


def test_real_words_over_the_reply_stop_it(make) -> None:  # type: ignore[no-untyped-def]
    h = make(stt=ScriptedStt(ASKED, ("Where is this rack located?", -0.1)))
    h.say(speech(1.5))
    h.wait_for(lambda: h.session.playback_pending() > 0)
    old = h.session._playback[0]
    h.say(speech(1.5))
    assert h.session.pop_playback() is None or "answer" in h.types()[-3:]
    h.wait_for(lambda: len(h.tts.texts) == 2 and h.session.playback_pending() > 0)
    assert all(chunk is not old for chunk in h.session._playback)


def test_a_click_does_not_interrupt_the_reply(make) -> None:  # type: ignore[no-untyped-def]
    h = make()
    h.say(speech(1.5))
    h.wait_for(lambda: h.session.playback_pending() > 0)
    h.say(speech(0.06))
    assert "barge_in" not in h.types() and h.session.pop_playback() is not None


def test_a_failed_transcription_is_said_aloud(make) -> None:  # type: ignore[no-untyped-def]
    class Broken(ScriptedStt):
        def transcribe_bytes(self, data: bytes, filename: str, mime: str) -> Transcript:
            raise SttError("down")

    h = make(stt=Broken())
    h.say(speech(1.5))
    h.wait_for(lambda: h.session.playback_pending() > 0)
    assert "couldn't transcribe" in h.tts.texts[0]


def test_asking_to_repeat_is_said_once_until_someone_is_understood(make) -> None:  # type: ignore[no-untyped-def]
    h = make(stt=ScriptedStt(INVENTED, INVENTED, ASKED, INVENTED))
    for done in range(1, 5):
        h.say(speech(0.6))
        h.wait_for(lambda n=done: h.error_codes().count("unclear_audio")
                   + h.types().count("answer") == n and h.session.state != "processing")
        h.drain()
    assert ["make out" in t for t in h.tts.texts] == [True, False, True]
