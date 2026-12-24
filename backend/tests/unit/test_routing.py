import pytest

from app.telemetry.sensors import mentioned_sensors
from app.workflow.routing import (
    choose_route,
    expects_frame,
    is_negated_action,
    is_visual_query,
    refers_to_video,
)
from app.workflow.state import Route
from ml.inference import IntentPrediction

pytestmark = pytest.mark.unit


def _pred(label: str, conf: float = 0.9, fallback: bool = False) -> IntentPrediction:
    return IntentPrediction(label=label, confidence=conf, is_fallback=fallback, threshold=0.6,
                            probabilities={label: conf})


@pytest.mark.parametrize(("label", "route"), [
    ("asset_information", Route.ASSET_INFO),
    ("technical_explanation", Route.DOCUMENTS),
    ("procedure_lookup", Route.DOCUMENTS),
    ("historical_investigation", Route.HISTORY),
    ("telemetry_investigation", Route.TELEMETRY),
    ("finding_recording", Route.FINDING),
    ("report_generation", Route.REPORT),
    ("general_conversation", Route.GENERAL),
])
def test_each_intent_has_a_route(label: str, route: Route) -> None:
    assert choose_route(_pred(label)) == route


def test_low_confidence_or_unknown_label_asks_for_clarification() -> None:
    assert choose_route(_pred("procedure_lookup", 0.4, fallback=True)) == Route.CLARIFY
    assert choose_route(_pred("something_new")) == Route.CLARIFY


def test_visual_and_sensor_detection() -> None:
    assert is_visual_query("Is the amber LED visible in the video?")
    assert not is_visual_query("What was the report number of last quarter's inspection?")
    assert mentioned_sensors("did the fan slow down?") == ["fan_speed"]
    assert set(mentioned_sensors("how hot did the temperature get")) == {
        "temperature_exhaust", "temperature_inlet"}
    assert mentioned_sensors("anything unusual?") == []


def test_video_references_search_frames_on_any_route() -> None:
    assert refers_to_video("What should I do about the LED in the video?")
    assert not refers_to_video("What does an amber LED mean?")


def test_a_frame_is_expected_only_when_the_user_asks_about_what_is_shown() -> None:
    assert expects_frame("Is the amber LED on?", Route.HISTORY)
    assert expects_frame("Is it visible?", Route.DOCUMENTS)
    assert not expects_frame("What does an amber LED mean?", Route.DOCUMENTS)
    assert not expects_frame("Have we seen an amber LED before?", Route.HISTORY)


@pytest.mark.parametrize("text", [
    "Don't generate the report yet", "Do not record that as a finding", "no need to log it",
    "Please don't note that down", "Hold off on the report for now", "Cancel the report",
    "dont make the report",
])
def test_negated_action_is_detected(text: str) -> None:
    assert is_negated_action(text)


@pytest.mark.parametrize("text", [
    "Generate the report", "Don't forget to log the dust", "Log that the door doesn't latch",
    "Note that the fans do not spin", "Record that staff don't lock the cabinet",
])
def test_ordinary_action_is_not_treated_as_negated(text: str) -> None:
    assert not is_negated_action(text)
