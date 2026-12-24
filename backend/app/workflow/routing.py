"""Pure routing rules: intent + confidence -> route. The LLM is never consulted here."""
import re

from app.workflow.state import Route
from ml.inference import IntentPrediction

_INTENT_ROUTES: dict[str, Route] = {
    "asset_information": Route.ASSET_INFO,
    "technical_explanation": Route.DOCUMENTS,
    "procedure_lookup": Route.DOCUMENTS,
    "historical_investigation": Route.HISTORY,
    "telemetry_investigation": Route.TELEMETRY,
    "finding_recording": Route.FINDING,
    "report_generation": Route.REPORT,
    "general_conversation": Route.GENERAL,
}


# "don't generate the report yet", "no need to log it": the words of an action, negated.
# The classifier cannot see negation, and these routes write data.
_NEGATED_ACTION = re.compile(
    r"\b(?:don['\u2019]?t|do not|no need to|not ready to|hold off(?: on)?|refrain from)\s+"
    r"(?:(?!forget)[\w']+\s+){0,2}?"
    r"(?:generat|creat|mak|build|writ|log|record|add|note|noting|sav|approv|export|report)"
    r"|^\W*(?:(?:no|please|actually|ok|okay|wait)\W+)*(?:skip|cancel)\b",
    re.IGNORECASE)


def is_negated_action(text: str) -> bool:
    return bool(_NEGATED_ACTION.search(text))


_QUESTION_START = re.compile(
    r"^\W*(?:is|are|was|were|does|do|did|has|have|can|could|why|what|when|where|which|who|how)\b",
    re.IGNORECASE)
_RECORD_COMMAND = re.compile(
    r"(?:^\W*|[.!?;,]\s*|\bplease\s+|\b(?:can|could|would|will) you\s+|\blet'?s\s+)"
    r"(?:record|log|note|add|save|flag|create|raise|register|capture|mark|make)\b",
    re.IGNORECASE)


def is_question_not_command(text: str) -> bool:
    """A question ("Is fan 3 broken?") asks for an answer; only an explicit instruction to
    record may turn a question-shaped message into a finding."""
    asks = text.rstrip().endswith("?") or bool(_QUESTION_START.search(text))
    return asks and not _RECORD_COMMAND.search(text)


def route_for_question(text: str) -> Route:
    """Where to answer a question the classifier mistook for a finding."""
    if is_visual_query(text):
        return Route.HISTORY  # this route also checks the video frames
    return Route.TELEMETRY if mentioned_sensors(text) else Route.DOCUMENTS


def choose_route(intent: IntentPrediction) -> Route:
    if intent.is_fallback:
        return Route.CLARIFY
    return _INTENT_ROUTES.get(intent.label, Route.CLARIFY)


_VISUAL = re.compile(
    r"\b(video|footage|frame|clip|recording|on screen|visible|visibly|see|seen|show me|"
    r"look|looks|appear|appears|led|light|lights|display|cable|cables)\b", re.IGNORECASE)


def is_visual_query(text: str) -> bool:
    """Deterministic check: does the question ask about what the video shows?"""
    return bool(_VISUAL.search(text))


_VIDEO_REFERENCE = re.compile(
    r"\b(video|footage|frames?|clip|camera|visible|visibly|on screen|can you see|do you see)\b",
    re.IGNORECASE)
_APPEARANCE = re.compile(r"\b(led|lights?|display|looks?|appears?|show me)\b", re.IGNORECASE)
_PAST = re.compile(r"\b(before|past|previous|previously|history|last time)\b", re.IGNORECASE)


def refers_to_video(text: str) -> bool:
    """The question names the video itself, so frames are searched on any route."""
    return bool(_VIDEO_REFERENCE.search(text))


def expects_frame(text: str, route: Route) -> bool:
    """The user expects a picture to back the answer, so say so if no frame does."""
    if refers_to_video(text):
        return True
    return route == Route.HISTORY and bool(_APPEARANCE.search(text)) and not _PAST.search(text)


_SENSOR_WORDS: dict[str, tuple[str, ...]] = {
    "fan_speed": ("fan", "rpm", "airflow"),
    "temperature_exhaust": ("exhaust", "temperature", "temp", "hot", "heat", "thermal"),
    "temperature_inlet": ("inlet", "intake", "temperature", "temp", "ambient"),
    "power_draw": ("power", "watt", "load", "draw"),
    "humidity": ("humidity", "moisture", "humid"),
}


def mentioned_sensors(text: str) -> list[str]:
    """Sensors the question talks about; empty means 'no specific sensor' (use them all)."""
    lowered = text.lower()
    return [s for s, words in _SENSOR_WORDS.items() if any(w in lowered for w in words)]
