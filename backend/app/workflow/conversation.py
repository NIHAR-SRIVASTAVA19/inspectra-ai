"""Conversation context across turns (FR-4, FR-7). Pure and deterministic.

A follow-up ("when did that start?") is completed with the last self-contained question, so
classification and retrieval know what "that" refers to. Earlier turns are context only:
they are never evidence and can never be cited."""
import re

from pydantic import BaseModel

MAX_HISTORY = 6  # messages (three exchanges)
MAX_QUOTED = 300

_FOLLOW_UP = re.compile(
    r"^(and|also|so|then|what about|how about)\b"
    r"|\b(it|its|they|them|those|these|that one|this one|the same)\b"
    r"|\b(did|does|do|was|is|about|of|for|with|after|before) that\b(?! (the|a|an)\b)"
    r"|\bthat (fault|problem|issue|incident|reading|value|time|happen(ed)?)\b"
    r"|\bthat\s*\?$",
    re.IGNORECASE)
_CITATION = re.compile(r"\s*\[E\d+\]")


class ChatMessage(BaseModel):
    role: str  # user | assistant
    content: str


def is_follow_up(text: str) -> bool:
    return bool(_FOLLOW_UP.search(text.strip()))


def resolve_query(text: str, history: list[ChatMessage]) -> str:
    """`text`, prefixed by the question it refers back to when it is a follow-up."""
    if not is_follow_up(text):
        return text
    asked = [m.content for m in history if m.role == "user"]
    for question in reversed(asked):
        if not is_follow_up(question):
            return f"{question} {text}"
    return f"{asked[0]} {text}" if asked else text


def history_lines(history: list[ChatMessage]) -> list[str]:
    """One line per earlier message, without citation keys (they refer to older evidence)."""
    names = {"user": "Inspector", "assistant": "Assistant"}
    return [f"{names.get(m.role, m.role)}: "
            f"{' '.join(_CITATION.sub('', m.content).split())[:MAX_QUOTED]}" for m in history]
