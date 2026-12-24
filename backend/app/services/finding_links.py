"""Which evidence from the previous answer really belongs to a finding said in chat (FR-8).

Linking everything the previous answer cited puts false support into the report: "fan 3 is
grinding" said after a temperature question must not cite temperature readings. Evidence is
linked only if the inspector points back to the answer ("record that") or the finding is about
the same thing. When in doubt nothing is linked: a missing link is visible, a wrong one is not."""
import re

from app.schemas.provenance import EvidenceKind
from app.telemetry.sensors import measured_sensors

_POINTS_BACK = re.compile(
    r"\b(?:record|log|note|save|add|flag|report|capture)\s+(?:this|that|it|these|those)\b"
    r"(?=\s*(?:$|[.,!?]|as\b|down\b|for\b|please\b|to\b|finding\b|in\b))", re.IGNORECASE)
_WORD = re.compile(r"[a-z]{3,}")
_COMMON = {w[:5] for w in (
    "the and for with that this from has have had was were are is not but into its their there "
    "then than when while which will should would could can may been being also very some any "
    "all one two finding record note log flag save add report inspection inspector rack server "
    "asset unit makes make made shows show showing seen see near side number manual section "
    "page during after before about over under again still please").split()}
MIN_SHARED_WORDS = 2


def _topic(text: str) -> set[str]:
    """Content words, cut to five letters so 'grinding' and 'grinds' match."""
    return {w[:5] for w in _WORD.findall(text.lower())} - _COMMON


def points_back(user_text: str) -> bool:
    return bool(_POINTS_BACK.search(user_text))


def belongs_to(finding_text: str, user_text: str, kind: str, label: str, text: str) -> bool:
    if points_back(user_text):
        return True
    said = f"{finding_text} {user_text}"
    if kind == EvidenceKind.TELEMETRY_ANALYSIS:
        return label.rsplit(":", 1)[-1].strip() in measured_sensors(said)
    return len(_topic(said) & _topic(text)) >= MIN_SHARED_WORDS
