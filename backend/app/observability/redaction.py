"""Privacy filter applied at the single point where data leaves for Langfuse (TS-6).

Removes e-mail addresses, phone-like numbers and the configured personal names (the inspector).
It cannot find arbitrary names someone happens to say, so traces also carry lengths and IDs
instead of full evidence, answers or audio (see tracing.py). Raw audio is never passed here."""
import re
from typing import Any

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_DATE_START = re.compile(r"\d{4}-\d{2}-\d{2}(?!\d)")  # a timestamp, not a phone number
MAX_TEXT = 200  # characters of any free text that may be traced


class Redactor:
    def __init__(self, names: list[str] | None = None) -> None:
        # whole names and each name part of 3+ letters ("Nihar Srivastava" -> both words)
        parts: set[str] = set()
        for name in names or []:
            name = name.strip()
            if not name:
                continue
            parts.add(name)
            parts.update(p for p in re.split(r"\W+", name) if len(p) >= 3)
        ordered = sorted(parts, key=len, reverse=True)
        self._names = (re.compile(r"\b(?:" + "|".join(re.escape(p) for p in ordered) + r")\b",
                                  re.IGNORECASE) if ordered else None)

    def text(self, value: str, limit: int | None = MAX_TEXT) -> str:
        out = _EMAIL.sub("[email]", value)
        out = _PHONE.sub(
            lambda m: m.group() if _DATE_START.match(m.group()) else "[phone]", out)
        if self._names:
            out = self._names.sub("[name]", out)
        if limit is not None and len(out) > limit:
            out = out[:limit] + "…"
        return out

    def payload(self, value: Any) -> Any:
        """Redact every string inside nested dicts/lists/tuples."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {str(k): self.payload(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [self.payload(v) for v in value]
        return value
