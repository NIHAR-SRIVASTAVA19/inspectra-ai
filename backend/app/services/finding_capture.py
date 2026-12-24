"""Turns what the inspector said in chat into a PENDING finding suggestion.

The LLM only tidies the inspector's own words into a title + description. It may not add facts:
every number it writes must appear in the inspector's message, otherwise (or if the LLM is down
or returns bad JSON) the inspector's words are saved verbatim. Either way the finding is
pending_review and never confirmed automatically."""
import json
import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from app.services.llm_service import LLMError, LLMService
from app.services.number_check import unsupported_numbers

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 2

SYSTEM_PROMPT = """You help an inspector record a finding. Rewrite ONLY what the inspector said \
into a short title (max 80 characters) and a one or two sentence description.
- Do not add causes, severity, recommendations or any fact the inspector did not state.
- Copy numbers, units and identifiers exactly.
Reply with JSON only: {"title": "...", "description": "..."}"""


class _Extracted(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)


@dataclass(frozen=True)
class FindingDraft:
    title: str
    description: str
    generated_by: str  # "ai" when the LLM rewrote it, "inspector" when saved verbatim
    provenance: str  # llm_interpretation | observed (the inspector's own words)


def _verbatim(text: str) -> FindingDraft:
    cleaned = " ".join(text.split())
    title = cleaned if len(cleaned) <= 80 else cleaned[:77].rstrip() + "..."
    return FindingDraft(title, cleaned, "inspector", "observed")


def draft_finding(llm: LLMService, user_text: str) -> FindingDraft:
    for _ in range(MAX_ATTEMPTS):
        try:
            raw = llm.generate_json(SYSTEM_PROMPT, f"Inspector said: {user_text}")
        except LLMError as exc:
            log.warning("finding capture without LLM: %s", exc)
            return _verbatim(user_text)
        try:
            out = _Extracted.model_validate(json.loads(raw))
        except (ValueError, ValidationError):
            continue
        if not unsupported_numbers(f"{out.title}. {out.description}", user_text):
            return FindingDraft(out.title.strip(), out.description.strip(), "ai",
                                "llm_interpretation")
        log.warning("finding capture rejected: LLM introduced a number")
    return _verbatim(user_text)
