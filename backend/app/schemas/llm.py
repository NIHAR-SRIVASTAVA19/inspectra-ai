"""Structured LLM output (TS-1). The LLM never chooses provenance: code assigns it."""
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.provenance import EvidenceItem, Provenance


class RawStatement(BaseModel):
    text: str = Field(min_length=1)
    evidence_keys: list[str] = []


class RawLLMAnswer(BaseModel):
    """Exactly what the LLM must return as JSON."""

    statements: list[RawStatement] = []
    insufficient_evidence: bool = False


class AnswerStatement(BaseModel):
    """A validated statement: every one cites existing evidence and is labelled by code."""

    text: str
    provenance: Provenance = Provenance.LLM_INTERPRETATION
    evidence_keys: list[str]


AnswerStatus = Literal["answered", "insufficient_evidence", "llm_unavailable", "invalid_output"]


class AnswerResult(BaseModel):
    status: AnswerStatus
    statements: list[AnswerStatement] = []
    evidence: list[EvidenceItem] = []  # evidence offered to the LLM (shown to the user as-is)
    message: str | None = None  # user-facing text for every non-"answered" status
    dropped_statements: int = 0  # LLM statements removed by validation
    attempts: int = 0
