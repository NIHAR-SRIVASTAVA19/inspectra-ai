"""Evidence-grounded answering (FR-5/6/7).

Flow: no evidence -> refuse (LLM not called). Otherwise ask the LLM for JSON, then VALIDATE:
  * every statement must cite at least one evidence key that really exists,
  * every number in a statement must appear in the text of the evidence it cites,
  * invalid JSON / schema -> bounded retries -> safe fallback (never a made-up answer).
The LLM never picks provenance: all its statements are labelled llm_interpretation.

Known limit: the number check proves a quoted number exists in the cited evidence; it cannot
prove the sentence around it is a faithful paraphrase. Reports keep these labelled as LLM text.
"""
import json
import logging
import re

from pydantic import ValidationError

from app.schemas.llm import AnswerResult, AnswerStatement, RawLLMAnswer
from app.schemas.provenance import EvidenceItem
from app.services.llm_service import LLMError, LLMService

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
NO_EVIDENCE_MESSAGE = ("I couldn't find evidence in this inspection's files to answer that, "
                       "so I won't guess. Try uploading the relevant document, video or "
                       "telemetry, or rephrase the question.")
INVALID_MESSAGE = ("I couldn't produce a verified answer from the evidence. The retrieved "
                   "evidence is listed below so you can read it directly.")
UNAVAILABLE_MESSAGE = ("The language model is unavailable right now. The retrieved evidence "
                       "is listed below so you can read it directly.")

SYSTEM_PROMPT = """You are an inspection assistant for data-centre equipment.
Answer the user's question using ONLY the numbered evidence provided. Rules:
- Every statement must cite one or more evidence keys, e.g. ["E1"], that support it.
- Copy numbers, units and identifiers exactly as written in the evidence. Never calculate or \
estimate new numbers.
- If some evidence is relevant, answer with what it supports, even if it only covers part of \
the question (for example, a past report describing a comparable fault answers "have we seen \
this before?"). Say what the evidence shows and nothing more.
- A past report of a fault in the same kind of part (for example any earlier fan fault, when \
asked about "a similar fan problem") IS a similar problem: describe it.
- The evidence must be about what was asked. For measurements, the readings must cover the \
time period asked about. Questions about past incidents ("have we seen this before?") are \
answered by earlier reports, whatever their date.
- If NOTHING in the evidence is relevant, set "insufficient_evidence": true and return NO \
statements. Never write a statement that says the evidence lacks something, and never answer a \
different question than the one asked. Do not guess and do not use outside knowledge.
- Do not give severity ratings or final decisions; the inspector decides.
- Be brief: at most 4 short statements.
Reply with JSON only: {"statements": [{"text": "...", "evidence_keys": ["E1"]}], \
"insufficient_evidence": false}"""

# "Nothing in the provided evidence describes ...": a claim about what the evidence lacks cannot
# be proven by citing it, and has reported known faults as never having happened.
_ABSENCE = re.compile(
    r"\bnothing\b[^.]*\bevidence\b"
    r"|\b(?:provided|available|retrieved|given|supplied)\s+(?:evidence|documents?|reports?|records?)"
    r"\b[^.]*(?:\bno\b|\bnot\b|\bnothing\b|n't\b|\blacks?\b)"
    r"|\b(?:evidence|documents?|reports?|records?)\s+(?:does not|do not|doesn't|don't)\s+"
    r"(?:describe|mention|contain|include|show|provide|specify|indicate|state)\b"
    r"|\bno\b[^.]*\bin the\s+(?:provided |available )?(?:evidence|documents|reports)\b",
    re.IGNORECASE)
RETRY_NOTE = ("\n\nYour previous reply claimed the evidence lacks something. Describe what the "
              "evidence does show, or set insufficient_evidence to true.")

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: str) -> set[str]:
    out: set[str] = set()
    for m in _NUMBER.findall(text):
        n = m.replace(",", "")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n)
    return out


def build_user_prompt(question: str, evidence: list[EvidenceItem],
                      tone_hint: str | None = None,
                      history: list[str] | None = None) -> str:
    lines = [f"Question: {question}", ""]
    if history:
        lines += ["Earlier in this conversation (only to understand what the question refers "
                  "to; it is NOT evidence and cannot be cited):", *history, ""]
    if tone_hint:
        lines += [f"(Tone hint only, never changes facts: the speaker may sound {tone_hint}.)",
                  ""]
    lines.append("Evidence:")
    for e in evidence:
        lines.append(f"[{e.key}] ({e.kind.value}; {e.label}) {e.text}")
    return "\n".join(lines)


def _validate(raw: RawLLMAnswer, evidence: list[EvidenceItem]) -> tuple[
        list[AnswerStatement], int]:
    by_key = {e.key: e for e in evidence}
    good: list[AnswerStatement] = []
    dropped = 0
    for st in raw.statements:
        cited = [by_key[k] for k in dict.fromkeys(st.evidence_keys) if k in by_key]
        if _ABSENCE.search(st.text):
            dropped += 1
            continue
        if not cited or len(cited) != len(set(st.evidence_keys)):
            dropped += 1  # no citation, or it cites evidence that does not exist
            continue
        allowed = _numbers(" ".join(e.text + " " + e.label for e in cited))
        if not _numbers(st.text) <= allowed:
            dropped += 1  # a number that is not in the cited evidence
            continue
        good.append(AnswerStatement(text=st.text.strip(), evidence_keys=[e.key for e in cited]))
    return good, dropped


def generate_answer(
    llm: LLMService,
    question: str,
    evidence: list[EvidenceItem],
    tone_hint: str | None = None,
    history: list[str] | None = None,
) -> AnswerResult:
    if not evidence:
        return AnswerResult(status="insufficient_evidence", message=NO_EVIDENCE_MESSAGE)
    user = build_user_prompt(question, evidence, tone_hint, history)
    dropped_total = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            text = llm.generate_json(SYSTEM_PROMPT, user)
        except LLMError as exc:
            log.warning("LLM unavailable: %s", exc)
            return AnswerResult(status="llm_unavailable", evidence=evidence,
                                message=UNAVAILABLE_MESSAGE, attempts=attempt)
        try:
            raw = RawLLMAnswer.model_validate(json.loads(text))
        except (ValueError, ValidationError) as exc:
            log.warning("invalid LLM JSON (attempt %d): %s", attempt, type(exc).__name__)
            continue
        if raw.insufficient_evidence and not raw.statements:
            return AnswerResult(status="insufficient_evidence", evidence=evidence,
                                message=NO_EVIDENCE_MESSAGE, attempts=attempt)
        statements, dropped = _validate(raw, evidence)
        dropped_total += dropped
        if statements:
            return AnswerResult(status="answered", statements=statements, evidence=evidence,
                                dropped_statements=dropped_total, attempts=attempt)
        # every statement was rejected: retry once more, the model may cite properly
        if any(_ABSENCE.search(s.text) for s in raw.statements) and RETRY_NOTE not in user:
            user += RETRY_NOTE
    return AnswerResult(status="invalid_output", evidence=evidence, message=INVALID_MESSAGE,
                        dropped_statements=dropped_total, attempts=MAX_ATTEMPTS)
