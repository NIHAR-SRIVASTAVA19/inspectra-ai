"""Live: real Gemini must cite evidence, quote numbers exactly, and refuse unrelated questions."""
from uuid import uuid4

import pytest

from app.config import get_settings
from app.schemas.provenance import EvidenceItem, EvidenceKind
from app.services.answer_service import generate_answer
from app.services.llm_service import GeminiLLM

pytestmark = pytest.mark.live
EVIDENCE = [
    EvidenceItem(key="E1", kind=EvidenceKind.DOCUMENT_CHUNK, source_id=uuid4(),
                 label="R12 Manual, p.1, 2. Operating limits",
                 text="Maximum exhaust temperature is 38 C. Minimum fan speed is 3000 rpm."),
    EvidenceItem(key="E2", kind=EvidenceKind.TELEMETRY_ANALYSIS, source_id=uuid4(),
                 label="telemetry analysis: fan_speed_rpm",
                 text="fan_speed_rpm (rpm): min 2400, max 6150, mean 4100.5; threshold 3000; "
                      "87 readings exceeded it."),
]


def _llm() -> GeminiLLM:
    s = get_settings()
    if not s.gemini_api_key:
        pytest.skip("GEMINI_API_KEY not set")
    return GeminiLLM(s.gemini_api_key, s.gemini_llm_model, max_rpm=s.llm_max_rpm)


def test_answers_with_valid_citations_and_exact_numbers() -> None:
    r = generate_answer(_llm(), "What is the minimum fan speed and what did we measure?",
                        EVIDENCE)
    assert r.status == "answered", r
    text = " ".join(s.text for s in r.statements)
    assert "3000" in text and "2400" in text
    assert all(set(s.evidence_keys) <= {"E1", "E2"} for s in r.statements)


def test_refuses_question_the_evidence_cannot_answer() -> None:
    r = generate_answer(_llm(), "What is the capital of France?", EVIDENCE)
    assert r.status in {"insufficient_evidence", "invalid_output"}
    assert r.statements == []
