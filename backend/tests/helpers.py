"""Shared test doubles."""
import json
import re

from app.services.llm_service import FakeLLM


class EchoLLM(FakeLLM):
    """Deterministic stand-in for Gemini: one statement per evidence item that repeats the
    evidence text verbatim and cites it (a well-behaved model, so pipelines can be tested)."""

    name = "echo-llm"

    def generate_json(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        items = re.findall(r"^\[(E\d+)\] \([^)]*\) (.*)$", user, flags=re.MULTILINE)
        return json.dumps({"statements": [{"text": text, "evidence_keys": [key]}
                                          for key, text in items[:4]],
                           "insufficient_evidence": not items})
