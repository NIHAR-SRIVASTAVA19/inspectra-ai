"""Token counts reported by a model client for the call being made.

Kept per thread and cleared at the start of every call: clients are shared between requests, so
one attribute would mix users up, and a failed call would report the previous call's tokens."""
import threading
from typing import Any


class TokenUsage:
    def __init__(self) -> None:
        self._local = threading.local()

    def reset(self) -> None:
        self._local.value = None

    def add(self, response: Any) -> None:
        """Add one response; a call that needed several attempts counts all of them."""
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return
        so_far = self.value or {"input": 0, "output": 0}
        self._local.value = {
            "input": so_far["input"] + int(getattr(meta, "prompt_token_count", 0) or 0),
            "output": so_far["output"] + int(getattr(meta, "candidates_token_count", 0) or 0)}

    @property
    def value(self) -> dict[str, int] | None:
        found: dict[str, int] | None = getattr(self._local, "value", None)
        return found
