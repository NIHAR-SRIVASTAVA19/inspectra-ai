import threading
import time


class RateLimiter:
    """Client-side pacing for free-tier request-per-minute limits (0 = disabled)."""

    def __init__(self, rpm: int) -> None:
        self._gap = 60.0 / rpm if rpm > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if not self._gap:
            return
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self._gap
        if delay:
            time.sleep(delay)


_LIMITERS: dict[tuple[str, int], RateLimiter] = {}
_LIMITERS_LOCK = threading.Lock()


def shared_limiter(key: str, rpm: int) -> RateLimiter:
    """One limiter per (model, rpm): the LLM and VLM calls share the same free-tier quota."""
    with _LIMITERS_LOCK:
        return _LIMITERS.setdefault((key, rpm), RateLimiter(rpm))
