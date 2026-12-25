"""Retries for flaky hosted APIs (Gemini, Groq): the one place that decides what is worth
retrying, how long to wait, and when to stop.

* **Classify, don't guess.** HTTP status first (429 and 5xx are transient; 400/401/403/404 are not,
  so a wrong key or a bad request fails at once instead of burning the whole retry budget).
  Network errors and timeouts are transient. A *daily* quota error is permanent: waiting a few
  seconds cannot fix it.
* **Respect the server.** A `Retry-After` header, or Gemini's "retry in 12s" hint, replaces our own
  backoff; if the server asks for longer than our time budget allows, we stop immediately.
* **Backoff with jitter** (equal jitter: half fixed, half random) so parallel workers do not
  retry in lock-step.
* **A total time budget** (`deadline_s`), not only an attempt count.
* **A circuit breaker per service.** After several calls in a row that failed for transient
  reasons, further calls fail instantly for a cool-down. Without it, a dead service makes every
  one of a video's ~30 frame captions wait out its own full retry budget.
"""
import logging
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import httpx

log = logging.getLogger(__name__)
T = TypeVar("T")

TRANSIENT_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_TRANSIENT_WORDS = ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "timed out",
                    "timeout", "temporarily", "overloaded", "connection reset",
                    "connection aborted")
DAILY_QUOTA = "daily quota exhausted"
_DAILY_QUOTA_WORDS = re.compile(r"per\s*day|PerDay|daily", re.IGNORECASE)
_RETRY_HINTS = (re.compile(r"retry in (\d+(?:\.\d+)?)\s*s", re.IGNORECASE),
                re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE))


class HttpStatusError(Exception):
    """A non-success HTTP answer that callers raise so it can be classified uniformly."""

    def __init__(self, status: int, message: str = "", retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status} {message}".strip())
        self.status = status
        self.retry_after = retry_after


class CircuitOpenError(RuntimeError):
    """The service failed repeatedly just now; calls are refused until the cool-down ends."""


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 5
    base_delay: float = 3.0  # free-tier limits are per minute, so tiny first waits are wasted
    max_delay: float = 30.0
    deadline_s: float = 90.0  # total time we are willing to spend on one call, sleeps included


STANDARD = RetryPolicy()  # LLM, vision, embeddings
FAST = RetryPolicy(attempts=3, base_delay=0.5, max_delay=5.0, deadline_s=20.0)  # speech to text


@dataclass(frozen=True)
class Failure:
    transient: bool
    reason: str
    retry_after: float | None = None


def parse_retry_after(value: str | None) -> float | None:
    """`Retry-After` is seconds (we do not support the HTTP-date form)."""
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def _status_of(exc: BaseException) -> int | None:
    for attr in ("status", "code", "status_code"):  # ours, google-genai, generic
        value = getattr(exc, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def classify(exc: BaseException) -> Failure:
    message = str(exc)
    hint = getattr(exc, "retry_after", None)
    if hint is None:
        for pattern in _RETRY_HINTS:
            if m := pattern.search(message):
                hint = float(m.group(1))
                break
    status = _status_of(exc)
    if status == 429 and _DAILY_QUOTA_WORDS.search(message):
        return Failure(False, DAILY_QUOTA)
    if status is not None:
        if status in TRANSIENT_STATUS:
            return Failure(True, f"HTTP {status}", hint)
        return Failure(False, f"HTTP {status}")
    # by name as well: the Gemini library uses httpx2, whose errors are not httpx's classes
    if isinstance(exc, httpx.TransportError | TimeoutError | ConnectionError) or any(
            c.__name__ == "TransportError" for c in type(exc).__mro__):
        return Failure(True, type(exc).__name__, hint)
    if any(w.lower() in message.lower() for w in _TRANSIENT_WORDS):
        return Failure(True, "transient error", hint)
    return Failure(False, type(exc).__name__)


class CircuitBreaker:
    """Closed -> (N transient failures in a row) -> open for `cooldown_s` -> one trial call."""

    def __init__(self, name: str, threshold: int = 4, cooldown_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.name, self._threshold, self._cooldown = name, threshold, cooldown_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None

    def before_call(self) -> None:
        with self._lock:
            if self._opened_at is None:
                return
            wait = self._opened_at + self._cooldown - self._clock()
            if wait > 0:
                raise CircuitOpenError(
                    f"{self.name} is failing repeatedly; not calling it for another {wait:.0f}s")
            self._opened_at = None  # half-open: let one call through
            self._failures = self._threshold - 1  # a single further failure re-opens it

    def record_success(self) -> None:
        with self._lock:
            self._failures, self._opened_at = 0, None

    def record_transient_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._opened_at = self._clock()
                log.warning("circuit opened for %s after %d failures", self.name, self._failures)


_BREAKERS: dict[str, CircuitBreaker] = {}
_BREAKERS_LOCK = threading.Lock()


def breaker_for(service: str) -> CircuitBreaker:
    with _BREAKERS_LOCK:
        return _BREAKERS.setdefault(service, CircuitBreaker(service))


def call_with_retry(
    fn: Callable[[], T],
    policy: RetryPolicy = STANDARD,
    *,
    service: str = "",
    breaker: CircuitBreaker | None = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    rand: Callable[[], float] = random.random,
) -> T:
    """Run `fn`, retrying transient failures under `policy`. Raises the last original exception
    (so callers keep their own error wrapping), or CircuitOpenError when the breaker is open."""
    breaker = breaker or (breaker_for(service) if service else None)
    if breaker:
        breaker.before_call()
    started = clock()
    for attempt in range(1, policy.attempts + 1):
        try:
            result = fn()
        except Exception as exc:
            failure = classify(exc)
            if not failure.transient:
                raise
            if attempt == policy.attempts:
                if breaker:
                    breaker.record_transient_failure()
                raise
            backoff = min(policy.max_delay, policy.base_delay * 2 ** (attempt - 1))
            delay = failure.retry_after if failure.retry_after is not None else (
                backoff / 2 + rand() * backoff / 2)
            if clock() - started + delay > policy.deadline_s:
                log.info("%s: giving up, next wait of %.1fs exceeds the %.0fs budget (%s)",
                         service or "call", delay, policy.deadline_s, failure.reason)
                if breaker:
                    breaker.record_transient_failure()
                raise
            log.info("%s: %s, retrying in %.1fs (attempt %d/%d)", service or "call",
                     failure.reason, delay, attempt, policy.attempts)
            (sleep or time.sleep)(delay)  # looked up now so tests can patch time.sleep
        else:
            if breaker:
                breaker.record_success()
            return result
    raise RuntimeError("unreachable")
