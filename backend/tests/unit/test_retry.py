import httpx
import pytest

from app.services.retry import (
    CircuitBreaker,
    CircuitOpenError,
    HttpStatusError,
    RetryPolicy,
    call_with_retry,
    classify,
    parse_retry_after,
)

pytestmark = pytest.mark.unit
POLICY = RetryPolicy(attempts=4, base_delay=2.0, max_delay=10.0, deadline_s=30.0)


class Clock:
    """Fake time: sleeping advances it, so deadline logic is tested without waiting."""

    def __init__(self) -> None:
        self.now, self.sleeps = 0.0, []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class GenaiLikeError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"{code} {message}")
        self.code = code


def flaky(failures: list[Exception], result: str = "ok"):  # type: ignore[no-untyped-def]
    queue = list(failures)

    def fn() -> str:
        if queue:
            raise queue.pop(0)
        return result

    return fn


def test_classification_uses_status_codes_not_text() -> None:
    assert classify(GenaiLikeError(503, "overloaded")).transient
    assert classify(GenaiLikeError(429, "RESOURCE_EXHAUSTED")).transient
    assert not classify(GenaiLikeError(400, "API key not valid")).transient
    assert not classify(GenaiLikeError(401, "unauthorised")).transient
    assert not classify(GenaiLikeError(404, "model not found")).transient
    # a 4xx whose text happens to contain "503" must NOT be retried (old string matching did)
    assert not classify(GenaiLikeError(400, "invalid request id 503-abc")).transient
    assert classify(httpx.ReadTimeout("slow")).transient
    assert classify(ConnectionResetError("reset")).transient
    assert not classify(ValueError("a bug")).transient


def test_daily_quota_is_not_retried() -> None:
    f = classify(GenaiLikeError(429, "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel"))
    assert not f.transient and "daily" in f.reason


def test_retry_after_hints_are_read() -> None:
    assert classify(HttpStatusError(429, "x", retry_after=7)).retry_after == 7
    assert classify(GenaiLikeError(429, "Please retry in 12.5s")).retry_after == 12.5
    assert classify(GenaiLikeError(429, "{'retryDelay': '34s'}")).retry_after == 34
    assert parse_retry_after("3") == 3 and parse_retry_after("soon") is None
    assert parse_retry_after(None) is None


def test_transient_failures_are_retried_with_growing_jittered_waits() -> None:
    clock = Clock()
    fn = flaky([GenaiLikeError(503, "x")] * 3)
    out = call_with_retry(fn, POLICY, sleep=clock.sleep, clock=clock, rand=lambda: 0.5)
    assert out == "ok"
    # equal jitter at rand=0.5: 2*(0.5+0.25)=1.5? -> backoff/2 + 0.5*backoff/2 = 0.75*backoff
    assert clock.sleeps == [1.5, 3.0, 6.0]


def test_jitter_stays_between_half_and_full_backoff() -> None:
    for r, expected in ((0.0, 1.0), (1.0, 2.0)):
        clock = Clock()
        call_with_retry(flaky([GenaiLikeError(503, "x")]), POLICY, sleep=clock.sleep,
                        clock=clock, rand=lambda r=r: r)
        assert clock.sleeps == [expected]


def test_permanent_errors_fail_immediately() -> None:
    clock = Clock()
    fn = flaky([GenaiLikeError(401, "bad key"), GenaiLikeError(401, "bad key")])
    with pytest.raises(GenaiLikeError):
        call_with_retry(fn, POLICY, sleep=clock.sleep, clock=clock)
    assert clock.sleeps == []


def test_server_retry_after_replaces_our_backoff() -> None:
    clock = Clock()
    fn = flaky([HttpStatusError(429, "slow down", retry_after=4)])
    call_with_retry(fn, POLICY, sleep=clock.sleep, clock=clock)
    assert clock.sleeps == [4]


def test_gives_up_at_once_when_the_server_asks_for_longer_than_the_budget() -> None:
    clock = Clock()
    fn = flaky([HttpStatusError(429, "x", retry_after=120)])
    with pytest.raises(HttpStatusError):
        call_with_retry(fn, POLICY, sleep=clock.sleep, clock=clock)
    assert clock.sleeps == []  # did not sleep 120 s only to give up afterwards


def test_attempts_and_deadline_are_both_bounds() -> None:
    clock = Clock()
    with pytest.raises(GenaiLikeError):
        call_with_retry(flaky([GenaiLikeError(503, "x")] * 9), POLICY, sleep=clock.sleep,
                        clock=clock, rand=lambda: 1.0)
    assert len(clock.sleeps) == 3  # 4 attempts = 3 waits
    tight = RetryPolicy(attempts=10, base_delay=2.0, max_delay=10.0, deadline_s=7.0)
    clock = Clock()
    with pytest.raises(GenaiLikeError):
        call_with_retry(flaky([GenaiLikeError(503, "x")] * 20), tight, sleep=clock.sleep,
                        clock=clock, rand=lambda: 1.0)
    assert sum(clock.sleeps) <= 7.0


def test_circuit_breaker_opens_then_recovers() -> None:
    clock = Clock()
    breaker = CircuitBreaker("svc", threshold=2, cooldown_s=30, clock=clock)
    one_shot = RetryPolicy(attempts=1)
    for _ in range(2):  # two calls that fail for transient reasons
        with pytest.raises(GenaiLikeError):
            call_with_retry(flaky([GenaiLikeError(503, "x")]), one_shot, breaker=breaker,
                            sleep=clock.sleep, clock=clock)
    calls = {"n": 0}

    def must_not_run() -> str:
        calls["n"] += 1
        return "ran"

    with pytest.raises(CircuitOpenError, match="not calling it"):
        call_with_retry(must_not_run, one_shot, breaker=breaker, clock=clock)
    assert calls["n"] == 0  # failed fast without touching the service
    clock.now += 31  # cool-down over: one trial call goes through
    assert call_with_retry(must_not_run, one_shot, breaker=breaker, clock=clock) == "ran"
    assert call_with_retry(must_not_run, one_shot, breaker=breaker, clock=clock) == "ran"


def test_failed_trial_call_reopens_the_circuit_and_permanent_errors_do_not_trip_it() -> None:
    clock = Clock()
    breaker = CircuitBreaker("svc", threshold=2, cooldown_s=30, clock=clock)
    one_shot = RetryPolicy(attempts=1)
    for _ in range(5):  # a wrong key is the caller's bug, not an outage
        with pytest.raises(GenaiLikeError):
            call_with_retry(flaky([GenaiLikeError(401, "x")]), one_shot, breaker=breaker,
                            clock=clock)
    for _ in range(2):
        with pytest.raises(GenaiLikeError):
            call_with_retry(flaky([GenaiLikeError(503, "x")]), one_shot, breaker=breaker,
                            clock=clock)
    clock.now += 31
    with pytest.raises(GenaiLikeError):  # the trial fails ...
        call_with_retry(flaky([GenaiLikeError(503, "x")]), one_shot, breaker=breaker, clock=clock)
    with pytest.raises(CircuitOpenError):  # ... so it is open again immediately
        call_with_retry(flaky([]), one_shot, breaker=breaker, clock=clock)


def test_embeddings_are_now_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """Embeddings had no retry at all: one 429 while indexing a PDF failed the whole file."""
    import types as t  # noqa: PLC0415

    from app.services.embedding_service import GeminiEmbeddingService  # noqa: PLC0415

    monkeypatch.setattr("app.services.retry.time.sleep", lambda s: None)
    calls = {"n": 0}

    class Models:
        def embed_content(self, **kw: object) -> object:
            calls["n"] += 1
            if calls["n"] < 3:
                raise GenaiLikeError(429, "RESOURCE_EXHAUSTED")
            return t.SimpleNamespace(embeddings=[t.SimpleNamespace(values=[0.1, 0.2])])

    service = GeminiEmbeddingService.__new__(GeminiEmbeddingService)
    service._client = t.SimpleNamespace(models=Models())  # type: ignore[attr-defined]
    service._model, service._batch, service.name = "gemini-embedding-2", 1, "x"  # type: ignore[attr-defined]
    assert service.embed_documents(["a"]) == [[0.1, 0.2]] and calls["n"] == 3
