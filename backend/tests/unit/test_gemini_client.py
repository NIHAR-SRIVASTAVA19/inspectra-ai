"""Gemini can accept a request and never answer, or drop the connection. The app must not hang."""
import socket
import threading
import time
from collections.abc import Callable, Iterator

import pytest

from app.services import gemini_client as module
from app.services.embedding_service import GeminiEmbeddingService
from app.services.gemini_client import gemini_client
from app.services.llm_service import GeminiLLM
from app.services.retry import classify
from app.services.vlm_service import GeminiVision

pytestmark = pytest.mark.unit


@pytest.fixture
def server() -> Iterator[Callable[[bool], str]]:
    """A local server that accepts connections and then stays silent, or hangs up."""
    sock = socket.create_server(("127.0.0.1", 0))
    held: list[socket.socket] = []

    def start(hang_up: bool) -> str:
        def loop() -> None:
            while True:
                try:
                    conn = sock.accept()[0]
                except OSError:
                    return
                if hang_up:
                    conn.recv(65536)
                    conn.close()
                else:
                    held.append(conn)

        threading.Thread(target=loop, daemon=True).start()
        return f"http://127.0.0.1:{sock.getsockname()[1]}"

    yield start
    sock.close()
    for conn in held:
        conn.close()


def _error(url: str) -> Exception:
    client = gemini_client("test-key", timeout_s=1, base_url=url)
    with pytest.raises(Exception) as caught:  # noqa: PT011 - the type belongs to the library
        client.models.generate_content(model="m", contents="hello")
    return caught.value


def test_a_server_that_never_answers_is_given_up_on_and_retried(
        server: Callable[[bool], str]) -> None:
    started = time.monotonic()
    error = _error(server(False))
    assert time.monotonic() - started < 10
    assert classify(error).transient


def test_a_dropped_connection_is_retried(server: Callable[[bool], str]) -> None:
    assert classify(_error(server(True))).transient


@pytest.mark.parametrize("build", [
    lambda: GeminiLLM("k", "m"), lambda: GeminiVision("k", "m"),
    lambda: GeminiEmbeddingService("k", "m")])
def test_every_gemini_service_has_the_time_limit(build: Callable[[], object]) -> None:
    client = build()._client  # type: ignore[attr-defined]
    assert client._api_client._http_options.timeout == module.TIMEOUT_S * 1000
