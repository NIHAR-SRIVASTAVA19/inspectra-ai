import threading
import time

import pytest

from app.services import providers

pytestmark = pytest.mark.unit


def test_vector_store_is_created_once_even_when_threads_race(
        monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[object] = []

    def slow_create(path: str) -> object:
        time.sleep(0.1)  # a real Chroma folder init takes long enough for threads to overlap
        obj = object()
        created.append(obj)
        return obj

    monkeypatch.setattr(providers, "_vector_store", None)
    monkeypatch.setattr(providers.VectorStore, "persistent", staticmethod(slow_create))
    results: list[object] = []
    threads = [threading.Thread(target=lambda: results.append(providers.get_vector_store()))
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(created) == 1 and len(set(map(id, results))) == 1
