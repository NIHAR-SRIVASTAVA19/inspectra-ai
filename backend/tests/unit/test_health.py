from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.db.session import get_session
from app.main import app

pytestmark = pytest.mark.unit


class StubSession:
    def __init__(self, up: bool) -> None:
        self._up = up

    def execute(self, _: object) -> None:
        if not self._up:
            raise ConnectionError("database down")


@pytest.fixture()
def database() -> Iterator[dict[str, bool]]:
    state = {"up": True}
    app.dependency_overrides[get_session] = lambda: StubSession(state["up"])
    yield state
    app.dependency_overrides.clear()


def test_health_ok(database: dict[str, bool]) -> None:
    client = TestClient(app)
    for path in ("/health", "/api/v1/health"):
        r = client.get(path)
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_health_reports_an_unreachable_database(database: dict[str, bool]) -> None:
    database["up"] = False
    body = TestClient(app).get("/health").json()
    assert body["status"] == "degraded" and body["checks"]["database"] is False
    assert body["checks"]["api"] is True
