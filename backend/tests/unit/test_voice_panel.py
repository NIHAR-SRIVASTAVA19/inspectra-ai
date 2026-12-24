import pytest
from frontend.voice_panel import ice_servers

pytestmark = pytest.mark.unit


def test_no_relay_natively(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TURN_URL", raising=False)
    assert ice_servers() == []


def test_relay_is_offered_over_udp_and_tcp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TURN_URL", "turn:127.0.0.1:3478")
    monkeypatch.setenv("TURN_USERNAME", "u")
    monkeypatch.setenv("TURN_PASSWORD", "p")
    [server] = ice_servers()
    assert server["urls"] == ["turn:127.0.0.1:3478?transport=udp",
                              "turn:127.0.0.1:3478?transport=tcp"]
    assert (server["username"], server["credential"]) == ("u", "p")
