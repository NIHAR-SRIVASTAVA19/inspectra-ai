"""The question bar: type, or press the microphone and speak. Both go into one conversation.

Streamlit cannot stream a microphone, so the bar is a small self-contained component. It sends
the audio straight to the API over WebRTC and plays the spoken reply. Everything behind it
(intent, retrieval, answers) is the same path as for typed questions."""
import os
from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

# The BROWSER calls the API, so this must be a URL the browser can reach.
PUBLIC_API = os.environ.get("PUBLIC_API_BASE_URL", "http://localhost:8000/api/v1")

_component = components.declare_component("chat_bar", path=str(Path(__file__).parent))


def ice_servers() -> list[dict[str, object]]:
    """The relay the browser uses (set in Docker). Empty natively: browser and API connect
    directly."""
    url = os.environ.get("TURN_URL", "")
    if not url:
        return []
    return [{"urls": [f"{url}?transport=udp", f"{url}?transport=tcp"],
             "username": os.environ.get("TURN_USERNAME", ""),
             "credential": os.environ.get("TURN_PASSWORD", "")}]


def render(inspection_id: str, conversation_id: str) -> dict[str, Any] | None:
    """The latest thing that happened in the bar, with a unique `id`:
    {"kind": "text", "text"} for a typed question still to be answered, or
    {"kind": "voice", "message_id", "finding_id", "warnings"} for a spoken one, answered already.
    Streamlit returns the same value again on later runs, so handle each `id` once."""
    event: dict[str, Any] | None = _component(
        api=PUBLIC_API, inspection=inspection_id, conversation=conversation_id,
        ice=ice_servers(), key=f"chat_bar_{inspection_id}", default=None)
    return event
