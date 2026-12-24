"""Browser microphone panel (WebRTC). Streamlit cannot capture audio itself, so a small
self-contained JS component talks straight to the API: it POSTs a WebRTC offer, streams the
microphone, plays the spoken answer and shows transcript / answer / errors live.

Only the connection logic is in JS; everything else (STT, intent, retrieval, answers) is the
same backend path as typed chat. Typed chat stays available underneath at all times."""
import json
import os
from pathlib import Path

import streamlit.components.v1 as components

# The BROWSER calls the API, so this must be a URL the browser can reach.
PUBLIC_API = os.environ.get("PUBLIC_API_BASE_URL", "http://localhost:8000/api/v1")

def ice_servers() -> list[dict[str, object]]:
    """The relay the browser uses (set in Docker). Empty natively: browser and API connect
    directly."""
    url = os.environ.get("TURN_URL", "")
    if not url:
        return []
    return [{"urls": [f"{url}?transport=udp", f"{url}?transport=tcp"],
             "username": os.environ.get("TURN_USERNAME", ""),
             "credential": os.environ.get("TURN_PASSWORD", "")}]


PANEL = Path(__file__).with_name("voice_panel.html").read_text(encoding="utf-8")


def render(inspection_id: str, conversation_id: str | None, height: int = 260) -> None:
    html = (PANEL.replace("__API__", json.dumps(PUBLIC_API))
            .replace("__IID__", json.dumps(inspection_id))
            .replace("__CONV__", json.dumps(conversation_id))
            .replace("__ICE__", json.dumps(ice_servers())))
    components.html(html, height=height)
