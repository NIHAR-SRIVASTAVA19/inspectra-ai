"""The one place that opens a Gemini connection, so every call has a time limit."""
from typing import Any

# Gemini sometimes accepts a request and never answers. Without a limit that call, and the
# question or the video waiting for it, hangs for good; with one it fails and is retried.
TIMEOUT_S = 40.0  # slow answers take about 20 s; leaves room for a second try in the 90 s budget


def gemini_client(api_key: str, timeout_s: float = TIMEOUT_S, base_url: str | None = None) -> Any:
    from google import genai  # noqa: PLC0415 - imported lazily, optional at test time
    from google.genai import types  # noqa: PLC0415

    return genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=int(timeout_s * 1000), base_url=base_url))
