"""Show what happens to a message before retrieval. No database, API key or running app needed.

    python scripts/check_input.py "Show the fan speed between 10:15 and 10:30"
    python scripts/check_input.py "What is the maximum exhaust temperature?" "and for the inlet?"

Several messages are treated as one conversation, in order.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.telemetry.sensors import mentioned_sensors  # noqa: E402
from app.telemetry.time_window import parse_window  # noqa: E402
from app.workflow.conversation import ChatMessage, resolve_query  # noqa: E402
from app.workflow.nodes_input import intent_node  # noqa: E402
from app.workflow.routing import refers_to_video  # noqa: E402
from ml.inference import IntentClassifier  # noqa: E402
from ml.preprocess import normalize  # noqa: E402


def main(messages: list[str]) -> None:
    classifier = IntentClassifier.load()
    deps = SimpleNamespace(classifier=classifier)
    history: list[ChatMessage] = []
    for message in messages:
        text = " ".join(message.split())
        query = resolve_query(text, history)
        result = intent_node({"user_text": text, "query": query}, deps)  # type: ignore[arg-type]
        intent = result["intent"]
        window = parse_window(text) or parse_window(query)
        top = sorted(intent.probabilities.items(), key=lambda p: -p[1])[:3]
        print(f"\nmessage     : {text}")
        print(f"cleaned     : {normalize(text)}")
        print(f"search query: {query}")
        print("top 3       : " + ", ".join(f"{label} {p:.2f}" for label, p in top))
        print(f"intent      : {intent.label} {intent.confidence:.2f} "
              f"(threshold {intent.threshold}, fallback={intent.is_fallback})")
        print(f"route       : {result['route'].value}")
        print(f"sensors     : {mentioned_sensors(query) or 'all'}")
        print(f"time window : {window or 'none'}    video: {refers_to_video(query)}")
        history.append(ChatMessage(role="user", content=text))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
