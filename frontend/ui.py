"""Small shared Streamlit helpers: error handling and provenance/status badges."""
from collections.abc import Callable
from functools import partial
from typing import Any, TypeVar

import streamlit as st

from frontend.api_client import ApiError

T = TypeVar("T")

PROVENANCE = {
    "observed": ":blue-badge[Observed]",
    "ml_signal": ":violet-badge[ML signal]",
    "llm_interpretation": ":orange-badge[AI-written - not verified]",
    "human_confirmed": ":green-badge[Inspector-confirmed]",
}
STATUS_COLOR = {
    "draft": "gray", "in_progress": "blue", "findings_review": "orange", "completed": "green",
    "uploaded": "gray", "processing": "blue", "processed": "green", "failed": "red",
    "pending_review": "orange", "confirmed": "green", "edited": "green", "rejected": "red",
    "under_review": "orange", "approved": "green",
}


def call(fn: Callable[[], T]) -> T | None:
    """Run an API call; show a readable error instead of crashing the page."""
    try:
        return fn()
    except ApiError as exc:
        st.error(exc.message)
        return None


def status_badge(status: str) -> str:
    return f":{STATUS_COLOR.get(status, 'gray')}-badge[{status.replace('_', ' ')}]"


def provenance_badge(provenance: str) -> str:
    return PROVENANCE.get(provenance, f":gray-badge[{provenance}]")


def short(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def page_header(title: str, subtitle: str) -> None:
    st.header(title, anchor=False)
    st.caption(subtitle)


STAGES = {"draft": "Draft", "in_progress": "Gather evidence",
          "findings_review": "Review findings", "completed": "Completed"}


def progress_steps(status: str) -> None:
    """Where the inspection is in draft -> in_progress -> findings_review -> completed."""
    order = list(STAGES)
    at = order.index(status) if status in order else 0
    css = ["done" if i < at or status == "completed" else "now" if i == at else ""
           for i in range(len(order))]
    st.html('<div class="steps">' + "".join(
        f'<div class="step {c}">{STAGES[s]}</div>' for s, c in zip(order, css, strict=True))
        + "</div>")


def inspection_row(inspection: dict[str, Any], asset: str, key: str) -> None:
    """One inspection as a card with its status and an Open button."""
    with st.container(border=True, key=f"card_{key}_{inspection['id']}"):
        a, b, c = st.columns([6, 2, 1], vertical_alignment="center")
        # titles are user text: shown as markdown text, never as HTML
        a.markdown(f"**{short(inspection['title'], 70)}**  \n"
                   f":gray[{inspection['inspection_code']} · {asset}]")
        b.markdown(status_badge(inspection["status"]))
        c.button("Open", key=f"{key}_open_{inspection['id']}", on_click=open_inspection,
                 args=(inspection["id"],), width="stretch")


def add_dialog(label: str, name: str, title: str, form: Callable[[], None]) -> None:
    """A button that opens `form` in a pop-up. The open flag keeps it up across reruns until
    the form calls `finish` or the user closes it."""
    flag = f"adding_{name}"
    with st.container(horizontal_alignment="right"):  # flush with the cards below
        if st.button(f":material/add: {label}", key=f"add_{name}", type="primary"):
            st.session_state[flag] = True
    if st.session_state.get(flag):
        st.dialog(title, width="large",
                  on_dismiss=partial(st.session_state.pop, flag, None))(form)()


def finish(name: str, message: str) -> None:
    """Close the pop-up and show `message` on the page."""
    st.session_state.pop(f"adding_{name}", None)
    st.session_state["flash"] = message
    st.rerun()


def open_inspection(inspection_id: str) -> None:
    """Callback: jump to an inspection's workspace."""
    st.session_state["inspection_id"] = inspection_id
    st.session_state["nav"] = "Workspace"


def rows(items: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
    return [{c: i.get(c) for c in columns} for i in items]
