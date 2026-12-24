"""LangGraph wiring: typed state, conditional routing on intent + confidence.

One workflow (not multi-agent): explicit nodes make each step testable, timed and traceable."""
import time
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, StateGraph

from app.observability.tracing import active_turn, now
from app.workflow import nodes_answer, nodes_direct, nodes_evidence, nodes_input
from app.workflow.deps import WorkflowDeps
from app.workflow.state import Route, WorkflowState

Node = Callable[[WorkflowState, WorkflowDeps], WorkflowState]

EVIDENCE_NODES: dict[Route, Node] = {
    Route.ASSET_INFO: nodes_evidence.asset_node,
    Route.DOCUMENTS: nodes_evidence.documents_node,
    Route.HISTORY: nodes_evidence.history_node,
    Route.TELEMETRY: nodes_evidence.telemetry_node,
}
DIRECT_NODES: dict[Route, Node] = {
    Route.CLARIFY: nodes_direct.clarify_node,
    Route.GENERAL: nodes_direct.general_node,
    Route.FINDING: nodes_direct.finding_node,
    Route.REPORT: nodes_direct.report_node,
}


def _trace_metadata(update: WorkflowState) -> dict[str, Any]:
    """Only non-textual facts about a step go to Langfuse: labels, counts, statuses."""
    meta: dict[str, Any] = {}
    if "intent" in update:
        i = update["intent"]
        meta.update(intent=i.label, confidence=i.confidence, is_fallback=i.is_fallback)
    if "route" in update:
        meta["route"] = str(update["route"])
    if "evidence" in update:
        meta["evidence_items"] = len(update["evidence"])
    if "answer_status" in update:
        meta["answer_status"] = update["answer_status"]
    if update.get("warnings"):
        meta["warnings"] = list(update["warnings"])
    return meta


def _timed(name: str, fn: Node, deps: WorkflowDeps) -> Callable[[Any], Any]:
    def run(state: WorkflowState) -> WorkflowState:
        start, started = time.perf_counter(), now()
        turn = active_turn()
        try:
            update = fn(state, deps)
        except Exception as exc:
            if turn:
                turn.step(name, started, now(), error=f"{type(exc).__name__}: {exc}")
            raise
        ms = round((time.perf_counter() - start) * 1000, 2)
        if turn:
            turn.step(name, started, now(), _trace_metadata(update))
        timings = {**state.get("step_timings", {}), name: ms}
        return {**update, "step_timings": timings}

    return run


def build_graph(deps: WorkflowDeps) -> Any:
    g: Any = StateGraph(WorkflowState)  # langgraph's generics reject plain callables

    def add(name: str, fn: Node) -> None:
        g.add_node(name, _timed(name, fn, deps))

    add("input", nodes_input.input_node)
    add("intent", nodes_input.intent_node)
    add("context", nodes_input.context_node)
    for route, fn in {**EVIDENCE_NODES, **DIRECT_NODES}.items():
        add(route.value, fn)
    add("frames", nodes_evidence.frames_node)
    add("generate", nodes_answer.generate_node)
    add("persist", nodes_answer.persist_node)

    g.set_entry_point("input")
    g.add_edge("input", "intent")
    g.add_edge("intent", "context")
    g.add_conditional_edges("context", lambda s: s["route"].value,
                            {r.value: r.value for r in [*EVIDENCE_NODES, *DIRECT_NODES]})
    for route in EVIDENCE_NODES:
        g.add_edge(route.value, "frames")
    for route in DIRECT_NODES:
        g.add_edge(route.value, "persist")
    g.add_edge("frames", "generate")
    g.add_edge("generate", "persist")
    g.add_edge("persist", END)
    return g.compile()

