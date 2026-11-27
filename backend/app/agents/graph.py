from collections.abc import Callable

from backend.app.agents import nodes
from backend.app.agents.llm import OpenRouterClient
from backend.app.schemas.agent import WorkflowStateSchema

Node = Callable[[WorkflowStateSchema, OpenRouterClient | None], WorkflowStateSchema]

NODE_ORDER: tuple[tuple[str, Node], ...] = (
    ("orchestrator", nodes.orchestrator),
    ("data_quality", nodes.data_quality_agent),
    ("research", nodes.research_agent),
    ("model_analyst", nodes.model_analyst_agent),
    ("risk", nodes.risk_agent),
    ("decision_support", nodes.decision_support_agent),
    ("reviewer", nodes.reviewer_agent),
)

try:
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    END = None
    StateGraph = None
    LANGGRAPH_AVAILABLE = False


def execute_graph(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    if LANGGRAPH_AVAILABLE:
        return _execute_langgraph(state, llm)
    for _name, node in NODE_ORDER:
        state = node(state, llm)
    return state


def _execute_langgraph(
    state: WorkflowStateSchema, llm: OpenRouterClient | None = None
) -> WorkflowStateSchema:
    builder = StateGraph(dict)
    for name, node in NODE_ORDER:
        builder.add_node(name, _wrap(node, llm))
    previous: str | None = None
    for name, _node in NODE_ORDER:
        if previous is None:
            builder.set_entry_point(name)
        else:
            builder.add_edge(previous, name)
        previous = name
    if previous is not None:
        builder.add_edge(previous, END)
    graph = builder.compile()
    return WorkflowStateSchema.model_validate(graph.invoke(state.model_dump(mode="json")))


def _wrap(
    node: Node, llm: OpenRouterClient | None
) -> Callable[[dict[str, object]], dict[str, object]]:
    def run(state: dict[str, object]) -> dict[str, object]:
        return node(WorkflowStateSchema.model_validate(state), llm).model_dump(mode="json")

    return run
