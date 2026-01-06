from langgraph.graph.state import END
from agent_state import AgentState, AgentState
from langgraph.graph import StateGraph

from nodes import answer_node, rag_node, router_node, web_node

def from_router(state: AgentState) -> AgentState:
    """Decides the next route based on the user query and conversation context."""
    return state["route_decision"]

def after_rag(state: AgentState) -> AgentState:
    """After RAG node, route to answer node."""
    return state["route_decision"]

def after_web(state: AgentState) -> AgentState:
    """After web search node, route to answer node."""
    return "answer"

graph = StateGraph(AgentState)

graph.add_node("router", router_node)
graph.add_node("rag_lookup", rag_node)
graph.add_node("web_search", web_node)
graph.add_node("answer", answer_node) 

graph.set_entry_point("router")
graph.add_conditional_edges("router", from_router, {
    "rag": "rag_lookup",
    "answer": "answer",
    "end": END
})

graph.add_conditional_edges("rag_lookup", after_rag, {
    "answer": "answer",
    "web": "web_search"
})

graph.add_edge("web_search", "answer")
graph.add_edge("answer", END)

agent = graph.compile()
