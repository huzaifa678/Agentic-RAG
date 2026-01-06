from agent_state import RagJudge, router_llm, judge_llm, answer_llm, AgentState, RouteDecision
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from tools import search_by_rag, web_search

def router_node(state: AgentState) -> AgentState:
    """Decides the next route for the agent based on the conversation so far."""
    
    system_prompt = (
        "You are an agent that routes the conversation based on the user query"
        "Use the following rules to decide the next route:\n"
        "1. If the query is a general question or request that doesn't require specific data, route to 'answer'.\n"
        "2. If the query requires specific lookup from the knowledge base, route to 'rag'.\n"
        "3. If the query can be answered without needing specific data whether external or internal, route to 'end'.\n"
    )

    history = state.get("messages", [])
    message = [SystemMessage(content=system_prompt)] + history

    response: RouteDecision = router_llm.invoke(message)
    state["route_decision"] = response.route
    if response.reply:
        state["final_answer"] = response.reply
    
    return state

def rag_node(state: AgentState) -> AgentState:
    """Decides whether to use RAG for the next response."""
    
    system_prompt = (
        "You are an agent that judges whether to use Retrieval-Augmented Generation (RAG) "
        "based on the user query and conversation context.\n"
        "Use the following criteria to make your decision:\n"
        "1. If the query requires specific information that is not commonly known, use RAG.\n"
        "2. If the query can be answered with general knowledge or does not require specific data, do not use RAG.\n"
        "3. Consider the context of the conversation and previous messages when making your decision.\n"
    )

    history = state.get("messages", [])
    message = [SystemMessage(content=system_prompt)] + history
    
    query = ""
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            query = m.content
            break

    verdict: RagJudge= judge_llm.invoke(messages=message)
    state["rag_judge"] = verdict.use_rag
    
    if verdict.use_rag:
        docs = search_by_rag.invoke(query=query)
        state["rag"] = docs
    else:
        "answer"
    
    state["judge_reason"] = verdict.reason
        
    return state

def web_node(state: AgentState) -> AgentState:
    """Web search node using the latest human message."""
    
    query = ""
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            query = m.content
            break

    snippets = web_search.invoke(query=query)

    state["web"] = snippets
    state["route_decision"] = "answer"  

    return state

def answer_node(state: AgentState) -> AgentState:
    """Generates the final answer using the answer LLM."""
    
    history = state.get("messages", [])
    messages = history.copy()
    
    if "web" in state:
        web_info = "\n\n".join(
            [f"Source: {snip['source']}\nTitle: {snip['title']}\nURL: {snip['url']}\nContent: {snip['content']}" 
             for snip in state["web"]]
        )
        web_message = SystemMessage(
            content=f"The following web search results are available to assist you:\n{web_info}"
        )
        messages.append(web_message)

    if "rag" in state:
        docs_text = "\n\n".join(
            [f"Source: {d.metadata.get('source', '')}\nContent: {d.page_content}" for d in state["rag"]]
        )
        docs_message = SystemMessage(content=f"RAG documents:\n{docs_text}")
        messages.append(docs_message)
        
    context_text = "\n".join(m.content for m in messages if hasattr(m, "content"))
    question_text = next((m.content for m in reversed(history) if isinstance(m, HumanMessage)), "")
        
    prompt = f"""
    Please answer the following question using the provided context
    Question: {question_text}
    Context: {context_text}
    """

    messages = history + [HumanMessage(content=prompt)]
    answer = answer_llm.invoke(input=messages)
    
    if hasattr(answer, "content"):  
        answer = answer.content
    else:
        answer = str(answer)  

    ai_message = AIMessage(content=answer)
    state["messages"].append(ai_message)
    state["final_answer"] = answer

    return state

