from typing import List, Literal, TypedDict
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from config.env import GROQ_API_KEY, OPENAI_API_KEY

class RouteDecision(BaseModel):
    route: Literal["rag", "answer", "end"]
    reply: str | None = Field(default=None, description="The reply to return to the user if route is 'answer' or 'end'")
    
class RagJudge(BaseModel):
    use_rag: bool = Field(..., description="Whether to use RAG for the next response")
    reason: str = Field(..., description="The reason for the decision to use or not use RAG")
    
class AgentState(TypedDict, total=False):
    messages: List[BaseMessage]
    route_decision: Literal["rag", "answer", "end"]
    rag_judge: bool
    judge_reason: str
    final_answer: str
    
router_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=GROQ_API_KEY
).with_structured_output(RouteDecision)

judge_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=GROQ_API_KEY
).with_structured_output(RagJudge)

answer_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.4,
    api_key=OPENAI_API_KEY
)