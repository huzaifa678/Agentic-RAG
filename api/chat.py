from enum import Enum
import os
import traceback
from fastapi import HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from fastapi import APIRouter
from langchain_core.messages import HumanMessage, AIMessage
from agent import agent
from utils.sqllite_utils import insert_message, get_chat_history
from agent_state import AgentState
from utils.utils import append_message, convert_history_to_messages, get_or_create_session_id
from promp_optimization.context_chain import contextualize_chain

router = APIRouter()

class ModelName(str, Enum):
    GPT_4O_MINI = "gpt-4o-mini"
    

class ChatRequest(BaseModel):
    session_id: str
    message: str
    model: ModelName = Field(default=ModelName.GPT_4O_MINI)

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    
@router.post("/", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
    
        session_id = get_or_create_session_id(req.session_id)

        history = get_chat_history(session_id)
        messages = convert_history_to_messages(history)
    
        standalone_q: str = await contextualize_chain.ainvoke({
            "history": messages,
            "input": req.message
        })
    
        messages = append_message(messages, HumanMessage(content=standalone_q))
        
        final_state: AgentState = await agent.ainvoke({"messages": messages})
    
        last_message = next((m for m in reversed(final_state["messages"]) if isinstance(m, AIMessage)), None)
        answer = last_message.content if last_message else "I'm sorry, I couldn't generate a response."

        insert_message(session_id=session_id, role="user", content=req.message, model_used=req.model.value)
        insert_message(session_id=session_id, role="assistant", content=answer, model_used=req.model.value)

        return ChatResponse(session_id=session_id, answer=answer)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=traceback.format_exc())
        
    