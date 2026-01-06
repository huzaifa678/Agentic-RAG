from typing import List, Optional
import uuid
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage


def get_or_create_session_id(session_id: Optional[str]) -> str:
    if session_id:
        return session_id
    return str(uuid.uuid4())

def convert_history_to_messages(history: List[dict]) -> List[BaseMessage]:
    messages = []
    for h in history:
        if h["role"] == "user":
            messages.append(HumanMessage(content=h["content"]))
        else:
            messages.append(AIMessage(content=h["content"]))
    return messages

def append_message(history: List[BaseMessage], message: BaseMessage) -> List[BaseMessage]:
    history.append(message)
    return history