from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch
from langchain_core.messages import AIMessage
from main import app

client = TestClient(app)

@patch("promp_optimization.context_chain.contextualize_chain")
@patch("api.chat.insert_message")
@patch("api.chat.get_chat_history")
@patch("api.chat.get_or_create_session_id")
@patch("api.chat.agent.invoke", new_callable=AsyncMock)
def test_chat_endpoint(mock_agent, mock_session, mock_history, mock_insert, mock_context):
    mock_session.return_value = "test-session"
    mock_history.return_value = []

    mock_context.return_value = "standalone question"

    fake_ai_message = AIMessage(content="This is a test answer")
    mock_agent.return_value = {"messages": [fake_ai_message]}

    payload = {"session_id": "test-session", "message": "Hello, how are you?"}
    response = client.post("/chat/", json=payload)
    
    print("Response text:", response.text)

    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == "test-session"
    assert data["answer"] != None

    assert mock_insert.call_count == 2