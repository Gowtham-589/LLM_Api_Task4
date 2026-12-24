import pytest
from fastapi.testclient import TestClient

from backend.llm import GeminiClient
from backend.main import Settings, create_app, get_llm, get_settings
from backend.models import MAX_MESSAGE_LENGTH


API_KEY = "test-api-key"


class DummyLLM:
    async def reply(self, messages):
        return f"Echo: {messages[-1].content}"


@pytest.fixture
def client():
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(app_api_key=API_KEY)
    app.dependency_overrides[get_llm] = lambda: DummyLLM()
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_session_without_key(client):
    response = client.post("/sessions")
    assert response.status_code == 401


def test_create_session_with_wrong_key(client):
    response = client.post("/sessions", headers={"x-api-key": "wrong"})
    assert response.status_code == 403


def test_create_session_with_key(client):
    response = client.post("/sessions", headers={"x-api-key": API_KEY})
    assert response.status_code == 201
    assert "id" in response.json()


def test_chat_and_history(client):
    headers = {"x-api-key": API_KEY}
    session = client.post("/sessions", headers=headers).json()["id"]

    chat = client.post(
        f"/sessions/{session}/chat",
        headers=headers,
        json={"message": "Hello"},
    )
    assert chat.status_code == 200
    assert chat.json() == {"role": "assistant", "content": "Echo: Hello"}

    history = client.get(f"/sessions/{session}/messages", headers=headers)
    assert history.status_code == 200
    assert [message["role"] for message in history.json()["messages"]] == [
        "user",
        "assistant",
    ]
    missing_session = client.get("/sessions/not-a-session/messages", headers=headers)
    assert missing_session.status_code == 404
    assert missing_session.json() == {"error": "Session not found"}


def test_blank_message_returns_validation_error(client):
    headers = {"x-api-key": API_KEY}
    session = client.post("/sessions", headers=headers).json()["id"]
    response = client.post(
        f"/sessions/{session}/chat",
        headers=headers,
        json={"message": "   "},
    )
    assert response.status_code == 422


def test_oversized_message_returns_payload_too_large(client):
    headers = {"x-api-key": API_KEY}
    session = client.post("/sessions", headers=headers).json()["id"]
    response = client.post(
        f"/sessions/{session}/chat",
        headers=headers,
        json={"message": "x" * (MAX_MESSAGE_LENGTH + 1)},
    )
    assert response.status_code == 413


def test_llm_failure_returns_bad_gateway(client):
    client.app.dependency_overrides[get_llm] = lambda: GeminiClient(None, "test-model")
    headers = {"x-api-key": API_KEY}
    session = client.post("/sessions", headers=headers).json()["id"]
    response = client.post(
        f"/sessions/{session}/chat",
        headers=headers,
        json={"message": "Hello"},
    )
    assert response.status_code == 502
    assert response.json() == {"error": "LLM request failed"}
