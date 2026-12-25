import asyncio
import secrets
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from uuid import uuid4


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.llm import GeminiClient, LLMClient, LLMError
from backend.models import (
    MAX_MESSAGE_LENGTH,
    ChatRequest,
    ErrorResponse,
    HealthResponse,
    HistoryResponse,
    Message,
    SessionResponse,
)

ALLOWED_ORIGINS = ("http://localhost:3000", "http://localhost:5173")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.1-flash-lite"


@lru_cache
def get_settings() -> Settings:
    return Settings()


SettingsDep = Annotated[Settings, Depends(get_settings)]
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


async def require_api_key(
    settings: SettingsDep, provided: Annotated[str | None, Depends(api_key_header)]
) -> None:
    if provided is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "API key required")
    expected = settings.app_api_key.get_secret_value() if settings.app_api_key else ""
    if not expected:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Authentication unavailable")
    if not secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Invalid API key")


@dataclass
class Session:
    messages: list[Message] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionStore:
    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}

    def create(self) -> str:
        session_id = str(uuid4())
        self.sessions[session_id] = Session()
        return session_id

    def get(self, session_id: str) -> Session:
        session = self.sessions.get(session_id)
        if session is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
        return session


async def get_store(request: Request) -> SessionStore:
    return request.app.state.store


async def get_llm(settings: SettingsDep) -> LLMClient:
    key = settings.gemini_api_key
    return GeminiClient(key.get_secret_value() if key else None, settings.gemini_model)


StoreDep = Annotated[SessionStore, Depends(get_store)]
LLMDep = Annotated[LLMClient, Depends(get_llm)]


def error_response(code: int, detail: str, headers=None) -> JSONResponse:
    return JSONResponse(
        status_code=code, content=ErrorResponse(error=detail).model_dump(), headers=headers
    )


class JSONCORSMiddleware(CORSMiddleware):
    def preflight_response(self, request_headers):
        response = super().preflight_response(request_headers)
        if response.status_code < 400:
            return response
        headers = {
            name: value for name, value in response.headers.items()
            if name not in {"content-length", "content-type"}
        }
        return error_response(response.status_code, "CORS preflight rejected", headers)


def create_app() -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = SessionStore()
    app.add_middleware(
        JSONCORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["x-api-key", "content-type"],
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error_response(exc.status_code, str(exc.detail), exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        if any(
            error["loc"] == ("body", "message") and error["type"] == "string_too_long"
            for error in exc.errors()
        ):
            return error_response(
                413,
                f"Message exceeds {MAX_MESSAGE_LENGTH} characters",
            )
        return error_response(422, "Invalid request body")

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.post(
        "/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_api_key)],
    )
    async def create_session(store: StoreDep) -> SessionResponse:
        return SessionResponse(id=store.create())

    @app.post(
        "/sessions/{session_id}/chat", response_model=Message,
        dependencies=[Depends(require_api_key)],
    )
    async def chat(session_id: str, payload: ChatRequest, store: StoreDep, llm: LLMDep) -> Message:
        session = store.get(session_id)
        user = Message(role="user", content=payload.message)
        # A failed or concurrent request cannot commit half a turn.
        async with session.lock:
            try:
                content = await llm.reply([*session.messages, user])
            except LLMError as exc:
                raise HTTPException(status.HTTP_502_BAD_GATEWAY, "LLM request failed") from exc
            reply = Message(role="assistant", content=content)
            session.messages.extend((user, reply))
        return reply

    @app.get(
        "/sessions/{session_id}/messages", response_model=HistoryResponse,
        dependencies=[Depends(require_api_key)],
    )
    async def messages(session_id: str, store: StoreDep) -> HistoryResponse:
        return HistoryResponse(messages=store.get(session_id).messages.copy())

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
