import sys
from pathlib import Path
from typing import Protocol

import httpx

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.models import Message


class LLMError(Exception):
    """The upstream model could not complete the request."""


class LLMClient(Protocol):
    async def reply(self, messages: list[Message]) -> str: ...


class GeminiClient:
    def __init__(self, api_key: str | None, model: str) -> None:
        self.api_key = api_key
        self.model = model

    async def reply(self, messages: list[Message]) -> str:
        if not self.api_key:
            raise LLMError("Gemini credentials are unavailable")
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.post(
                    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": [message.model_dump() for message in messages],
                        "max_tokens": 1000,
                    },
                )
                response.raise_for_status()
                text = response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("Gemini request failed") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMError("Gemini returned no text")
        return text
