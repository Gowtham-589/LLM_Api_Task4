# Secured FastAPI Backend

The API provides asynchronous chat sessions backed by an in-memory store. Sessions
are temporary and are lost when the process restarts. The LLM client is injected
through FastAPI dependencies so tests can replace it without making network calls.

## Run

Install dependencies and start the server:

```powershell
python -m pip install -r requirements.txt
$env:APP_API_KEY = "your-local-api-key"
uvicorn backend.main:app --reload
```

Set `GEMINI_API_KEY` to enable Gemini responses. Do not commit `.env` files or
credentials.

## API

- `GET /health` is public.
- `POST /sessions` creates a session.
- `POST /sessions/{id}/chat` sends a message.
- `GET /sessions/{id}/messages` returns session history.

The three session routes require the `x-api-key` header. CORS is limited to
`http://localhost:3000` and `http://localhost:5173`. Invalid requests return
consistent JSON errors: missing credentials (401), invalid credentials (403),
invalid message (422), oversized message (413), unknown session (404), and LLM
failure (502).

## Tests

Run the tests and coverage report with:

```powershell
python -m pytest -q --cov=backend --cov-report=term
```

The tests use `TestClient` and dependency overrides for the LLM, so they do not
need a live Gemini API key.
