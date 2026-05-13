# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A local FastAPI proxy that exposes an Anthropic Messages API-compatible endpoint (`POST /v1/messages`) backed by the local `claude` CLI. Existing code written against the `anthropic` Python SDK works without modification by pointing `base_url` at `http://localhost:8000`. This is useful for users who have a Claude Code subscription but no Anthropic API key.

## Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Start the server
uvicorn main:app --host 0.0.0.0 --port 8000

# Start with debug logging
LOG_LEVEL=DEBUG uvicorn main:app --port 8000

# Run all tests
pytest

# Run a single test file
pytest tests/test_api.py

# Run a single test by name
pytest tests/test_api.py::TestMessagesNonStreaming::test_response_structure

# Run the smoke test (requires server running on :8000)
python test_client.py
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_CLI_PATH` | `claude` | Path to the `claude` binary |
| `CLI_TIMEOUT_SECONDS` | `25` | Subprocess timeout (used in cli_wrapper.py) |
| `RESPONSE_DEADLINE_SECONDS` | `30` | Hard timeout for non-streaming requests (main.py) |
| `MAX_CONCURRENT_CLI` | `3` | Semaphore cap on parallel CLI processes |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

## Architecture

**Request flow:**
```
Anthropic SDK → POST /v1/messages
  → main.py: validate request, acquire semaphore, enforce deadline
  → cli_wrapper.build_prompt(): flatten messages list to Human:/Assistant: dialogue string
  → cli_wrapper.run_claude_cli() or stream_claude_cli(): spawn `claude` subprocess
  → Parse stdout (NDJSON for streaming, plain text for non-streaming)
  → Return MessagesResponse JSON or SSE stream
```

**File responsibilities:**
- [main.py](main.py) — FastAPI app, `/health` and `/v1/messages` endpoints, concurrency control, timeout enforcement, SSE streaming
- [cli_wrapper.py](cli_wrapper.py) — subprocess management, prompt building (`Human:`/`Assistant:` format), output parsing (NDJSON/JSON/plain text fallback), chunked streaming (1 KB byte-chunks)
- [models.py](models.py) — Pydantic v2 schemas for request/response validation, mirrors the Anthropic SDK wire format
- [utils.py](utils.py) — `make_message_id()` (generates `msg_<24-hex>`), logging setup, word count (used for `output_tokens` estimate)

**SSE event sequence for streaming:**
`message_start` → `content_block_start` → `ping` → `content_block_delta` (repeated) → `content_block_stop` → `message_delta` → `message_stop`

## Key Design Details

- Non-streaming uses `--output-format text` (skips JSON parsing); streaming uses `--output-format stream-json` (NDJSON).
- Server warms up on startup by running `claude --version` to pre-load the Bun/Node runtime.
- Streaming sends HTTP 200 + SSE headers before the subprocess starts (~50 ms preamble) so clients don't timeout.
- `input_tokens` is always reported as 0 — the CLI doesn't expose it.
- `temperature`, `top_p`, `top_k` are accepted in the request schema but have no effect (the CLI doesn't expose these flags).
- The `model` field in responses is echoed from the request, not reported by the CLI.

## Testing Notes

Tests use `pytest-asyncio` with `asyncio_mode = auto` (set in `pytest.ini`). All subprocess calls are mocked — tests do not require the `claude` CLI or a running server. `tests/test_api.py` spins up a `TestClient` against the FastAPI app directly.
