# Claude CLI Proxy

A local FastAPI server that mimics the Anthropic Messages API but routes all
calls through the `claude` CLI instead of the real API.  Existing code written
against the `anthropic` Python SDK works without modification — just point
`base_url` at `http://localhost:8000`.

---

## Why this exists

- You have access to Claude via the `claude` CLI (Claude Code subscription) but **no Anthropic API key**.
- You want to reuse scripts or libraries written against the official `anthropic` SDK.
- You want a local, zero-cost proxy with no dependency on `api.anthropic.com`.

---

## Project structure

```
claude_api/
├── main.py          # FastAPI app — POST /v1/messages
├── cli_wrapper.py   # asyncio subprocess wrapper around the `claude` CLI
├── models.py        # Pydantic schemas (request, response, error)
├── utils.py         # ID generator, logging setup, word counter
├── requirements.txt # Python dependencies
├── test_client.py   # Smoke-tests via the Anthropic SDK
└── README.md
```

---

## Prerequisites

| Requirement | Check |
|---|---|
| Python 3.9+ | `python --version` |
| `claude` CLI installed and authenticated | `claude --version` |
| pip | `pip --version` |

---

## Installation

```bash
cd claude_api
pip install -r requirements.txt
```

---

## Running the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_CLI_PATH` | `claude` | Path to the CLI binary |
| `CLI_TIMEOUT_SECONDS` | `120` | Kill a request after this many seconds |
| `LOG_LEVEL` | `INFO` | Python log level |

```bash
# Linux / macOS
CLAUDE_CLI_PATH=/usr/local/bin/claude LOG_LEVEL=DEBUG uvicorn main:app --port 8000

# Windows PowerShell
$env:CLAUDE_CLI_PATH = "C:\Users\you\AppData\Local\Programs\claude\claude.exe"
uvicorn main:app --port 8000
```

---

## Using with the Anthropic SDK

The `api_key` field is required by the SDK constructor but **ignored** by this
proxy — any non-empty string works.

```python
from anthropic import Anthropic

client = Anthropic(
    api_key="dummy",
    base_url="http://localhost:8000",
)
```

### Non-streaming

```python
response = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=512,
    messages=[{"role": "user", "content": "Explain recursion in two sentences."}],
)
print(response.content[0].text)
```

### System prompt

```python
response = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=256,
    system="You are a concise assistant. Always reply in bullet points.",
    messages=[{"role": "user", "content": "Benefits of async Python?"}],
)
print(response.content[0].text)
```

### Multi-turn conversation

```python
response = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=256,
    messages=[
        {"role": "user",      "content": "My name is Alice."},
        {"role": "assistant", "content": "Nice to meet you, Alice!"},
        {"role": "user",      "content": "What is my name?"},
    ],
)
print(response.content[0].text)
```

### Streaming

```python
with client.messages.stream(
    model="claude-opus-4-7",
    max_tokens=512,
    messages=[{"role": "user", "content": "Count from 1 to 5, one per line."}],
) as stream:
    for chunk in stream.text_stream:
        print(chunk, end="", flush=True)
```

---

## Running the smoke tests

With the server running in one terminal, open a second and run:

```bash
python test_client.py
```

Expected output:

```
=== Non-streaming ===
stop_reason: end_turn
text: Hello! How can I help you today?

=== System prompt ===
text: Arrr, that be 4, matey!

=== Multi-turn ===
text: Your name is Alice.

=== Streaming ===
1
2
3
4
5

All tests passed.
```

---

## API reference

### `POST /v1/messages`

**Request body**

```json
{
  "model": "claude-opus-4-7",
  "max_tokens": 1024,
  "system": "Optional system prompt",
  "stream": false,
  "messages": [
    {"role": "user", "content": "Hello"}
  ]
}
```

**Non-streaming response**

```json
{
  "id": "msg_a1b2c3d4e5f6...",
  "type": "message",
  "role": "assistant",
  "content": [{"type": "text", "text": "Hello! How can I help?"}],
  "model": "claude-opus-4-7",
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": {"input_tokens": 0, "output_tokens": 6}
}
```

**Streaming response** (`"stream": true`) — returns `text/event-stream` (SSE):

```
event: message_start
data: {"type":"message_start","message":{...}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: ping
data: {"type":"ping"}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":6}}

event: message_stop
data: {"type":"message_stop"}
```

### `GET /health`

Returns `{"status": "ok"}`.

---

## How it works

```
Anthropic SDK
    │
    │  POST /v1/messages (JSON)
    ▼
FastAPI  main.py
    │
    │  build_prompt() — flatten messages into Human:/Assistant: dialogue
    ▼
asyncio subprocess
    │
    │  claude -p "<prompt>" --output-format json   (non-streaming)
    │  claude -p "<prompt>" --output-format stream-json  (streaming)
    ▼
Parse NDJSON output → extract assistant text
    │
    ▼
Return JSON body  /  SSE stream
    │
    ▼
Anthropic SDK
```

### Prompt format

`build_prompt()` in [cli_wrapper.py](cli_wrapper.py) converts the messages
list into a dialogue string the CLI understands:

    System text (if any)

    Human: first user message

    Assistant: first assistant reply

    Human: second user message

---

## Error handling

| Condition | HTTP status | Error type |
|---|---|---|
| CLI binary not found | 500 | `api_error` |
| CLI exits with non-zero code | 500 | `api_error` |
| CLI exceeds timeout | 504 | `overloaded_error` |
| Invalid request body | 422 | FastAPI validation error |

---

## Limitations

- `input_tokens` in the usage field is always `0` (the CLI does not report it).
- The `model` field in the response is echoed from the request, not from the CLI.
- Per-request settings like `temperature` and `top_p` are forwarded in the
  prompt but the CLI does not expose flags for them, so they are effectively ignored.
- Session / conversation state is not preserved between requests; each call
  is a fresh CLI invocation.
