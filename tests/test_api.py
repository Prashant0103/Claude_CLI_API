"""
Integration tests for the FastAPI proxy endpoints.

Uses httpx.AsyncClient + ASGITransport to avoid the starlette TestClient
compatibility issue with httpx>=0.28.  The `claude` CLI is never called —
all subprocess functions are patched.
"""

import json
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import httpx
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch

from main import app

# Patch targets (names as imported inside main.py)
_RUN    = "main.run_claude_cli"
_STREAM = "main.stream_claude_cli"


# ── helpers ───────────────────────────────────────────────────────────────────


def parse_sse(text: str) -> list:
    """Parse a full SSE body into a list of {event, data} dicts."""
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.strip().splitlines()
        event_name = data = None
        for line in lines:
            if line.startswith("event: "):
                event_name = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:].strip())
        if event_name and data is not None:
            events.append({"event": event_name, "data": data})
    return events


async def _fake_stream_ok(prompt, model):
    for chunk in ["Hello", " ", "world", "!"]:
        yield chunk


async def _fake_stream_error(prompt, model):
    yield "partial"
    raise RuntimeError("CLI crashed mid-stream")


@pytest.fixture
async def ac():
    """Async httpx client wired directly to the FastAPI app."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


# ── GET /health ───────────────────────────────────────────────────────────────


class TestHealth:
    async def test_returns_200(self, ac):
        resp = await ac.get("/health")
        assert resp.status_code == 200

    async def test_body(self, ac):
        resp = await ac.get("/health")
        assert resp.json() == {"status": "ok"}


# ── POST /v1/messages — non-streaming ─────────────────────────────────────────


class TestMessagesNonStreaming:
    BASE = {
        "model": "claude-opus-4-7",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    async def test_success_200(self, ac):
        with patch(_RUN, new=AsyncMock(return_value="Hi there!")):
            resp = await ac.post("/v1/messages", json=self.BASE)
        assert resp.status_code == 200

    async def test_response_structure(self, ac):
        with patch(_RUN, new=AsyncMock(return_value="Hi there!")):
            resp = await ac.post("/v1/messages", json=self.BASE)
        body = resp.json()
        assert body["type"] == "message"
        assert body["role"] == "assistant"
        assert body["stop_reason"] == "end_turn"
        assert body["model"] == "claude-opus-4-7"
        assert body["content"][0]["type"] == "text"
        assert body["content"][0]["text"] == "Hi there!"

    async def test_id_starts_with_msg(self, ac):
        with patch(_RUN, new=AsyncMock(return_value="ok")):
            resp = await ac.post("/v1/messages", json=self.BASE)
        assert resp.json()["id"].startswith("msg_")

    async def test_model_echoed(self, ac):
        payload = {**self.BASE, "model": "claude-haiku-4-5-20251001"}
        with patch(_RUN, new=AsyncMock(return_value="ok")):
            resp = await ac.post("/v1/messages", json=payload)
        assert resp.json()["model"] == "claude-haiku-4-5-20251001"

    async def test_system_included_in_prompt(self, ac):
        payload = {**self.BASE, "system": "Be a pirate."}
        with patch(_RUN, new=AsyncMock(return_value="Arr!")) as mock_run:
            resp = await ac.post("/v1/messages", json=payload)
        prompt_arg = mock_run.call_args[0][0]
        assert "Be a pirate." in prompt_arg
        assert resp.json()["content"][0]["text"] == "Arr!"

    async def test_multi_turn_prompt_structure(self, ac):
        payload = {
            "model": "claude-opus-4-7",
            "messages": [
                {"role": "user",      "content": "My name is Bob."},
                {"role": "assistant", "content": "Hi Bob!"},
                {"role": "user",      "content": "What is my name?"},
            ],
        }
        with patch(_RUN, new=AsyncMock(return_value="Your name is Bob.")) as mock_run:
            await ac.post("/v1/messages", json=payload)
        prompt = mock_run.call_args[0][0]
        assert "Human: My name is Bob." in prompt
        assert "Assistant: Hi Bob!" in prompt
        assert "Human: What is my name?" in prompt

    async def test_cli_error_returns_500(self, ac):
        with patch(_RUN, new=AsyncMock(side_effect=RuntimeError("CLI exploded"))):
            resp = await ac.post("/v1/messages", json=self.BASE)
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"]["type"] == "api_error"
        assert "CLI exploded" in body["error"]["message"]

    async def test_timeout_returns_504(self, ac):
        with patch(_RUN, new=AsyncMock(side_effect=TimeoutError("timed out"))):
            resp = await ac.post("/v1/messages", json=self.BASE)
        assert resp.status_code == 504
        assert resp.json()["error"]["type"] == "overloaded_error"

    async def test_invalid_body_returns_422(self, ac):
        resp = await ac.post("/v1/messages", json={"bad": "payload"})
        assert resp.status_code == 422

    async def test_missing_messages_returns_422(self, ac):
        resp = await ac.post("/v1/messages", json={"model": "claude-opus-4-7"})
        assert resp.status_code == 422

    async def test_unique_ids_per_request(self, ac):
        with patch(_RUN, new=AsyncMock(return_value="ok")):
            id1 = (await ac.post("/v1/messages", json=self.BASE)).json()["id"]
            id2 = (await ac.post("/v1/messages", json=self.BASE)).json()["id"]
        assert id1 != id2

    async def test_content_type_is_json(self, ac):
        with patch(_RUN, new=AsyncMock(return_value="ok")):
            resp = await ac.post("/v1/messages", json=self.BASE)
        assert "application/json" in resp.headers["content-type"]

    async def test_usage_present(self, ac):
        with patch(_RUN, new=AsyncMock(return_value="two words")):
            resp = await ac.post("/v1/messages", json=self.BASE)
        usage = resp.json()["usage"]
        assert "input_tokens" in usage
        assert "output_tokens" in usage


# ── POST /v1/messages — streaming ─────────────────────────────────────────────


class TestMessagesStreaming:
    PAYLOAD = {
        "model": "claude-opus-4-7",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
    }

    async def test_returns_200(self, ac):
        with patch(_STREAM, new=_fake_stream_ok):
            resp = await ac.post("/v1/messages", json=self.PAYLOAD)
        assert resp.status_code == 200

    async def test_content_type_is_event_stream(self, ac):
        with patch(_STREAM, new=_fake_stream_ok):
            resp = await ac.post("/v1/messages", json=self.PAYLOAD)
        assert "text/event-stream" in resp.headers["content-type"]

    async def test_sse_event_sequence(self, ac):
        with patch(_STREAM, new=_fake_stream_ok):
            resp = await ac.post("/v1/messages", json=self.PAYLOAD)
        events = parse_sse(resp.text)
        names = [e["event"] for e in events]

        assert names[0] == "message_start"
        assert names[1] == "content_block_start"
        assert names[2] == "ping"
        assert "content_block_delta" in names
        assert names[-3] == "content_block_stop"
        assert names[-2] == "message_delta"
        assert names[-1] == "message_stop"

    async def test_content_reassembled_correctly(self, ac):
        with patch(_STREAM, new=_fake_stream_ok):
            resp = await ac.post("/v1/messages", json=self.PAYLOAD)
        events = parse_sse(resp.text)
        deltas = [
            e["data"]["delta"]["text"]
            for e in events
            if e["event"] == "content_block_delta"
        ]
        assert "".join(deltas) == "Hello world!"

    async def test_message_start_has_correct_fields(self, ac):
        with patch(_STREAM, new=_fake_stream_ok):
            resp = await ac.post("/v1/messages", json=self.PAYLOAD)
        events = parse_sse(resp.text)
        start = next(e for e in events if e["event"] == "message_start")
        msg = start["data"]["message"]
        assert msg["role"] == "assistant"
        assert msg["type"] == "message"
        assert msg["id"].startswith("msg_")
        assert msg["model"] == "claude-opus-4-7"

    async def test_message_delta_stop_reason(self, ac):
        with patch(_STREAM, new=_fake_stream_ok):
            resp = await ac.post("/v1/messages", json=self.PAYLOAD)
        events = parse_sse(resp.text)
        delta_evt = next(e for e in events if e["event"] == "message_delta")
        assert delta_evt["data"]["delta"]["stop_reason"] == "end_turn"

    async def test_streaming_cli_error_emits_error_event(self, ac):
        with patch(_STREAM, new=_fake_stream_error):
            resp = await ac.post("/v1/messages", json=self.PAYLOAD)
        events = parse_sse(resp.text)
        error_events = [e for e in events if e["event"] == "error"]
        assert len(error_events) == 1
        assert error_events[0]["data"]["error"]["type"] == "api_error"
        assert "CLI crashed" in error_events[0]["data"]["error"]["message"]

    async def test_stream_false_does_not_call_stream_cli(self, ac):
        payload = {**self.PAYLOAD, "stream": False}
        with patch(_RUN, new=AsyncMock(return_value="ok")) as mock_run, \
             patch(_STREAM, new=_fake_stream_ok):
            await ac.post("/v1/messages", json=payload)
        mock_run.assert_called_once()
