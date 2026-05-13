"""Tests for Pydantic request/response schemas."""

import pytest
from pydantic import ValidationError

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import (
    ContentBlock,
    Message,
    MessagesRequest,
    MessagesResponse,
    ResponseContentBlock,
    Usage,
    ErrorDetail,
    ErrorResponse,
)


# ── MessagesRequest ───────────────────────────────────────────────────────────


class TestMessagesRequest:
    def test_minimal_valid(self):
        req = MessagesRequest(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert req.model == "claude-opus-4-7"
        assert len(req.messages) == 1
        assert req.stream is False
        assert req.max_tokens == 1024

    def test_full_valid(self):
        req = MessagesRequest(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=512,
            system="Be concise.",
            stream=True,
            temperature=0.7,
            top_p=0.9,
            stop_sequences=["STOP"],
        )
        assert req.max_tokens == 512
        assert req.system == "Be concise."
        assert req.stream is True
        assert req.temperature == 0.7
        assert req.stop_sequences == ["STOP"]

    def test_missing_model_raises(self):
        with pytest.raises(ValidationError) as exc_info:
            MessagesRequest(messages=[{"role": "user", "content": "hi"}])
        assert "model" in str(exc_info.value)

    def test_missing_messages_raises(self):
        with pytest.raises(ValidationError) as exc_info:
            MessagesRequest(model="claude-opus-4-7")
        assert "messages" in str(exc_info.value)

    def test_stream_defaults_false(self):
        req = MessagesRequest(
            model="m", messages=[{"role": "user", "content": "x"}]
        )
        assert req.stream is False

    def test_string_content(self):
        req = MessagesRequest(
            model="m",
            messages=[{"role": "user", "content": "plain string"}],
        )
        assert req.messages[0].content == "plain string"

    def test_list_content_blocks(self):
        req = MessagesRequest(
            model="m",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "block content"}],
                }
            ],
        )
        blocks = req.messages[0].content
        assert isinstance(blocks, list)
        assert blocks[0].text == "block content"

    def test_multiple_messages(self):
        req = MessagesRequest(
            model="m",
            messages=[
                {"role": "user",      "content": "hello"},
                {"role": "assistant", "content": "hi there"},
                {"role": "user",      "content": "how are you?"},
            ],
        )
        assert len(req.messages) == 3
        assert req.messages[1].role == "assistant"


# ── MessagesResponse ──────────────────────────────────────────────────────────


class TestMessagesResponse:
    def test_defaults(self):
        resp = MessagesResponse(
            id="msg_abc",
            content=[ResponseContentBlock(text="hello")],
            model="claude-opus-4-7",
        )
        assert resp.type == "message"
        assert resp.role == "assistant"
        assert resp.stop_reason == "end_turn"
        assert resp.usage.input_tokens == 0
        assert resp.usage.output_tokens == 0

    def test_serialise(self):
        resp = MessagesResponse(
            id="msg_xyz",
            content=[ResponseContentBlock(text="hi")],
            model="claude-opus-4-7",
        )
        d = resp.model_dump()
        assert d["id"] == "msg_xyz"
        assert d["content"][0]["text"] == "hi"
        assert d["type"] == "message"


# ── ErrorResponse ─────────────────────────────────────────────────────────────


class TestErrorResponse:
    def test_structure(self):
        err = ErrorResponse(error=ErrorDetail(type="api_error", message="oops"))
        assert err.type == "error"
        assert err.error.type == "api_error"
        d = err.model_dump()
        assert d["error"]["message"] == "oops"
