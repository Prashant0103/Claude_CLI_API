"""Tests for CLI wrapper — prompt building and output parsing (no subprocess)."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import pytest

from models import ContentBlock, Message
from cli_wrapper import (
    build_prompt,
    _extract_text,
    _parse_cli_output,
    _extract_streaming_text,
)


# ── _extract_text ─────────────────────────────────────────────────────────────


class TestExtractText:
    def test_string_passthrough(self):
        assert _extract_text("hello") == "hello"

    def test_list_of_blocks(self):
        blocks = [ContentBlock(type="text", text="foo"), ContentBlock(type="text", text="bar")]
        assert _extract_text(blocks) == "foo bar"

    def test_list_of_dicts(self):
        assert _extract_text([{"type": "text", "text": "baz"}]) == "baz"

    def test_empty_list(self):
        assert _extract_text([]) == ""

    def test_non_string_fallback(self):
        assert _extract_text(42) == "42"


# ── build_prompt ──────────────────────────────────────────────────────────────


class TestBuildPrompt:
    def _msg(self, role, content):
        return Message(role=role, content=content)

    def test_user_only(self):
        msgs = [self._msg("user", "Hello")]
        result = build_prompt(msgs)
        assert result == "Human: Hello"

    def test_system_prepended(self):
        msgs = [self._msg("user", "Hi")]
        result = build_prompt(msgs, system="Be helpful.")
        assert result.startswith("Be helpful.")
        assert "Human: Hi" in result

    def test_system_in_messages_list(self):
        msgs = [
            self._msg("system", "System instruction"),
            self._msg("user", "Question"),
        ]
        result = build_prompt(msgs)
        assert result.startswith("System instruction")
        assert "Human: Question" in result

    def test_multi_turn(self):
        msgs = [
            self._msg("user",      "What is 2+2?"),
            self._msg("assistant", "It is 4."),
            self._msg("user",      "Are you sure?"),
        ]
        result = build_prompt(msgs)
        assert "Human: What is 2+2?" in result
        assert "Assistant: It is 4." in result
        assert "Human: Are you sure?" in result

    def test_order_preserved(self):
        msgs = [
            self._msg("user",      "A"),
            self._msg("assistant", "B"),
            self._msg("user",      "C"),
        ]
        result = build_prompt(msgs)
        a_pos = result.index("Human: A")
        b_pos = result.index("Assistant: B")
        c_pos = result.index("Human: C")
        assert a_pos < b_pos < c_pos

    def test_list_content_blocks(self):
        blocks = [ContentBlock(type="text", text="block text")]
        msgs = [Message(role="user", content=blocks)]
        result = build_prompt(msgs)
        assert "block text" in result

    def test_system_param_and_system_message_combined(self):
        msgs = [
            self._msg("system", "From messages list"),
            self._msg("user",   "Hello"),
        ]
        result = build_prompt(msgs, system="From param")
        assert "From param" in result
        assert "From messages list" in result
        assert "Human: Hello" in result


# ── _parse_cli_output ─────────────────────────────────────────────────────────


class TestParseCliOutput:
    def test_ndjson_assistant_event(self):
        ndjson = "\n".join([
            json.dumps({"type": "system", "subtype": "init"}),
            json.dumps({
                "type": "assistant",
                "message": {
                    "content": [{"type": "text", "text": "Hello world"}]
                },
            }),
            json.dumps({"type": "result", "subtype": "success", "result": "Hello world"}),
        ])
        assert _parse_cli_output(ndjson) == "Hello world"

    def test_ndjson_result_event_fallback(self):
        ndjson = "\n".join([
            json.dumps({"type": "system", "subtype": "init"}),
            json.dumps({"type": "result", "subtype": "success", "result": "Plain result"}),
        ])
        assert _parse_cli_output(ndjson) == "Plain result"

    def test_anthropic_format_json(self):
        obj = {
            "id": "msg_x",
            "content": [{"type": "text", "text": "SDK response"}],
        }
        assert _parse_cli_output(json.dumps(obj)) == "SDK response"

    def test_plain_text_fallback(self):
        assert _parse_cli_output("just plain text") == "just plain text"

    def test_empty_string(self):
        assert _parse_cli_output("") == ""

    def test_prefers_last_assistant_event(self):
        ndjson = "\n".join([
            json.dumps({
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "First"}]},
            }),
            json.dumps({
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "Second"}]},
            }),
        ])
        # reversed() means we pick the last one first
        assert _parse_cli_output(ndjson) == "Second"

    def test_multiple_content_blocks_joined(self):
        obj = json.dumps({
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Part 1"},
                    {"type": "text", "text": "Part 2"},
                ]
            },
        })
        result = _parse_cli_output(obj)
        assert "Part 1" in result
        assert "Part 2" in result


# ── _extract_streaming_text ───────────────────────────────────────────────────


class TestExtractStreamingText:
    def test_assistant_event(self):
        obj = {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "streaming chunk"}]},
        }
        assert _extract_streaming_text(obj) == "streaming chunk"

    def test_result_event(self):
        obj = {"type": "result", "result": "final text"}
        assert _extract_streaming_text(obj) == "final text"

    def test_system_event_ignored(self):
        obj = {"type": "system", "subtype": "init", "session_id": "abc"}
        assert _extract_streaming_text(obj) == ""

    def test_unknown_type_returns_empty(self):
        assert _extract_streaming_text({"type": "unknown"}) == ""

    def test_assistant_multiple_blocks(self):
        obj = {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "text", "text": " World"},
                ]
            },
        }
        assert _extract_streaming_text(obj) == "Hello World"

    def test_result_no_result_key(self):
        assert _extract_streaming_text({"type": "result"}) == ""
