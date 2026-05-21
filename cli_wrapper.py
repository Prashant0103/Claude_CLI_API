"""
Thin wrapper around the `claude` CLI.

Non-streaming:  claude -p <prompt> --output-format text --model <id>
Streaming:      claude -p <prompt> --output-format stream-json --model <id>

Optimisation notes
──────────────────
• CLI_TIMEOUT_SECONDS defaults to 3.5 so we stay under the 4 s SLA.
• Non-streaming uses --output-format text to skip JSON parsing entirely.
• Streaming reads stdout in 1 KB byte-chunks instead of waiting for
  complete lines, so partial output is forwarded to the client sooner.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import AsyncIterator, List, Optional

from models import Message

logger = logging.getLogger(__name__)

CLAUDE_CLI_CMD: str = os.environ.get("CLAUDE_CLI_PATH", "claude")
# Allow enough time for the Anthropic API round-trip (~4-6 s typical).
# Set CLI_TIMEOUT_SECONDS env var to override.
CLI_TIMEOUT: float = float(os.environ.get("CLI_TIMEOUT_SECONDS", "25"))


# ── Prompt builder ────────────────────────────────────────────────────────────


def build_prompt(messages: List[Message], system: Optional[str] = None) -> str:
    """
    Flatten the messages list into a Human/Assistant dialogue string.
    System messages are prepended as plain text.
    """
    parts: List[str] = []

    sys_texts: List[str] = []
    if system:
        sys_texts.append(system.strip())

    dialogue: List[str] = []
    for msg in messages:
        text = _extract_text(msg.content)
        if msg.role == "system":
            sys_texts.append(text)
        elif msg.role == "user":
            dialogue.append(f"Human: {text}")
        elif msg.role == "assistant":
            dialogue.append(f"Assistant: {text}")

    if sys_texts:
        parts.append("\n".join(sys_texts))

    parts.extend(dialogue)
    return "\n\n".join(parts)


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for block in content:
            if hasattr(block, "text"):
                texts.append(block.text)
            elif isinstance(block, dict) and "text" in block:
                texts.append(block["text"])
        return " ".join(texts)
    return str(content)


# ── Non-streaming call ────────────────────────────────────────────────────────


async def run_claude_cli(prompt: str, model: str) -> str:
    """
    Run the CLI and return the full response text.

    Uses --output-format text so there is zero JSON-parsing overhead —
    the raw stdout IS the answer.
    """
    cmd = [
        CLAUDE_CLI_CMD,
        "-p",
        prompt,
        "--output-format",
        "text",
        "--model",
        model,
    ]
    logger.debug(
        "CLI exec: %s -p <prompt> --output-format text --model %s",
        CLAUDE_CLI_CMD,
        model,
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=CLI_TIMEOUT
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except Exception:
            pass
        raise TimeoutError(f"Claude CLI timed out after {CLI_TIMEOUT}s")
    except FileNotFoundError:
        raise RuntimeError(
            f"Claude CLI not found at '{CLAUDE_CLI_CMD}'. "
            "Set CLAUDE_CLI_PATH env var if it lives elsewhere."
        )

    if proc.returncode != 0:
        err = stderr.decode(errors="replace").strip()
        raise RuntimeError(f"CLI exited {proc.returncode}: {err}")

    return stdout.decode(errors="replace").strip()


def _parse_cli_output(raw: str) -> str:
    """
    Extract assistant text from CLI JSON/NDJSON output.
    Falls back to returning the raw string unchanged.
    """
    # Try NDJSON (stream-json / json format)
    for line in reversed(raw.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Claude Code stream-json "assistant" event
        if obj.get("type") == "assistant":
            msg = obj.get("message", {})
            texts = [
                b["text"]
                for b in msg.get("content", [])
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            if texts:
                return "".join(texts)

        # Claude Code "result" event carries plain text in "result" key
        if obj.get("type") == "result" and obj.get("result"):
            return str(obj["result"])

    # Try as a single Anthropic-format JSON object
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            texts = [
                b["text"]
                for b in obj.get("content", [])
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            if texts:
                return "".join(texts)
    except (json.JSONDecodeError, TypeError):
        pass

    # Final fallback: return raw text as-is
    return raw


# ── Streaming call ────────────────────────────────────────────────────────────


async def stream_claude_cli(prompt: str, model: str) -> AsyncIterator[str]:
    """
    Yield text chunks from the CLI as they arrive.

    Reads stdout as raw 1 KB byte-chunks rather than waiting for complete
    NDJSON lines, so partial output is forwarded to the SSE layer immediately.
    Complete JSON lines in the buffer are parsed and only the text is yielded;
    any non-JSON residue is forwarded verbatim.
    """
    cmd = [
        CLAUDE_CLI_CMD,
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--model",
        model,
    ]
    logger.debug(
        "CLI stream: %s -p <prompt> --output-format stream-json --model %s",
        CLAUDE_CLI_CMD,
        model,
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        raise RuntimeError(
            f"Claude CLI not found at '{CLAUDE_CLI_CMD}'. "
            "Set CLAUDE_CLI_PATH env var if it lives elsewhere."
        )

    loop = asyncio.get_event_loop()
    deadline = loop.time() + CLI_TIMEOUT
    buf = b""

    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                proc.kill()
                raise TimeoutError(f"CLI timed out after {CLI_TIMEOUT}s")

            # Read up to 1 KB; short per-chunk deadline keeps us responsive.
            try:
                chunk = await asyncio.wait_for(
                    proc.stdout.read(1024),
                    timeout=min(remaining, 0.3),
                )
            except asyncio.TimeoutError:
                if proc.returncode is not None:
                    break   # process finished, nothing more to read
                continue    # still running — try again

            if not chunk:
                break       # EOF

            buf += chunk

            # Drain every complete JSON line from the buffer immediately.
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    text = _extract_streaming_text(json.loads(line))
                    if text:
                        yield text
                except json.JSONDecodeError:
                    decoded = line.decode(errors="replace")
                    if decoded:
                        yield decoded

        # Flush any trailing bytes after EOF.
        if buf.strip():
            try:
                text = _extract_streaming_text(json.loads(buf.strip()))
                if text:
                    yield text
            except json.JSONDecodeError:
                decoded = buf.decode(errors="replace").strip()
                if decoded:
                    yield decoded

    finally:
        try:
            await asyncio.wait_for(proc.wait(), timeout=2)
        except asyncio.TimeoutError:
            proc.kill()

        if proc.returncode and proc.returncode != 0:
            err_bytes = await proc.stderr.read()
            err = err_bytes.decode(errors="replace").strip()
            if err:
                raise RuntimeError(f"CLI error: {err}")


def _extract_streaming_text(obj: dict) -> str:
    obj_type = obj.get("type")

    if obj_type == "assistant":
        msg = obj.get("message", {})
        texts = [
            b["text"]
            for b in msg.get("content", [])
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "".join(texts)

    if obj_type == "result" and obj.get("result"):
        return str(obj["result"])

    return ""
