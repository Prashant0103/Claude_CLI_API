"""
FastAPI proxy that exposes POST /v1/messages and routes calls to the
local `claude` CLI instead of the Anthropic API.

Performance optimisations applied
──────────────────────────────────
1. RESPONSE_DEADLINE_SECONDS (default 4.0) — hard asyncio.wait_for around
   every non-streaming CLI call; returns 504 instead of hanging.
2. MAX_CONCURRENT_CLI (default 3) — semaphore caps parallel CLI processes
   so they don't starve each other of CPU / file handles.
3. Startup warmup — one `claude --version` call at boot pre-loads the
   Bun/Node runtime into the OS page cache, cutting first-request latency.
4. Immediate SSE preamble — streaming responses send message_start /
   content_block_start / ping before the subprocess even starts, so the
   client sees an HTTP response within ~50 ms regardless of CLI speed.
5. Elapsed-time logging on every request for ongoing monitoring.

Usage:
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import AsyncIterator

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

import utils
from cli_wrapper import CLAUDE_CLI_CMD, build_prompt, run_claude_cli, stream_claude_cli
from models import (
    ErrorDetail,
    ErrorResponse,
    MessagesRequest,
    MessagesResponse,
    ResponseContentBlock,
    Usage,
)

utils.setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# ── Tuneable constants ────────────────────────────────────────────────────────

# Hard wall-clock deadline for a complete non-streaming response.
# The Anthropic API itself takes 4-6 s for a typical call, so the minimum
# realistic value is ~8 s.  Streaming responses always return the first SSE
# event in <100 ms regardless of this setting.
RESPONSE_DEADLINE: float = float(os.environ.get("RESPONSE_DEADLINE_SECONDS", "30"))

# Maximum simultaneous CLI subprocesses.  Excess requests wait for a slot.
_cli_sem = asyncio.Semaphore(int(os.environ.get("MAX_CONCURRENT_CLI", "3")))

# ── App ───────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def _lifespan(app: FastAPI):
    asyncio.create_task(_warmup())
    yield


app = FastAPI(
    title="Claude CLI Proxy",
    description="Anthropic-compatible /v1/messages endpoint backed by the `claude` CLI",
    version="1.0.0",
    lifespan=_lifespan,
)


async def _warmup() -> None:
    """
    Run `claude --version` once at startup to load the Bun/Node runtime
    into the OS page cache.  This shaves ~200-400 ms off the first real request.
    """
    t0 = time.perf_counter()
    try:
        proc = await asyncio.create_subprocess_exec(
            CLAUDE_CLI_CMD, "--version",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=10)
        logger.info("CLI warmup done in %.2fs", time.perf_counter() - t0)
    except Exception as exc:
        logger.warning("CLI warmup failed: %s", exc)


# ── Health ────────────────────────────────────────────────────────────────────


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


# ── Messages ──────────────────────────────────────────────────────────────────


@app.post("/v1/messages")
async def create_message(request: MessagesRequest, raw_request: Request):
    t0 = time.perf_counter()
    req_id = utils.make_message_id()
    logger.info(
        "[%s] POST /v1/messages  model=%s stream=%s messages=%d",
        req_id, request.model, request.stream, len(request.messages),
    )

    prompt = build_prompt(request.messages, system=request.system)

    if request.stream:
        return StreamingResponse(
            _stream_sse(req_id, request.model, prompt, t0),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    # ── Non-streaming: hard deadline + concurrency cap ────────────────────────
    async with _cli_sem:
        try:
            text = await asyncio.wait_for(
                run_claude_cli(prompt, request.model),
                timeout=RESPONSE_DEADLINE,
            )
        except asyncio.TimeoutError:
            elapsed = time.perf_counter() - t0
            logger.error("[%s] deadline exceeded at %.2fs", req_id, elapsed)
            return _error_response(
                status.HTTP_504_GATEWAY_TIMEOUT,
                "overloaded_error",
                f"Response exceeded {RESPONSE_DEADLINE}s deadline",
            )
        except TimeoutError as exc:
            logger.error("[%s] CLI timeout: %s", req_id, exc)
            return _error_response(
                status.HTTP_504_GATEWAY_TIMEOUT, "overloaded_error", str(exc)
            )
        except RuntimeError as exc:
            logger.error("[%s] CLI error: %s", req_id, exc)
            return _error_response(
                status.HTTP_500_INTERNAL_SERVER_ERROR, "api_error", str(exc)
            )

    elapsed = time.perf_counter() - t0
    logger.info("[%s] done in %.2fs  len=%d chars", req_id, elapsed, len(text))

    return MessagesResponse(
        id=req_id,
        type="message",
        role="assistant",
        content=[ResponseContentBlock(type="text", text=text)],
        model=request.model,
        stop_reason="end_turn",
        usage=Usage(input_tokens=0, output_tokens=utils.count_words(text)),
    )


# ── SSE streaming generator ───────────────────────────────────────────────────


async def _stream_sse(
    req_id: str, model: str, prompt: str, t0: float
) -> AsyncIterator[bytes]:
    def event(name: str, data: dict) -> bytes:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()

    # Preamble is sent BEFORE the subprocess starts — client gets an HTTP
    # response within ~50 ms even if the CLI takes several seconds.
    yield event("message_start", {
        "type": "message_start",
        "message": {
            "id": req_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": model,
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    })
    yield event("content_block_start", {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    })
    yield event("ping", {"type": "ping"})

    # ── stream content deltas (with concurrency cap) ──────────────────────────
    total_chars = 0
    async with _cli_sem:
        try:
            async for chunk in stream_claude_cli(prompt, model):
                if not chunk:
                    continue
                total_chars += len(chunk)
                yield event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": chunk},
                })
        except TimeoutError as exc:
            logger.error("[%s] stream timeout: %s", req_id, exc)
            yield event("error", {
                "type": "error",
                "error": {"type": "overloaded_error", "message": str(exc)},
            })
            return
        except RuntimeError as exc:
            logger.error("[%s] stream CLI error: %s", req_id, exc)
            yield event("error", {
                "type": "error",
                "error": {"type": "api_error", "message": str(exc)},
            })
            return

    # ── close events ──────────────────────────────────────────────────────────
    yield event("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield event("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": total_chars // 4},
    })
    yield event("message_stop", {"type": "message_stop"})

    logger.info(
        "[%s] stream done in %.2fs  ~%d chars",
        req_id, time.perf_counter() - t0, total_chars,
    )


# ── Error helper ──────────────────────────────────────────────────────────────


def _error_response(http_status: int, error_type: str, message: str) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(type=error_type, message=message))
    return JSONResponse(status_code=http_status, content=body.model_dump())
