from __future__ import annotations

from typing import List, Optional, Union

from pydantic import BaseModel, Field


# ── Request ──────────────────────────────────────────────────────────────────


class ContentBlock(BaseModel):
    type: str = "text"
    text: str


class Message(BaseModel):
    role: str  # user | assistant | system
    content: Union[str, List[ContentBlock]]


class MessagesRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: int = 1024
    system: Optional[str] = None
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[List[str]] = None
    metadata: Optional[dict] = None


# ── Response ──────────────────────────────────────────────────────────────────


class ResponseContentBlock(BaseModel):
    type: str = "text"
    text: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class MessagesResponse(BaseModel):
    id: str
    type: str = "message"
    role: str = "assistant"
    content: List[ResponseContentBlock]
    model: str
    stop_reason: str = "end_turn"
    stop_sequence: Optional[str] = None
    usage: Usage = Field(default_factory=Usage)


# ── Error ─────────────────────────────────────────────────────────────────────


class ErrorDetail(BaseModel):
    type: str
    message: str


class ErrorResponse(BaseModel):
    type: str = "error"
    error: ErrorDetail
