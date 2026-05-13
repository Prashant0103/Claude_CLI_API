from __future__ import annotations

import logging
import uuid


def make_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def count_words(text: str) -> int:
    return len(text.split())
