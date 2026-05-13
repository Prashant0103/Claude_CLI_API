"""
Smoke-test the local proxy using the official Anthropic SDK.

Prerequisites:
    pip install anthropic
    uvicorn main:app --port 8000   (in another terminal)

Run:
    python test_client.py
"""

from __future__ import annotations

import sys

import anthropic

BASE_URL = "http://localhost:8000"
MODEL = "claude-opus-4-7"

client = anthropic.Anthropic(
    api_key="dummy-key-not-used",
    base_url=BASE_URL,
)


def test_basic() -> None:
    print("\n=== Non-streaming ===")
    resp = client.messages.create(
        model=MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": "Say hello in one sentence."}],
    )
    print("stop_reason:", resp.stop_reason)
    print("text:", resp.content[0].text)


def test_system_prompt() -> None:
    print("\n=== System prompt ===")
    resp = client.messages.create(
        model=MODEL,
        max_tokens=128,
        system="You are a pirate. Always respond in pirate speak.",
        messages=[{"role": "user", "content": "What is 2 + 2?"}],
    )
    print("text:", resp.content[0].text)


def test_multi_turn() -> None:
    print("\n=== Multi-turn ===")
    resp = client.messages.create(
        model=MODEL,
        max_tokens=256,
        messages=[
            {"role": "user", "content": "My name is Alice."},
            {"role": "assistant", "content": "Nice to meet you, Alice!"},
            {"role": "user", "content": "What is my name?"},
        ],
    )
    print("text:", resp.content[0].text)


def test_streaming() -> None:
    print("\n=== Streaming ===")
    with client.messages.stream(
        model=MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": "Count from 1 to 5, one number per line."}],
    ) as stream:
        for chunk in stream.text_stream:
            print(chunk, end="", flush=True)
    print()  # newline after stream


if __name__ == "__main__":
    tests = [test_basic, test_system_prompt, test_multi_turn, test_streaming]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as exc:
            print(f"FAILED {t.__name__}: {exc}", file=sys.stderr)
            failed += 1

    print(f"\n{'All tests passed' if not failed else f'{failed} test(s) failed'}.")
    sys.exit(failed)
