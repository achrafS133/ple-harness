# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for API retries, 400 fail-fast, and dropped streams."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

os.environ.setdefault("MODEL_NAME", "google-cloud/claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "offline-test-key")

import httpx2
import openai
import pytest

from harness import agent
from harness.stream import StreamCut, jittered_wait, read_stream


class _Session:
  def __init__(self):
    self.logs: list[str] = []

  def time_left(self):
    return 600.0

  async def log(self, message: str) -> None:
    self.logs.append(message)


def _status_error(status: int, body: dict) -> openai.APIStatusError:
  request = httpx2.Request("POST", "https://example.test/v1/chat/completions")
  response = httpx2.Response(status, request=request, json=body)
  return openai.APIStatusError(
      body.get("error", {}).get("message") or f"HTTP {status}",
      response=response,
      body=body,
  )


class _Stream:
  def __init__(self, chunks):
    self._chunks = list(chunks)

  def __aiter__(self):
    return self

  async def __anext__(self):
    if not self._chunks:
      raise StopAsyncIteration
    item = self._chunks.pop(0)
    if isinstance(item, BaseException):
      raise item
    return item


def _chunk(content=None, finish=None, error=None, tool_calls=None, extra=None):
  delta = SimpleNamespace(
      content=content,
      tool_calls=tool_calls,
      model_extra=extra or {},
  )
  choice = SimpleNamespace(delta=delta, finish_reason=finish)
  return SimpleNamespace(choices=[choice], usage=None, error=error)


def _ok_stream(text="done"):
  return _Stream([
      _chunk(content=text),
      _chunk(finish="stop"),
  ])


@pytest.fixture
def no_sleep(monkeypatch):
  async def _sleep(_wait):
    return None

  monkeypatch.setattr(agent.asyncio, "sleep", _sleep)
  monkeypatch.setattr(agent.config, "RETRY_WAITS", (0.01, 0.01))
  monkeypatch.setattr(agent.config, "STREAM", True)


def test_jittered_wait_is_at_least_base():
  wait = jittered_wait(5)
  assert wait >= 5
  assert wait <= 5 + 5 * 0.3 + 1e-6


def test_read_stream_requires_finish_reason():
  stream = _Stream([_chunk(content="partial")])
  with pytest.raises(StreamCut):
    asyncio.run(read_stream(stream, silence_sec=1))


def test_retry_429_then_success(monkeypatch, no_sleep):
  calls = {"n": 0}

  async def fake_create(**_kwargs):
    calls["n"] += 1
    if calls["n"] == 1:
      raise _status_error(429, {"error": {"message": "rate limited"}})
    return _ok_stream("after-429")

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _Session()
  reply = asyncio.run(
      agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
  )
  assert calls["n"] == 2
  assert reply.choices[0].message.content == "after-429"


def test_retry_503_then_success(monkeypatch, no_sleep):
  calls = {"n": 0}

  async def fake_create(**_kwargs):
    calls["n"] += 1
    if calls["n"] == 1:
      raise _status_error(503, {"error": {"message": "unavailable"}})
    return _ok_stream("after-503")

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _Session()
  reply = asyncio.run(
      agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
  )
  assert calls["n"] == 2
  assert reply.choices[0].message.content == "after-503"


def test_retry_dropped_stream_without_finish_reason(monkeypatch, no_sleep):
  calls = {"n": 0}
  history: list[dict] = []

  async def fake_create(**_kwargs):
    calls["n"] += 1
    if calls["n"] == 1:
      return _Stream([_chunk(content="half-written turn")])
    return _ok_stream("complete")

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _Session()
  reply = asyncio.run(
      agent.complete_with_retries(
          session, {"model": "x", "messages": []}, 5, messages=history
      )
  )
  assert calls["n"] == 2
  assert reply.choices[0].message.content == "complete"
  assert history == []
  assert all("half-written" not in str(item) for item in history)


def test_http_400_is_not_retried_and_logs_payload(monkeypatch, no_sleep):
  calls = {"n": 0}
  body = {"error": {"message": "invalid tool schema", "type": "invalid_request_error"}}

  async def fake_create(**_kwargs):
    calls["n"] += 1
    raise _status_error(400, body)

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _Session()
  with pytest.raises(openai.APIStatusError):
    asyncio.run(
        agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
    )
  assert calls["n"] == 1
  joined = "\n".join(session.logs)
  assert "not retrying" in joined
  assert "invalid tool schema" in joined
  assert "400" in joined
