# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Streaming assembly, silence watchdog, and retry classification."""

from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Any

from harness import config


class StreamCut(Exception):
  """Stream ended without a finish_reason, or reported a mid-stream error."""


class StreamSilence(Exception):
  """No stream bytes arrived before STREAM_SILENCE_SEC."""


class AssembledCall:
  def __init__(self, payload: dict[str, Any]):
    self._payload = payload
    self.id = payload.get("id")
    function = payload.get("function") or {}
    self.function = type("Fn", (), {
        "name": function.get("name"),
        "arguments": function.get("arguments"),
    })()

  def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
    data = dict(self._payload)
    if exclude_none:
      data = {key: val for key, val in data.items() if val is not None}
    return data


class AssembledMessage:
  def __init__(self, payload: dict[str, Any]):
    self._payload = payload
    self.content = payload.get("content")
    calls = payload.get("tool_calls") or []
    self.tool_calls = [AssembledCall(call) for call in calls] or None

  def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
    data = dict(self._payload)
    if exclude_none:
      data = {key: val for key, val in data.items() if val is not None}
    return data


class StreamReply:
  def __init__(
      self,
      message: AssembledMessage,
      finish_reason: str | None,
      usage: Any,
  ):
    self.usage = usage
    self.choices = [
        type("Choice", (), {"message": message, "finish_reason": finish_reason})()
    ]


def error_payload(exc: BaseException) -> str:
  """Serialize status, body, and message for fail-fast 400 logs."""
  payload: dict[str, Any] = {
      "type": type(exc).__name__,
      "message": str(exc),
  }
  status = getattr(exc, "status_code", None)
  if status is not None:
    payload["status_code"] = status
  body = getattr(exc, "body", None)
  if body is not None:
    payload["body"] = body
  response = getattr(exc, "response", None)
  if response is not None:
    try:
      payload["response_text"] = getattr(response, "text", None)
    except Exception:  # noqa: BLE001
      payload["response_text"] = None
  try:
    return json.dumps(payload, default=str)
  except TypeError:
    return str(payload)


def jittered_wait(base: float) -> float:
  """Exponential-backoff slot plus uniform jitter in [0, 0.3 * base]."""
  span = max(0.05, float(base) * 0.3)
  return float(base) + random.uniform(0.0, span)


def status_code(exc: BaseException) -> int | None:
  code = getattr(exc, "status_code", None)
  return int(code) if isinstance(code, int) else None


def is_bad_request(exc: BaseException) -> bool:
  return status_code(exc) == 400


_DAILY_QUOTA_RE = re.compile(r"PerDay|\bdaily\b|per[- ]day", re.I)
_RETRY_DELAY_RE = re.compile(
    r"""(?:retryDelay|Retry-After|retry[-_ ]after)["']?\s*[:=]\s*["']?"""
    r"""(\d+(?:\.\d+)?)\s*s?""",
    re.I,
)
_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)s$", re.I)


def retry_delay_seconds(exc: BaseException) -> float | None:
  """Parse Retry-After, RetryInfo, or retryDelay from a 429 response."""
  response = getattr(exc, "response", None)
  headers = getattr(response, "headers", None) or {}
  raw_header = None
  if hasattr(headers, "get"):
    raw_header = headers.get("Retry-After") or headers.get("retry-after")
  if raw_header:
    text = str(raw_header).strip()
    try:
      return max(0.0, float(text))
    except ValueError:
      match = _DURATION_RE.match(text)
      if match:
        return float(match.group(1))
      try:
        from email.utils import parsedate_to_datetime
        import time

        when = parsedate_to_datetime(text)
        if when is not None:
          return max(0.0, when.timestamp() - time.time())
      except (TypeError, ValueError, OverflowError):
        pass
  blob = error_payload(exc)
  match = _RETRY_DELAY_RE.search(blob)
  if match:
    return float(match.group(1))
  body = getattr(exc, "body", None)
  if body is not None:
    match = _RETRY_DELAY_RE.search(json.dumps(body, default=str))
    if match:
      return float(match.group(1))
  return None


def is_daily_quota(exc: BaseException, remaining_time: float | None = None) -> bool:
  """Daily quota only for PerDay/daily text, or a retry delay past remaining time."""
  if status_code(exc) != 429:
    return False
  text = f"{error_payload(exc)} {exc}"
  if _DAILY_QUOTA_RE.search(text):
    return True
  delay = retry_delay_seconds(exc)
  return (
      delay is not None
      and remaining_time is not None
      and delay > remaining_time
  )


def is_retryable(exc: BaseException) -> bool:
  if is_bad_request(exc):
    return False
  if isinstance(exc, (StreamCut, StreamSilence, asyncio.TimeoutError)):
    return True
  code = status_code(exc)
  if code is None:
    name = type(exc).__name__
    return name in {
        "APIConnectionError",
        "APITimeoutError",
        "APIError",
        "TimeoutError",
    } or isinstance(exc, (ConnectionError, TimeoutError, OSError))
  return code in (408, 409, 429) or code >= 500


_OVERLOAD_RE = re.compile(
    r"overload|high demand|over capacity|service unavailable|\bUNAVAILABLE\b"
    r"|server_error|internal server error|\b50[0234]\b|\b529\b",
    re.I,
)


def is_overloaded(exc: BaseException) -> bool:
  """HTTP 5xx, or a mid-stream error that reports server trouble."""
  code = status_code(exc)
  if code is not None:
    return code >= 500
  if not is_retryable(exc):
    return False
  if isinstance(exc, StreamCut) and not str(exc).startswith("mid-stream error"):
    return False
  return bool(_OVERLOAD_RE.search(f"{exc} {getattr(exc, 'body', '') or ''}"))


def _extra_fields(part: Any) -> dict[str, Any]:
  extra = getattr(part, "model_extra", None) or {}
  known = {
      "content",
      "role",
      "tool_calls",
      "function",
      "refusal",
      "reasoning",
      "reasoning_content",
  }
  out = {
      key: val
      for key, val in extra.items()
      if key not in known and val is not None
  }
  for key in ("extra_content", "thought_signature"):
    val = getattr(part, key, None)
    if val is not None:
      out[key] = val
  return out


def _merge_extra(dst: dict[str, Any], src: dict[str, Any]) -> None:
  for key, val in src.items():
    if isinstance(dst.get(key), dict) and isinstance(val, dict):
      nested = dict(dst[key])
      _merge_extra(nested, val)
      dst[key] = nested
    else:
      dst[key] = val


async def read_stream(stream: Any, silence_sec: float | None = None) -> StreamReply:
  """Assemble a streamed completion; discard caller-side on any failure."""
  silence = config.STREAM_SILENCE_SEC if silence_sec is None else silence_sec
  text = ""
  finish = None
  usage = None
  extra: dict[str, Any] = {}
  calls: dict[int, dict[str, Any]] = {}
  iterator = stream.__aiter__()
  while True:
    try:
      chunk = await asyncio.wait_for(iterator.__anext__(), timeout=silence)
    except StopAsyncIteration:
      break
    except asyncio.TimeoutError as exc:
      raise StreamSilence(
          f"stream silent for {silence:.0f}s"
      ) from exc
    err = getattr(chunk, "error", None)
    if err:
      raise StreamCut(f"mid-stream error: {err}")
    usage = getattr(chunk, "usage", None) or usage
    choices = getattr(chunk, "choices", None) or []
    if not choices:
      continue
    choice = choices[0]
    finish = getattr(choice, "finish_reason", None) or finish
    delta = getattr(choice, "delta", None)
    if delta is None:
      continue
    text += getattr(delta, "content", None) or ""
    _merge_extra(extra, _extra_fields(delta))
    for part in getattr(delta, "tool_calls", None) or []:
      index = getattr(part, "index", None)
      if index is None:
        index = len(calls)
      slot = calls.setdefault(
          int(index),
          {
              "id": "",
              "type": "function",
              "function": {"name": "", "arguments": ""},
          },
      )
      if getattr(part, "id", None):
        slot["id"] = part.id
      function = getattr(part, "function", None)
      if function is not None:
        if getattr(function, "name", None):
          slot["function"]["name"] = function.name
        slot["function"]["arguments"] += getattr(function, "arguments", None) or ""
      _merge_extra(slot, _extra_fields(part))
  if finish is None:
    raise StreamCut("stream ended without a finish_reason")
  payload: dict[str, Any] = {
      "role": "assistant",
      "content": text or None,
      **extra,
  }
  if calls:
    payload["tool_calls"] = [calls[idx] for idx in sorted(calls)]
  return StreamReply(AssembledMessage(payload), finish, usage)
