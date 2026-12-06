# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Shared tool-calling loop with retries, context recovery, and time awareness."""

from __future__ import annotations

import asyncio
from typing import Any

import openai
import taskbridge

from harness import config
from harness.tools import ToolExecutor

client = openai.AsyncOpenAI(max_retries=5, timeout=1800)


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  if not config.CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def _call_timeout(left: float | None, until: float, wrap_up: bool) -> float | None:
  if left is None:
    return None
  if wrap_up:
    return max(1.0, min(config.WRAP_UP_SEC, left))
  return max(1.0, left - until)


async def _sleep_retry(
    session: taskbridge.Session,
    wait: float,
    until: float,
    reason: str,
) -> None:
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, max(1.0, left - until))
  await session.log(f"{reason}; retry in {wait:.0f} s")
  await asyncio.sleep(wait)


async def recover(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    exc: BaseException,
    waits: iter,
    until: float,
) -> bool:
  """Retry after transient failures; shorten context on overflow."""
  if isinstance(exc, openai.APIError):
    status = getattr(exc, "status_code", None)
    if status == 400 and config.CONTEXT_FULL.search(str(exc)):
      return await shorten(session, messages)
    wait = next(waits, None)
    if wait is None or not (
        status is None or status in (408, 409, 429) or status >= 500
    ):
      return False
    await _sleep_retry(
        session, wait, until, f"model API error ({str(exc)[:160]})"
    )
    return True
  if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
    wait = next(waits, None)
    if wait is None:
      return False
    await _sleep_retry(session, wait, until, f"model connection ({type(exc).__name__})")
    return True
  return False


async def shorten(
    session: taskbridge.Session, messages: list[dict[str, Any]]
) -> bool:
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * config.CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][: config.CUT_KEEP]
        + "\n[... cut to save context; re-run the tool if needed]"
    )
  await session.log(f"context full: trimmed {len(cut)} tool result(s)")
  return True


def conversation_system(system: str, prompt: str) -> list[dict[str, Any]]:
  return [
      {"role": "system", "content": system},
      {"role": "user", "content": prompt},
  ]


def time_footer(session: taskbridge.Session, until: float) -> str:
  left = session.time_left()
  if left is None:
    return "\n[task has no time limit]"
  step = max(0, int((left - until) // 60))
  total = int(left // 60)
  return f"\n[~{step} min left for this step; ~{total} min left on task]"


async def agent(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    executor: ToolExecutor,
    final: bool = False,
    role: str = "agent",
) -> str:
  nudges, head, waits = 0, "", iter(config.RETRY_WAITS)
  urgent_sent = False
  tool_list = tools if tools else None
  while True:
    left = session.time_left()
    if (
        left is not None
        and left < config.TIME_URGENT_SEC
        and not urgent_sent
        and messages[-1:] != [config.TIME_URGENT]
    ):
      messages.append(dict(config.TIME_URGENT))
      urgent_sent = True
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [config.WRAP_UP]:
      messages.append(dict(config.WRAP_UP))
    timeout = _call_timeout(left, until, wrap_up)
    try:
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=config.MODEL,
              messages=marked(messages),
              tools=tool_list,
              tool_choice="none" if wrap_up or not tool_list else "auto",
              reasoning_effort=config.EFFORT,
              max_completion_tokens=config.MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      wait = next(waits, None)
      if wrap_up:
        await session.log(f"{role}: model timeout during wrap-up; returning partial answer")
        return head
      if wait is not None and left is not None and left > until + 30:
        await session.log(f"{role}: model call timed out after {timeout:.0f}s; retry")
        await asyncio.sleep(min(wait, max(1.0, left - until)))
        continue
      if left is not None and left < until + 60:
        messages.append(dict(config.WRAP_UP))
        continue
      await session.log(f"{role}: model call timed out; retry")
      continue
    except (openai.APIError, openai.APIConnectionError, openai.APITimeoutError) as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      await session.log(f"{role}: model call failed: {str(exc)[:200]}")
      raise
    waits = iter(config.RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          config.MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message = reply.choices[0].message
    cut = reply.choices[0].finish_reason == "length"
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)
      if message.content:
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == config.MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{role}: {call['function']['name']}"
          f" {call['function']['arguments'][:200]}"
      )
      content = await executor.run_tool(call["function"])
      messages.append({
          "role": "tool",
          "tool_call_id": call["id"],
          "content": content + time_footer(session, until),
      })
    remaining = session.time_left()
    if remaining is not None and remaining < config.RESERVE_FOR_DONE_SEC:
      await session.log(f"{role}: task clock nearly exhausted")