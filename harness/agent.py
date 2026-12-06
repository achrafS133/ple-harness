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


def _split_tool_calls(
    message: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
  """Return (valid_calls, invalid_calls) from an assistant message."""
  valid: list[dict[str, Any]] = []
  invalid: list[dict[str, Any]] = []
  for call in message.tool_calls or []:
    fn = {
        "name": getattr(getattr(call, "function", None), "name", None),
        "arguments": getattr(getattr(call, "function", None), "arguments", None),
    }
    if not fn["name"]:
      invalid.append({"id": call.id or f"invalid-{len(invalid)}", "reason": "missing name"})
      continue
    valid.append({
        "id": call.id,
        "function": {
            "name": fn["name"],
            "arguments": fn["arguments"] or "{}",
        },
    })
  return valid, invalid


async def agent(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    executor: ToolExecutor,
    final: bool = False,
    role: str = "agent",
) -> str:
  nudges, empty_nudges, head, waits = 0, 0, "", iter(config.RETRY_WAITS)
  urgent_sent = False
  critical_sent = False
  tool_fail_streak = 0
  tool_list = tools if tools else None
  turn = 0
  left0 = session.time_left()
  clock = f" | ~{int(left0 // 60)}min left" if left0 is not None else ""
  await session.log(f"=== {role} start{clock} ===")
  while True:
    turn += 1
    left = session.time_left()
    if (
        left is not None
        and left < config.TIME_CRITICAL_SEC
        and not critical_sent
        and messages[-1:] != [config.TIME_CRITICAL]
    ):
      messages.append(dict(config.TIME_CRITICAL))
      critical_sent = True
      await session.log(f"{role}: critical time — prioritize deliverables")
    elif (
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
      if wrap_up:
        await session.log(f"{role}: timeout on wrap-up (turn {turn})")
        return head
      wait = next(waits, None)
      if wait is not None and left is not None and left > until + 30:
        await session.log(f"{role}: model timeout ({timeout:.0f}s), retry")
        await asyncio.sleep(min(wait, max(1.0, left - until)))
        continue
      if left is not None and left < until + 60:
        messages.append(dict(config.WRAP_UP))
        continue
      await session.log(f"{role}: model timeout, retry")
      continue
    except (openai.APIError, openai.APIConnectionError, openai.APITimeoutError) as exc:
      if await recover(session, messages, exc, waits, until):
        continue
      await session.log(f"{role}: model failed: {str(exc)[:200]}")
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
    valid_calls, invalid_calls = _split_tool_calls(message)

    if invalid_calls:
      await session.log(
          f"{role}: {len(invalid_calls)} invalid tool call(s) on turn {turn}"
      )
      dump = message.model_dump(exclude_none=True)
      dump.pop("tool_calls", None)
      messages.append(dump)
      for bad in invalid_calls:
        messages.append({
            "role": "tool",
            "tool_call_id": bad["id"],
            "content": f"error: invalid tool call ({bad['reason']})",
        })
      messages.append(dict(config.INVALID_TOOL_REPLY))
      continue

    if not wrap_up and not valid_calls and not (message.content or "").strip():
      empty_nudges += 1
      await session.log(f"{role}: empty model turn {turn} ({empty_nudges})")
      if empty_nudges >= config.MAX_EMPTY_NUDGES:
        if wrap_up or final:
          return head or session.final_message or ""
        messages.append(dict(config.EMPTY_REPLY))
        continue
      messages.append(dict(config.EMPTY_REPLY))
      continue
    empty_nudges = 0

    if final and text:
      session.final_message = text
    turn_msg = message.model_dump(exclude_none=True)

    if wrap_up or not valid_calls:
      turn_msg.pop("tool_calls", None)
      if message.content:
        messages.append(turn_msg)
      if wrap_up or (message.content and not cut) or nudges == config.MAX_NUDGES:
        await session.log(
            f"=== {role} done ({turn} turns, {executor.calc_runs} calc runs) ==="
        )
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
    turn_msg["tool_calls"] = [
        {
            "id": c["id"],
            "type": "function",
            "function": c["function"],
        }
        for c in valid_calls
    ]
    messages.append(turn_msg)
    for call in valid_calls:
      fn = call["function"]
      await session.log(f"{role} t{turn}: {fn['name']} {fn['arguments'][:200]}")
      content = await executor.run_tool(fn)
      stripped = content.strip()
      if content.startswith("error:"):
        tool_fail_streak += 1
        content = content + config.TOOL_ERROR_HINT
        await session.log(f"{role}: tool error: {content[:200]}")
      elif not stripped or stripped in ("(no content)", "wrote 0 bytes"):
        tool_fail_streak += 1
        content = (content or "(empty tool result)") + config.EMPTY_TOOL_HINT
        await session.log(f"{role}: empty tool result on {fn['name']}")
      else:
        tool_fail_streak = 0
      messages.append({
          "role": "tool",
          "tool_call_id": call["id"],
          "content": content + time_footer(session, until),
      })
    if tool_fail_streak >= 2:
      messages.append({
          "role": "user",
          "content": (
              "Multiple tool calls failed or returned empty. Re-read paths,"
              " fix the last error, and retry before continuing."
          ),
      })
      tool_fail_streak = 0
    remaining = session.time_left()
    if remaining is not None and remaining < config.RESERVE_FOR_DONE_SEC:
      await session.log(f"{role}: task clock low ({int(remaining)}s)")