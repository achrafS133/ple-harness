# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Shared tool-calling loop with retries and context recovery."""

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


async def recover(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    exc: openai.APIError,
    waits: iter,
    until: float,
) -> bool:
  status = getattr(exc, "status_code", None)
  if status == 400 and config.CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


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
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def conversation(
    system: str, session: taskbridge.Session, prompt: str
) -> list[dict[str, Any]]:
  return [
      {"role": "system", "content": system.format(workdir=session.workdir, mcp="")},
      {"role": "user", "content": prompt},
  ]


def conversation_with_mcp(
    system_template: str,
    session: taskbridge.Session,
    prompt: str,
    mcp_blurb: str,
) -> list[dict[str, Any]]:
  mcp_suffix = mcp_blurb if mcp_blurb else ""
  return [
      {
          "role": "system",
          "content": system_template.format(
              workdir=session.workdir, mcp=mcp_suffix
          ),
      },
      {"role": "user", "content": prompt},
  ]


async def agent(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    executor: ToolExecutor,
    final: bool = False,
) -> str:
  nudges, head, waits = 0, "", iter(config.RETRY_WAITS)
  tool_list = tools if tools else None
  while True:
    left = session.time_left()
    wrap_up = left is not None and left < until
    if wrap_up and messages[-1:] != [config.WRAP_UP]:
      messages.append(dict(config.WRAP_UP))
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(config.WRAP_UP_SEC, left)
    else:
      timeout = left - until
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
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        continue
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
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await executor.run_tool(call["function"])
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1]["content"] += (
          f"\n[{int((session.time_left() - until) // 60)} minutes left for this"
          " step]"
      )