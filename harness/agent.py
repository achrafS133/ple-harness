# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Shared tool-calling loop with retries, context recovery, and time awareness."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

import openai
import taskbridge

from harness import config
from harness.budget import budget_for
from harness.stream import (
    StreamCut,
    StreamSilence,
    error_payload,
    is_bad_request,
    is_daily_quota,
    is_overloaded,
    is_retryable,
    jittered_wait,
    read_stream,
    retry_delay_seconds,
    status_code,
)
from harness.tools import ToolExecutor

# Retries are owned by this loop so HTTP 400 is never replayed unchanged.
client = openai.AsyncOpenAI(max_retries=0, timeout=1800)


def _has_text_content(message: dict[str, Any]) -> bool:
  content = message.get("content")
  if isinstance(content, str):
    return bool(content.strip())
  if isinstance(content, list):
    return any(
        isinstance(block, dict)
        and block.get("type") in ("text", "image_url")
        and (block.get("text") or block.get("image_url"))
        for block in content
    )
  return False


def _mark_content_blocks(message: dict[str, Any]) -> dict[str, Any] | None:
  """Put ephemeral cache_control on a valid content block, never on the message."""
  if message.get("role") == "assistant" and message.get("tool_calls") and not _has_text_content(message):
    return None
  content = message.get("content")
  if isinstance(content, str) and content:
    return {
        **message,
        "content": [{
            "type": "text",
            "text": content,
            "cache_control": {"type": "ephemeral"},
        }],
    }
  if isinstance(content, list) and content:
    blocks = list(content)
    for idx in range(len(blocks) - 1, -1, -1):
      block = blocks[idx]
      if isinstance(block, dict) and block.get("type") in ("text", "image_url"):
        blocks[idx] = {**block, "cache_control": {"type": "ephemeral"}}
        return {**message, "content": blocks}
  return None


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Mark system + newest eligible message; Claude only; max 4 breakpoints."""
  if not config.CACHE_MARK or not messages:
    return messages
  out = [dict(message) for message in messages]
  used = 0
  if out[0].get("role") == "system":
    marked_system = _mark_content_blocks(out[0])
    if marked_system is not None:
      out[0] = marked_system
      used += 1
  for idx in range(len(out) - 1, 0, -1):
    if used >= config.CACHE_BREAKPOINTS_MAX:
      break
    marked_tail = _mark_content_blocks(out[idx])
    if marked_tail is not None:
      out[idx] = marked_tail
      break
  return out


def _prune_old_images(
    messages: list[dict[str, Any]], keep: int
) -> int:
  image_locs: list[tuple[int, int]] = []
  for mi, message in enumerate(messages):
    content = message.get("content")
    if not isinstance(content, list):
      continue
    for bi, block in enumerate(content):
      if isinstance(block, dict) and block.get("type") == "image_url":
        image_locs.append((mi, bi))
  overflow = len(image_locs) - max(0, keep)
  if overflow <= 0:
    return 0
  for mi, bi in image_locs[:overflow]:
    content = list(messages[mi]["content"])
    content[bi] = {
        "type": "text",
        "text": "[earlier image omitted to save context; re-run read_image if needed]",
    }
    messages[mi] = {**messages[mi], "content": content}
  return overflow


def past_stop(session: taskbridge.Session) -> bool:
  left = session.time_left()
  return left is not None and left <= config.STOP_BEFORE_SEC


def usage_parts(usage: Any) -> tuple[int, int, int, int]:
  """Return (input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)."""
  prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
  completion = int(getattr(usage, "completion_tokens", 0) or 0)
  details = getattr(usage, "prompt_tokens_details", None)
  cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
  cache_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
  if details:
    cache_write = cache_write or int(
        getattr(details, "cache_write_tokens", 0) or 0
    )
    cache_write = cache_write or int(
        getattr(details, "cache_creation_tokens", 0) or 0
    )
  input_tokens = prompt
  # Some providers report prompt_tokens as uncached input only.
  if cached and prompt < cached:
    input_tokens = prompt + cached
  if cache_write and input_tokens < prompt + cache_write and prompt < cache_write:
    input_tokens += cache_write
  elif cache_write and cached and input_tokens == prompt and prompt < cached + cache_write:
    input_tokens = max(input_tokens, cached + cache_write)
  return input_tokens, completion, cached, cache_write


def usage_counts(usage: Any) -> tuple[int, int, int]:
  """Return (input_tokens, output_tokens, cache_read_tokens)."""
  input_tokens, completion, cached, _ = usage_parts(usage)
  return input_tokens, completion, cached


async def log_stage_usage(session: taskbridge.Session, role: str) -> None:
  usage_row = (getattr(session, "stage_usage", {}) or {}).get(role) or {}
  await session.log(
      f"stage {role}: requests={usage_row.get('requests', 0)}"
      f" tokens_in={usage_row.get('input_tokens', 0)}"
      f" tokens_out={usage_row.get('output_tokens', 0)}"
  )


def _call_timeout(left: float | None, until: float, wrap_up: bool) -> float | None:
  if left is None:
    return None
  reserve = config.STOP_BEFORE_SEC
  usable = max(1.0, left - reserve)
  if wrap_up:
    return max(1.0, min(config.WRAP_UP_SEC, usable))
  return max(1.0, min(usable, left - until if left > until else usable))


def _retry_row(session: taskbridge.Session, role: str) -> dict[str, float]:
  rows = getattr(session, "stage_retries", None)
  if not isinstance(rows, dict):
    rows = {}
    setattr(session, "stage_retries", rows)
  return rows.setdefault(role, {"retries": 0, "waited": 0.0})


async def _sleep_retry(
    session: taskbridge.Session,
    wait: float,
    until: float,
    reason: str,
    exc: BaseException | None = None,
    role: str = "agent",
) -> None:
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, max(1.0, left - until))
  row = _retry_row(session, role)
  row["retries"] += 1
  row["waited"] += wait
  code = status_code(exc) if exc is not None else None
  label = f"HTTP {code}" if code else type(exc).__name__
  await session.log(
      f"{role}: retry {row['retries']} after {label}, delay={wait:.1f}s,"
      f" stage_waited={row['waited']:.1f}s | {reason}"
  )
  await asyncio.sleep(wait)


class ModelUnavailable(Exception):
  """Transient model errors outlasted the retries for one stage."""

  def __init__(self, role: str, reason: str, partial: str = ""):
    super().__init__(f"{role}: {reason}")
    self.role = role
    self.reason = reason
    self.partial = partial


class RetryWaits:
  """Backoff schedule for one run of consecutive failures."""

  def __init__(self):
    self._waits = iter(config.RETRY_WAITS)
    self.spent = 0.0

  def __iter__(self):
    return self

  def __next__(self) -> float:
    return next(self._waits)

  def extended(self, exc: BaseException, left: float | None) -> float | None:
    """Extra wait for a lasting outage, bounded by budget and task clock."""
    if not config.RETRY_WAITS or not is_overloaded(exc):
      return None
    wait = max(float(config.RETRY_WAITS[-1]), config.OVERLOAD_MIN_WAIT_SEC)
    if self.spent + wait > config.OVERLOAD_RETRY_SEC:
      return None
    if left is not None and left - wait < config.STOP_BEFORE_SEC + config.MIN_STEP_SEC:
      return None
    return wait


def _next_wait(
    waits: Any, exc: BaseException, left: float | None
) -> tuple[float | None, bool]:
  wait = next(waits, None)
  if wait is None and isinstance(waits, RetryWaits):
    return waits.extended(exc, left), True
  return wait, False


def _charge_wait(waits: Any, delay: float, extended: bool) -> float:
  if extended:
    delay = max(delay, config.OVERLOAD_MIN_WAIT_SEC)
  if isinstance(waits, RetryWaits):
    waits.spent += delay
  return delay


async def recover(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    exc: BaseException,
    waits: iter,
    until: float,
    role: str = "agent",
) -> bool:
  """Retry after transient failures; shorten context on overflow."""
  if isinstance(exc, openai.APIError):
    status = getattr(exc, "status_code", None)
    if status == 400 and config.CONTEXT_FULL.search(str(exc)):
      return await shorten(session, messages)
    if is_bad_request(exc):
      await session.log(f"model bad request (not retrying): {error_payload(exc)}")
      return False
    left = session.time_left()
    server_delay = retry_delay_seconds(exc)
    if is_daily_quota(exc, left):
      await session.log("quota exhausted")
      return False
    wait, extended = _next_wait(waits, exc, left)
    if wait is None or not is_retryable(exc):
      return False
    delay = server_delay if server_delay is not None else jittered_wait(wait)
    delay = _charge_wait(waits, delay, extended)
    if left is not None and delay > left:
      await session.log("quota exhausted" if status == 429 else "no time left to retry")
      return False
    await _sleep_retry(
        session,
        delay,
        config.STOP_BEFORE_SEC if extended else until,
        f"model API error ({error_payload(exc)[:240]})",
        exc,
        role,
    )
    return True
  if isinstance(
      exc,
      (
          openai.APIConnectionError,
          openai.APITimeoutError,
          StreamCut,
          StreamSilence,
      ),
  ):
    left = session.time_left()
    wait, extended = _next_wait(waits, exc, left)
    if wait is None:
      return False
    delay = _charge_wait(waits, jittered_wait(wait), extended)
    if left is not None and delay > left:
      await session.log("no time left to retry")
      return False
    await _sleep_retry(
        session,
        delay,
        config.STOP_BEFORE_SEC if extended else until,
        f"model stream/connection ({type(exc).__name__}: {str(exc)[:160]})",
        exc,
        role,
    )
    return True
  return False


async def complete(
    session: taskbridge.Session,
    create_kwargs: dict[str, Any],
    timeout: float | None,
) -> Any:
  """Stream one completion; never return a partial assistant turn."""
  kwargs = dict(create_kwargs)
  if config.STREAM:
    kwargs["stream"] = True
    kwargs["stream_options"] = {"include_usage": True}

  async def _once() -> Any:
    result = await client.chat.completions.create(**kwargs)
    if not config.STREAM:
      return result
    return await read_stream(result)

  if timeout is None:
    return await _once()
  return await asyncio.wait_for(_once(), timeout)


async def complete_with_retries(
    session: taskbridge.Session,
    create_kwargs: dict[str, Any],
    timeout: float | None,
    until: float = 0,
    messages: list[dict[str, Any]] | None = None,
) -> Any:
  """Retry transient failures; never retry HTTP 400 or keep a partial turn."""
  history = messages if messages is not None else []
  waits = RetryWaits()
  while True:
    history_len = len(history)
    try:
      return await complete(session, create_kwargs, timeout)
    except (
        openai.APIError,
        openai.APIConnectionError,
        openai.APITimeoutError,
        StreamCut,
        StreamSilence,
        asyncio.TimeoutError,
    ) as exc:
      del history[history_len:]
      if is_bad_request(exc):
        await session.log(
            f"HTTP 400 BadRequest (not retrying): {error_payload(exc)}"
        )
        raise
      if await recover(session, history, exc, waits, until):
        continue
      raise


def _tool_call_ids(messages: list[dict[str, Any]]) -> set[str]:
  ids: set[str] = set()
  for message in messages:
    for call in message.get("tool_calls") or []:
      if isinstance(call, dict) and call.get("id"):
        ids.add(str(call["id"]))
  return ids


def compact_messages(
    messages: list[dict[str, Any]],
    *,
    aggressive: bool = False,
) -> tuple[int, int]:
  """Compact bulky tool outputs and old images without breaking tool pairing.

  Assistant tool_calls and Gemini extra_content / thought_signature fields are
  left untouched. Tool results keep their tool_call_id.
  """
  keep_images = 2 if aggressive else config.MAX_CONTEXT_IMAGES
  dropped_images = _prune_old_images(messages, keep=keep_images)
  paired = _tool_call_ids(messages)
  long = [
      n
      for n, message in enumerate(messages)
      if message.get("role") == "tool"
      and isinstance(message.get("content"), str)
      and len(message["content"]) > 2 * config.CUT_KEEP
      and (
          not paired
          or str(message.get("tool_call_id") or "") in paired
      )
  ]
  if not long and not dropped_images:
    return 0, 0
  cut = long if aggressive else long[: max(1, len(long) // 2)]
  for n in cut:
    original = messages[n]["content"]
    summary = original[: config.CUT_KEEP].rstrip()
    messages[n]["content"] = (
        f"{summary}\n[compacted tool output: {len(original)} chars;"
        " re-run the tool if the omitted tail is needed]"
    )
  return len(cut), dropped_images


async def shorten(
    session: taskbridge.Session, messages: list[dict[str, Any]]
) -> bool:
  cut, dropped_images = compact_messages(messages, aggressive=False)
  if not cut and not dropped_images:
    return False
  await session.log(
      f"context trimmed: {cut} tool result(s), {dropped_images} image(s)"
  )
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
    if isinstance(call, dict):
      function = call.get("function") or {}
      fn = {"name": function.get("name"), "arguments": function.get("arguments")}
      call_id = call.get("id")
    else:
      fn = {
          "name": getattr(getattr(call, "function", None), "name", None),
          "arguments": getattr(getattr(call, "function", None), "arguments", None),
      }
      call_id = getattr(call, "id", None)
    if not fn["name"]:
      invalid.append({
          "id": call_id or f"invalid-{len(invalid)}",
          "reason": "missing name",
      })
      continue
    dumped = (
        call.model_dump(exclude_none=True)
        if hasattr(call, "model_dump")
        else {"id": call_id, "type": "function", "function": fn}
    )
    dumped["id"] = call_id
    dumped["type"] = dumped.get("type") or "function"
    dumped["function"] = {
        **(dumped.get("function") or {}),
        "name": fn["name"],
        "arguments": fn["arguments"] or "{}",
    }
    valid.append(dumped)
  return valid, invalid


async def agent(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    executor: ToolExecutor,
    final: bool = False,
    role: str = "agent",
    max_turns: int | None = None,
    last_turn_prompt: str = "",
    raise_unavailable: bool = False,
    checkpoint: tuple[int, Callable[[], Awaitable[str]]] | None = None,
) -> str:
  """Run one stage and log the time it spent waiting to retry.

  `checkpoint` is (turns, check): once that many turns are done, `check` runs
  one time and any text it returns is added as a user message.
  """
  row = _retry_row(session, role)
  row["retries"], row["waited"] = 0, 0.0
  try:
    return await _agent_loop(
        session, messages, tools, until, executor, final, role, max_turns,
        last_turn_prompt, raise_unavailable, checkpoint,
    )
  finally:
    await session.log(
        f"stage {role} retries: count={row['retries']}"
        f" waited={row['waited']:.1f}s"
    )


async def _agent_loop(
    session: taskbridge.Session,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    until: float,
    executor: ToolExecutor,
    final: bool,
    role: str,
    max_turns: int | None,
    last_turn_prompt: str,
    raise_unavailable: bool,
    checkpoint: tuple[int, Callable[[], Awaitable[str]]] | None,
) -> str:
  nudges, empty_nudges, head, waits = 0, 0, "", RetryWaits()
  urgent_sent = False
  critical_sent = False
  tool_fail_streak = 0
  # Keep the tool list, reasoning effort, and system prompt constant for this role.
  tool_list = list(tools) if tools else None
  tool_choice = "auto" if tool_list else "none"
  reasoning_effort = config.reasoning_effort_value()
  turn = 0
  left0 = session.time_left()
  clock = f" | ~{int(left0 // 60)}min left" if left0 is not None else ""
  await session.log(f"=== {role} start{clock} ===")
  while True:
    turn += 1
    if max_turns is not None and turn > max_turns:
      await session.log(f"{role}: turn cap {max_turns} reached")
      await log_stage_usage(session, role)
      return head or session.final_message or ""
    left = session.time_left()
    if past_stop(session):
      await session.log(
          f"{role}: STOP_BEFORE_SEC={config.STOP_BEFORE_SEC} reached;"
          " returning current answer"
      )
      await log_stage_usage(session, role)
      return head or session.final_message or ""
    budget = budget_for(session)
    if budget.exhausted():
      await session.log(
          f"{role}: token cap {config.TOKEN_CAP_TOTAL} reached"
          f" ({budget.total} counted); returning current answer"
      )
      await log_stage_usage(session, role)
      return head or session.final_message or ""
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
    last_allowed = max_turns is not None and turn >= max_turns
    if checkpoint and turn > checkpoint[0] and not wrap_up and not last_allowed:
      check, checkpoint = checkpoint[1], None
      note = await check()
      if note:
        messages.append({"role": "user", "content": note})
    if last_allowed and last_turn_prompt and (
        not messages or messages[-1].get("content") != last_turn_prompt
    ):
      messages.append({"role": "user", "content": last_turn_prompt})
    if wrap_up and messages[-1:] != [config.WRAP_UP]:
      messages.append(dict(config.WRAP_UP))
    timeout = _call_timeout(left, until, wrap_up or last_allowed)
    active_tools = tool_list
    active_choice = "none" if last_allowed else tool_choice
    create_kwargs: dict[str, Any] = {
        "model": config.MODEL,
        "messages": marked(messages),
        "tools": active_tools,
        "tool_choice": active_choice,
        "max_completion_tokens": config.MAX_OUTPUT_TOKENS,
    }
    if reasoning_effort:
      create_kwargs["reasoning_effort"] = reasoning_effort
    history_len = len(messages)
    try:
      reply = await complete(session, create_kwargs, timeout)
    except asyncio.TimeoutError:
      del messages[history_len:]
      if wrap_up or past_stop(session):
        await session.log(f"{role}: timeout on wrap-up (turn {turn})")
        return head or session.final_message or ""
      wait = next(waits, None)
      if wait is not None and left is not None and left > until + 30:
        await session.log(f"{role}: model timeout ({timeout:.0f}s), retry")
        pause = jittered_wait(min(wait, max(1.0, left - until)))
        row = _retry_row(session, role)
        row["retries"] += 1
        row["waited"] += pause
        await asyncio.sleep(pause)
        continue
      if left is not None and left < until + 60:
        messages.append(dict(config.WRAP_UP))
        continue
      await session.log(f"{role}: model timeout, retry")
      continue
    except (
        openai.APIError,
        openai.APIConnectionError,
        openai.APITimeoutError,
        StreamCut,
        StreamSilence,
    ) as exc:
      del messages[history_len:]
      if is_bad_request(exc):
        await session.log(
            f"{role}: HTTP 400 BadRequest (not retrying): {error_payload(exc)}"
        )
        if config.CONTEXT_FULL.search(str(exc)) and await shorten(session, messages):
          continue
        raise
      if await recover(session, messages, exc, waits, until, role):
        turn -= 1  # a failed request does not use up a turn
        continue
      await session.log(f"{role}: model failed: {error_payload(exc)[:400]}")
      if raise_unavailable and is_retryable(exc):
        await log_stage_usage(session, role)
        code = getattr(exc, "status_code", None)
        reason = f"HTTP {code}" if code else type(exc).__name__
        raise ModelUnavailable(role, reason, head if final else "") from exc
      raise
    waits = RetryWaits()
    stats = getattr(session, "stage_usage", None)
    if not isinstance(stats, dict):
      stats = {}
      setattr(session, "stage_usage", stats)
    row = stats.setdefault(role, {"requests": 0, "input_tokens": 0, "output_tokens": 0})
    row["requests"] += 1
    if reply.usage:
      input_tokens, output_tokens, cache_read, cache_write = usage_parts(reply.usage)
      row["input_tokens"] += input_tokens
      row["output_tokens"] += output_tokens
      budget = budget_for(session)
      budget.add(input_tokens, output_tokens, cache_read, cache_write)
      await session.usage(
          config.MODEL,
          input_tokens,
          output_tokens,
          cache_read,
      )
      prompt_tokens = int(getattr(reply.usage, "prompt_tokens", 0) or 0)
      if budget.should_compact(prompt_tokens):
        cut, dropped = compact_messages(
            messages, aggressive=budget.total >= config.TOKEN_COMPACT_AT
        )
        if cut or dropped:
          await session.log(
              f"{role}: compacted {cut} tool result(s), {dropped} image(s)"
              f" | task_tokens={budget.total}"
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

    if wrap_up or last_allowed or not valid_calls:
      turn_msg.pop("tool_calls", None)
      if message.content:
        messages.append(turn_msg)
      if last_allowed or wrap_up or (message.content and not cut) or nudges == config.MAX_NUDGES:
        await session.log(
            f"=== {role} done ({turn} turns, {executor.calc_runs} calc runs) ==="
        )
        await log_stage_usage(session, role)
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
    # Keep Gemini extra_content / thought_signature from the endpoint dump.
    # Rebuilding tool_calls drops those fields and the next turn gets HTTP 400.
    if not turn_msg.get("tool_calls"):
      turn_msg["tool_calls"] = valid_calls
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
    images = executor.pop_pending_images()
    if images:
      blocks: list[dict[str, Any]] = [{
          "type": "text",
          "text": (
              "Attached image(s) from read_image (inspect callouts, legends,"
              " dimensions, units, and visual layout carefully):"
          ),
      }]
      for img in images:
        blocks.append({
            "type": "text",
            "text": f"Image: {img['path']} ({img['mime']}, {img['size_kb']} KB)",
        })
        blocks.append({
            "type": "image_url",
            "image_url": {"url": img["data_url"], "detail": img["detail"]},
        })
      messages.append({"role": "user", "content": blocks})
      pruned = _prune_old_images(messages, keep=config.MAX_CONTEXT_IMAGES)
      if pruned:
        await session.log(f"{role}: pruned {pruned} older image(s) from context")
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
    if remaining is not None and remaining < config.STOP_BEFORE_SEC + 30:
      await session.log(f"{role}: task clock low ({int(remaining)}s)")
