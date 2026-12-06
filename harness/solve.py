# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Planner → worker → verifier (fix loops) → summarizer pipeline."""

from __future__ import annotations

import taskbridge

from harness import config
from harness import prompts
from harness.agent import agent, conversation_with_mcp
from harness.mcp import MCPBridge
from harness.tools import ToolExecutor, read_only_tools, worker_tools


async def solve(session: taskbridge.Session) -> str:
  mcp = MCPBridge(session)
  mcp_blurb = await mcp.connect()
  executor = ToolExecutor(session, mcp if mcp.mcp else None)

  total = session.time_left()

  def until(share: float) -> float:
    return 0 if total is None else total * share

  def time_for(wrap_up: float) -> bool:
    left = session.time_left()
    return left is None or left - wrap_up >= config.MIN_STEP_SEC

  task = session.instruction

  plan = await agent(
      session,
      conversation_with_mcp(
          prompts.PLANNER,
          session,
          task,
          mcp_blurb,
      ),
      read_only_tools(mcp, allow_mcp=True),
      until(1 - config.PLAN_SHARE),
      executor,
  )
  await session.log(f"plan: {plan[:1000]}")

  work = conversation_with_mcp(
      prompts.WORKER,
      session,
      f"{task}\n\n## Plan\n{plan}",
      mcp_blurb,
  )
  summary = await agent(
      session,
      work,
      worker_tools(mcp if mcp.mcp else None),
      until(config.CHECK_SHARE),
      executor,
      final=True,
  )

  for _ in range(config.MAX_FIX_ROUNDS):
    if not time_for(until(config.CHECK_SHARE / 2)):
      break
    review = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## The engineer's"
        f" summary\n{summary}"
    )
    verdict = await agent(
        session,
        conversation_with_mcp(
            prompts.VERIFIER,
            session,
            review,
            "",
        ),
        read_only_tools(None),
        until(config.CHECK_SHARE / 2),
        ToolExecutor(session, None),
    )
    await session.log(f"verifier: {verdict[:1000]}")
    if verdict.strip("*_. \r\n\t").upper() in ("", "PASS") or not time_for(
        config.WRAP_UP_SEC
    ):
      break
    work.append({
        "role": "user",
        "content": (
            "A reviewer checked your files and found these"
            f" gaps:\n{verdict}\n\nFix them, then reply with your updated"
            " summary."
        ),
    })
    summary = (
        await agent(
            session,
            work,
            worker_tools(mcp if mcp.mcp else None),
            config.WRAP_UP_SEC,
            executor,
            final=True,
        )
        or summary
    )

  if time_for(config.WRAP_UP_SEC):
    summarizer_input = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## Engineer's"
        f" summary\n{summary}"
    )
    final = await agent(
        session,
        conversation_with_mcp(
            prompts.SUMMARIZER,
            session,
            summarizer_input,
            "",
        ),
        read_only_tools(None),
        config.WRAP_UP_SEC,
        ToolExecutor(session, None),
        final=True,
    )
    return final or summary or session.final_message
  return summary or session.final_message