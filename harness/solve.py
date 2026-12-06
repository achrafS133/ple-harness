# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Planner → worker → verifier (fix loops) → summarizer pipeline."""

from __future__ import annotations

import taskbridge

from harness import config
from harness import prompts
from harness.agent import agent, conversation_system
from harness.mcp import MCPBridge
from harness.tools import ToolExecutor, read_only_tools, worker_tools


def _fix_message(verdict: str) -> str:
  lead = (
      "CONSTRAINT GAPS (Tier 1) must be resolved before completeness or polish."
      if prompts.has_constraint_gaps(verdict)
      else "Address the reviewer gaps below in priority order (Tier 1 first)."
  )
  return (
      f"{lead}\n\nReviewer report:\n{verdict}\n\nFix deliverables and re-run"
      " every script under the calc folder until exit code 0. Reply with an"
      " updated summary listing paths, results with units, and script names."
  )


async def solve(session: taskbridge.Session) -> str:
  mcp = MCPBridge(session)
  mcp_blurb = await mcp.connect()
  executor = ToolExecutor(session, mcp if mcp.mcp else None)
  read_executor = ToolExecutor(session, None)

  try:
    await session.exec(f"mkdir -p {prompts.calc_dir(session.workdir)}")
  except taskbridge.TaskError as exc:
    await session.log(f"calc dir setup skipped: {exc}")

  total = session.time_left()
  if total is not None:
    await session.log(
        f"task clock: {int(total // 60)} min; calc dir"
        f" {prompts.calc_dir(session.workdir)}"
    )

  def until(share: float) -> float:
    return 0 if total is None else total * share

  def time_for(wrap_up: float) -> bool:
    left = session.time_left()
    return left is None or left - wrap_up >= config.MIN_STEP_SEC

  async def run_verifier(summary_text: str, role: str, deadline: float) -> str:
    body = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## Engineer summary\n{summary_text}"
    )
    return await agent(
        session,
        conversation_system(
            prompts.verifier_system(session.workdir, "", task),
            body,
        ),
        read_only_tools(None),
        deadline,
        read_executor,
        role=role,
    )

  task = session.instruction

  plan = await agent(
      session,
      conversation_system(
          prompts.planner_system(session.workdir, mcp_blurb, task),
          task,
      ),
      read_only_tools(mcp, allow_mcp=True),
      until(1 - config.PLAN_SHARE),
      executor,
      role="planner",
  )
  await session.log(f"plan: {plan[:1000]}")

  work = conversation_system(
      prompts.worker_system(session.workdir, mcp_blurb, task),
      f"{task}\n\n## Plan\n{plan}",
  )
  summary = await agent(
      session,
      work,
      worker_tools(mcp if mcp.mcp else None),
      until(config.CHECK_SHARE),
      executor,
      final=True,
      role="worker",
  )

  last_verdict = await run_verifier(
      summary, "verifier", until(config.CHECK_SHARE / 2)
  )
  await session.log(f"verifier: {last_verdict[:1000]}")

  fixes = 0
  while (
      not prompts.is_verifier_pass(last_verdict)
      and fixes < config.MAX_FIX_ROUNDS
      and time_for(config.WRAP_UP_SEC)
  ):
    work.append({"role": "user", "content": _fix_message(last_verdict)})
    summary = (
        await agent(
            session,
            work,
            worker_tools(mcp if mcp.mcp else None),
            config.WRAP_UP_SEC,
            executor,
            final=True,
            role="worker-fix",
        )
        or summary
    )
    fixes += 1
    if not time_for(until(config.CHECK_SHARE / 2)):
      break
    last_verdict = await run_verifier(
        summary, "verifier", until(config.WRAP_UP_SEC)
    )
    await session.log(f"verifier (after fix {fixes}): {last_verdict[:1000]}")

  if (
      config.CONSTRAINT_RECHECK
      and prompts.has_constraint_gaps(last_verdict)
      and time_for(config.WRAP_UP_SEC * 2)
  ):
    tier1 = await agent(
        session,
        conversation_system(
            prompts.verifier_system(session.workdir, "", task),
            (
                f"## Task\n{task}\n\n## Plan\n{plan}\n\n## Engineer summary\n"
                f"{summary}\n\nTier 1 only: re-check hard constraints and calc"
                " scripts. Reply PASS or CONSTRAINT GAPS with numbered items."
            ),
        ),
        read_only_tools(None),
        config.WRAP_UP_SEC,
        read_executor,
        role="verifier-tier1",
    )
    await session.log(f"tier-1 recheck: {tier1[:800]}")
    if not prompts.is_verifier_pass(tier1):
      last_verdict = tier1

  if time_for(config.WRAP_UP_SEC):
    summarizer_input = (
        f"## Task\n{task}\n\n## Plan\n{plan}\n\n## Engineer summary\n{summary}"
    )
    if last_verdict and not prompts.is_verifier_pass(last_verdict):
      summarizer_input += (
          "\n\n## Open reviewer notes (disclose honestly in checklist)\n"
          f"{last_verdict}"
      )
    final = await agent(
        session,
        conversation_system(
            prompts.summarizer_system(session.workdir, "", task),
            summarizer_input,
        ),
        read_only_tools(None),
        config.WRAP_UP_SEC,
        read_executor,
        final=True,
        role="summarizer",
    )
    return final or summary or session.final_message
  return summary or session.final_message