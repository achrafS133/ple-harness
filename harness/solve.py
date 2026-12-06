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


async def _calc_manifest(session: taskbridge.Session, executor: ToolExecutor) -> str:
  try:
    return await executor.list_calc_scripts()
  except taskbridge.TaskError as exc:
    return f"(could not list calc scripts: {exc})"


def _verifier_body(
    task: str,
    plan: str,
    summary: str,
    calc_list: str,
    extra: str = "",
) -> str:
  body = (
      f"## Task\n{task}\n\n## Plan\n{plan}\n\n## Engineer summary\n{summary}"
      f"\n\n## Calc scripts on disk\n{calc_list}"
  )
  return f"{body}\n\n{extra}" if extra else body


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
  label, _, _ = prompts.match_discipline(session.instruction)
  await session.log(
      f"pipeline start | discipline={label} | calc_dir={prompts.calc_dir(session.workdir)}"
      + (f" | task_clock={int(total // 60)}min" if total else "")
  )

  def until(share: float) -> float:
    return 0 if total is None else total * share

  def time_for(wrap_up: float) -> bool:
    left = session.time_left()
    return left is None or left - wrap_up >= config.MIN_STEP_SEC

  task = session.instruction
  plan = ""

  async def run_verifier(
      summary_text: str,
      role: str,
      deadline: float,
      extra: str = "",
  ) -> str:
    calc_list = await _calc_manifest(session, read_executor)
    return await agent(
        session,
        conversation_system(
            prompts.verifier_system(session.workdir, "", task),
            _verifier_body(task, plan, summary_text, calc_list, extra),
        ),
        read_only_tools(None),
        deadline,
        read_executor,
        role=role,
    )

  await session.log("--- stage: planner ---")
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
  await session.log(f"plan preview: {plan[:800]}")

  await session.log("--- stage: worker ---")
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

  await session.log("--- stage: verifier ---")
  last_verdict = await run_verifier(
      summary, "verifier", until(config.CHECK_SHARE / 2)
  )
  await session.log(f"verdict: {last_verdict[:1200]}")

  # Tier 1 must clear before completeness/quality fixes.
  constraint_rounds = 0
  while (
      prompts.has_constraint_gaps(last_verdict)
      and constraint_rounds < config.MAX_CONSTRAINT_FIX_ROUNDS
      and time_for(config.WRAP_UP_SEC)
  ):
    constraint_rounds += 1
    await session.log(f"--- stage: worker constraint-fix {constraint_rounds} ---")
    work.append({
        "role": "user",
        "content": prompts.constraint_only_fix_message(last_verdict),
    })
    summary = (
        await agent(
            session,
            work,
            worker_tools(mcp if mcp.mcp else None),
            config.WRAP_UP_SEC,
            executor,
            final=True,
            role="worker-constraint",
        )
        or summary
    )
    if not time_for(until(config.CHECK_SHARE / 2)):
      break
    last_verdict = await run_verifier(
        summary,
        "verifier-tier1",
        until(config.WRAP_UP_SEC),
        prompts.tier1_verifier_user_suffix(),
    )
    await session.log(f"tier1 verdict: {last_verdict[:1200]}")

  fixes = 0
  while (
      not prompts.is_verifier_pass(last_verdict)
      and not prompts.has_constraint_gaps(last_verdict)
      and fixes < config.MAX_FIX_ROUNDS
      and time_for(config.WRAP_UP_SEC)
  ):
    fixes += 1
    await session.log(f"--- stage: worker fix {fixes} ---")
    work.append({
        "role": "user",
        "content": prompts.general_fix_message(last_verdict),
    })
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
    if not time_for(until(config.CHECK_SHARE / 2)):
      break
    last_verdict = await run_verifier(
        summary, "verifier", until(config.WRAP_UP_SEC)
    )
    await session.log(f"verdict after fix {fixes}: {last_verdict[:1200]}")

  if (
      config.CONSTRAINT_RECHECK
      and prompts.has_constraint_gaps(last_verdict)
      and time_for(config.WRAP_UP_SEC)
  ):
    last_verdict = await run_verifier(
        summary,
        "verifier-tier1-final",
        config.WRAP_UP_SEC,
        prompts.tier1_verifier_user_suffix(),
    )
    await session.log(f"final tier1 recheck: {last_verdict[:800]}")

  if time_for(config.WRAP_UP_SEC):
    await session.log("--- stage: summarizer ---")
    calc_list = await _calc_manifest(session, read_executor)
    summarizer_input = _verifier_body(task, plan, summary, calc_list)
    if last_verdict and not prompts.is_verifier_pass(last_verdict):
      summarizer_input += (
          "\n\n## Reviewer verdict (report accurately in Status)\n"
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
    await session.log("--- pipeline complete ---")
    return final or summary or session.final_message
  await session.log("--- pipeline complete (no summarizer; low time) ---")
  return summary or session.final_message