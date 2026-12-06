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


async def _calc_log_excerpt(session: taskbridge.Session) -> str:
  path = prompts.calc_log_path(session.workdir)
  try:
    text = (await session.read_file(path)).decode("utf-8", "replace")
    return text[:8000] if len(text) > 8000 else text
  except taskbridge.TaskError:
    return f"(missing {path} — worker should create and maintain it)"


def _review_body(
    task: str,
    plan: str,
    summary: str,
    calc_list: str,
    calc_log: str,
    extra: str = "",
) -> str:
  body = (
      f"## Task\n{task}\n\n## Plan\n{plan}\n\n## Engineer summary\n{summary}"
      f"\n\n## Calc scripts on disk\n{calc_list}"
      f"\n\n## Calculation log (log.md)\n{calc_log}"
  )
  return f"{body}\n\n{extra}" if extra else body


async def solve(session: taskbridge.Session) -> str:
  mcp = MCPBridge(session)
  mcp_blurb = await mcp.connect()
  executor = ToolExecutor(session, mcp if mcp.mcp else None)
  read_executor = ToolExecutor(session, None)

  calc_path = prompts.calc_dir(session.workdir)
  try:
    await session.exec(f"mkdir -p {calc_path}")
    await session.write_file(
        prompts.calc_log_path(session.workdir),
        prompts.CALC_LOG_HEADER,
    )
  except taskbridge.TaskError as exc:
    await session.log(f"calc dir/log setup skipped: {exc}")

  total = session.time_left()
  label, _, _ = prompts.match_discipline(session.instruction)
  await session.log(
      f"pipeline start | discipline={label} | calc_dir={calc_path}"
      + (f" | task_clock={int(total // 60)}min" if total else "")
  )

  def until(share: float) -> float:
    return 0 if total is None else total * share

  def time_for(wrap_up: float) -> bool:
    left = session.time_left()
    return left is None or left - wrap_up >= config.MIN_STEP_SEC

  task = session.instruction
  plan = ""

  async def review_context(summary_text: str) -> tuple[str, str, str]:
    calc_list = await _calc_manifest(session, read_executor)
    calc_log = await _calc_log_excerpt(session)
    body = _review_body(task, plan, summary_text, calc_list, calc_log)
    return body, calc_list, calc_log

  async def run_verifier(
      summary_text: str,
      role: str,
      deadline: float,
      extra: str = "",
  ) -> str:
    body, _, _ = await review_context(summary_text)
    return await agent(
        session,
        conversation_system(
            prompts.verifier_system(session.workdir, "", task),
            f"{body}\n\n{extra}" if extra else body,
        ),
        read_only_tools(None),
        deadline,
        read_executor,
        role=role,
    )

  async def run_numerical_verifier(
      summary_text: str,
      role: str,
      deadline: float,
  ) -> str:
    body, _, _ = await review_context(summary_text)
    return await agent(
        session,
        conversation_system(
            prompts.numerical_verifier_system(session.workdir, task),
            body,
        ),
        read_only_tools(None),
        deadline,
        read_executor,
        role=role,
    )

  async def verify_with_numerical(
      summary_text: str,
      role: str,
      deadline: float,
      extra: str = "",
  ) -> str:
    primary = await run_verifier(summary_text, role, deadline, extra)
    if not time_for(config.WRAP_UP_SEC * 2):
      await session.log(f"{role}: skipping numerical pass (low time)")
      return primary
    numerical = await run_numerical_verifier(
        summary_text, f"{role}-numerical", until(config.WRAP_UP_SEC)
    )
    await session.log(f"numerical pass: {numerical[:800]}")
    return prompts.merge_verdicts(primary, numerical)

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
      (
          f"{task}\n\n## Plan\n{plan}\n\n"
          f"Calc log path: `{prompts.calc_log_path(session.workdir)}` (already"
          " created; append after each script run)."
      ),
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

  if time_for(until(config.CHECK_SHARE / 2)):
    await session.log("--- stage: worker self-check ---")
    work.append({"role": "user", "content": prompts.self_check_user(session.workdir)})
    summary = (
        await agent(
            session,
            work,
            worker_tools(mcp if mcp.mcp else None),
            until(config.CHECK_SHARE / 2),
            executor,
            final=True,
            role="worker-selfcheck",
        )
        or summary
    )

  await session.log("--- stage: verifier ---")
  last_verdict = await verify_with_numerical(
      summary, "verifier", until(config.CHECK_SHARE / 2)
  )
  await session.log(f"verdict: {last_verdict[:1200]}")

  constraint_rounds = 0
  while (
      prompts.has_tier1_gaps(last_verdict)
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
    last_verdict = await verify_with_numerical(
        summary,
        "verifier-tier1",
        until(config.WRAP_UP_SEC),
        prompts.tier1_verifier_user_suffix(),
    )
    await session.log(f"tier1 verdict: {last_verdict[:1200]}")

  fixes = 0
  while (
      not prompts.is_verifier_pass(last_verdict)
      and not prompts.has_tier1_gaps(last_verdict)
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
    last_verdict = await verify_with_numerical(
        summary, "verifier", until(config.WRAP_UP_SEC)
    )
    await session.log(f"verdict after fix {fixes}: {last_verdict[:1200]}")

  if (
      config.CONSTRAINT_RECHECK
      and prompts.has_tier1_gaps(last_verdict)
      and time_for(config.WRAP_UP_SEC)
  ):
    last_verdict = await verify_with_numerical(
        summary,
        "verifier-tier1-final",
        config.WRAP_UP_SEC,
        prompts.tier1_verifier_user_suffix(),
    )
    await session.log(f"final tier1 recheck: {last_verdict[:800]}")

  if time_for(config.WRAP_UP_SEC):
    await session.log("--- stage: summarizer ---")
    _, calc_list, calc_log = await review_context(summary)
    summarizer_input = _review_body(task, plan, summary, calc_list, calc_log)
    if last_verdict and not prompts.is_verifier_pass(last_verdict):
      summarizer_input += (
          "\n\n## Reviewer verdict (report in Constraints status)\n"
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