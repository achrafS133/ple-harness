# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Planner → worker → gate → auditor → verifier → summarizer pipeline."""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import shlex
import tempfile

import taskbridge

from harness import config
from harness import constraints
from harness import deliverables
from harness import ifc_check
from harness import prompts
from harness.agent import ModelUnavailable, conversation_system, past_stop
from harness.agent import agent as run_agent
from harness.mcp import MCPBridge
from harness.tools import ToolExecutor, read_only_tools, verifier_tools, worker_tools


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


def _done_text(session: taskbridge.Session, *candidates: str) -> str:
  for text in candidates:
    if text:
      return text
  return session.final_message or "(stopped: time is up)"


async def _outage_text(
    session: taskbridge.Session,
    outage: ModelUnavailable,
    summary: str,
    baselines: dict[str, str],
    preexisting: set[str],
) -> str:
  """Final message built without the model after it became unavailable."""
  produced: list[str] = []
  try:
    files = await _task_files(session, session.workdir)
    known = [path for path in files if path in preexisting and path in baselines]
    now = await _sha256sum_paths(session, known)
    produced = [
        path for path in files
        if path not in preexisting
        or (path in now and now[path] != baselines.get(path))
    ]
  except taskbridge.TaskError as exc:
    await session.log(f"could not list produced files: {exc}")
  parts = []
  body = (summary or outage.partial or session.final_message or "").strip()
  if body:
    parts.append(body)
  parts.append(
      f"Work stopped early during the {outage.role} stage because the model"
      f" stayed unavailable ({outage.reason}). Results may be incomplete."
  )
  if produced:
    listed = "\n".join(f"- `{path}`" for path in produced[:50])
    parts.append(f"**Files written or changed**\n{listed}")
  else:
    parts.append("No output files were written or changed.")
  await session.log(
      f"--- pipeline stopped early: model unavailable in {outage.role}"
      f" ({outage.reason}); {len(produced)} file(s) produced ---"
  )
  return "\n\n".join(parts)


async def _list_files(session: taskbridge.Session, root: str, exclude_work: bool) -> str:
  skip = r" -path '*/_work/*' -prune -o" if exclude_work else ""
  result = await session.exec(
      f"find {root}{skip} -type f -print 2>/dev/null | sort | head -n 200 || true"
  )
  lines = [ln for ln in result["output"].splitlines() if ln.strip()]
  return "\n".join(lines) if lines else f"(no files listed under {root})"


async def _snapshot_files(session: taskbridge.Session, root: str) -> set[str]:
  result = await session.exec(
      f"find {root} -type f -print 2>/dev/null | sort || true"
  )
  return {
      posixpath.normpath(ln.strip())
      for ln in result.get("output", "").splitlines()
      if ln.strip()
  }


def _is_work_path(path: str) -> bool:
  return "/_work/" in path.replace("\\", "/") or path.replace("\\", "/").endswith("/_work")


async def _task_files(session: taskbridge.Session, root: str) -> list[str]:
  quoted = shlex.quote(root)
  result = await session.exec(
      f"find {quoted} -path '*/_work/*' -prune -o -type f -print 2>/dev/null | sort || true"
  )
  return [
      posixpath.normpath(ln.strip())
      for ln in result.get("output", "").splitlines()
      if ln.strip() and not _is_work_path(ln.strip())
  ]


async def backup_planner_baseline(
    session: taskbridge.Session,
) -> tuple[list[str], dict[str, str], str]:
  """Copy task files and record hashes before the planner runs."""
  files = await _task_files(session, session.workdir)
  hashes = await _sha256sum_paths(session, files)
  backup = posixpath.join(session.workdir, "_work", "pre_planner_backup")
  await session.exec(f"rm -rf {shlex.quote(backup)} && mkdir -p {shlex.quote(backup)}")
  for path in files:
    rel = posixpath.relpath(path, session.workdir)
    dest = posixpath.join(backup, rel)
    await session.exec(
        f"mkdir -p {shlex.quote(posixpath.dirname(dest))} &&"
        f" cp -a {shlex.quote(path)} {shlex.quote(dest)}"
    )
  return files, hashes, backup


async def restore_planner_workdir(
    session: taskbridge.Session,
    before_files: list[str],
    before_hashes: dict[str, str],
    backup: str,
) -> tuple[list[str], list[str]]:
  """Restore files the planner changed and delete files it created."""
  after_files = await _task_files(session, session.workdir)
  after_hashes = await _sha256sum_paths(session, after_files)
  before_set = set(before_files)
  changed = [
      path for path in before_files
      if after_hashes.get(path) != before_hashes.get(path)
  ]
  created = [path for path in after_files if path not in before_set]
  for path in changed:
    rel = posixpath.relpath(path, session.workdir)
    src = posixpath.join(backup, rel)
    await session.log(f"planner changed {path}; restoring pre-planner copy")
    await session.exec(
        f"mkdir -p {shlex.quote(posixpath.dirname(path))} &&"
        f" cp -a {shlex.quote(src)} {shlex.quote(path)}"
    )
  for path in created:
    await session.log(f"planner created {path}; removing it")
    await session.exec(f"rm -f {shlex.quote(path)}")
  return changed, created


async def _write_manifest(
    session: taskbridge.Session,
    items: list[dict],
) -> str:
  path = deliverables.deliverables_manifest_path(session.workdir)
  payload = deliverables.manifest_payload(session.workdir, items)
  await session.exec(f"mkdir -p {posixpath.dirname(path)}")
  await session.write_file(path, json.dumps(payload, indent=2) + "\n")
  return path


async def _sha256sum_paths(
    session: taskbridge.Session,
    paths: list[str],
) -> dict[str, str]:
  targets = [posixpath.normpath(str(path)) for path in paths if path]
  if not targets:
    return {}
  hashes: dict[str, str] = {}
  for idx in range(0, len(targets), 40):
    chunk = targets[idx : idx + 40]
    try:
      result = await session.exec(deliverables.sha256sum_command(chunk))
    except taskbridge.TaskError:
      continue
    hashes.update(deliverables.parse_sha256sum_output(str(result.get("output") or "")))
  return hashes


async def _attach_modify_hashes(
    session: taskbridge.Session,
    items: list[dict],
    baselines: dict[str, str] | None = None,
) -> list[dict]:
  attached: list[dict] = []
  stored = dict(baselines or {})
  missing = [
      path for path in deliverables.modify_hash_targets(items) if path not in stored
  ]
  if missing:
    stored.update(await _sha256sum_paths(session, missing))
  for item in items:
    row = dict(item)
    row["mode"] = deliverables.normalize_mode(row.get("mode"))
    path = posixpath.normpath(str(row.get("path") or ""))
    if row["mode"] == "modify" and path:
      digest = stored.get(path) or ""
      if digest:
        row["baseline_sha256"] = digest
      else:
        row.pop("baseline_sha256", None)
        await session.log(f"modify baseline missing: {path}")
    attached.append(row)
  return attached


async def _load_manifest_items(session: taskbridge.Session) -> list[dict]:
  path = deliverables.deliverables_manifest_path(session.workdir)
  try:
    payload = json.loads((await session.read_file(path)).decode("utf-8", "replace"))
  except (taskbridge.TaskError, ValueError):
    return []
  items = payload.get("deliverables") if isinstance(payload, dict) else None
  loaded = []
  for item in items or []:
    if not isinstance(item, dict) or not item.get("path"):
      continue
    row = dict(item)
    row["path"] = deliverables.resolve_path(session.workdir, str(row["path"]))
    row["mode"] = deliverables.normalize_mode(row.get("mode"))
    loaded.append(row)
  return loaded


def draft_nudge_turn(budget: int) -> int:
  """Worker turns allowed before the draft check; 0 disables it."""
  if budget <= 0:
    return 0
  return max(1, round(budget * config.DRAFT_NUDGE_SHARE))


async def _draft_nudge(
    session: taskbridge.Session,
    paths: list[str],
    baselines: dict[str, str],
    preexisting: set[str],
    turns: int,
) -> str:
  """Return a nudge when no deliverable has been written or changed yet."""
  targets = [deliverables.resolve_path(session.workdir, path) for path in paths]
  for item in await _load_manifest_items(session):
    if item["path"] not in targets:
      targets.append(item["path"])
  targets = [path for path in targets if not _is_work_path(path)]
  try:
    if targets:
      now = await _sha256sum_paths(session, targets)
      changed = [
          path for path in targets
          if path in now and now[path] != baselines.get(path)
      ]
    else:
      # No known paths: any new or changed file outside `_work` counts.
      files = await _task_files(session, session.workdir)
      now = await _sha256sum_paths(session, [p for p in files if p in baselines])
      changed = [
          path for path in files
          if path not in preexisting
          or (path in now and now[path] != baselines.get(path))
      ]
  except taskbridge.TaskError as exc:
    await session.log(f"worker: draft check skipped ({exc})")
    return ""
  if changed:
    await session.log(
        f"worker: draft check after {turns} turns: {len(changed)} file(s) written"
    )
    return ""
  await session.log(
      f"worker: no deliverable written after {turns} turns; nudging to write now"
  )
  return prompts.draft_nudge_user(targets, turns)


async def _run_gate(session: taskbridge.Session) -> dict:
  manifest_path = deliverables.deliverables_manifest_path(session.workdir)
  script_path = posixpath.join(session.workdir, "_work", "check_deliverables.py")
  try:
    await session.write_file(script_path, deliverables.CONTAINER_CHECK_SCRIPT)
    result = await session.exec(f"python3 {script_path} {manifest_path}")
  except taskbridge.TaskError as exc:
    return {
        "ok": False,
        "status": "unknown",
        "checked": [],
        "failures": [{
            "path": manifest_path,
            "problem": f"gate script failed ({exc})",
            "fix": "rewrite required deliverables and retry the completion gate",
        }],
    }
  output = (result.get("output") or "").strip()
  try:
    report = json.loads(output.splitlines()[-1] if output else "{}")
  except ValueError:
    report = {
        "ok": False,
        "checked": [],
        "failures": [{
            "path": manifest_path,
            "problem": f"gate output was not JSON: {output[:300]}",
            "fix": "repair deliverables so the checker can read them",
        }],
    }
  if result.get("exit_code") not in (0, None) and report.get("ok"):
    report["ok"] = False
  if not report.get("checked"):
    report["ok"] = False
    report["status"] = "unknown"
  elif "status" not in report:
    report["status"] = "pass" if report.get("ok") else "fail"
  if report.get("ok") and ifc_check.ifc_has_mesher():
    await _mesh_ifc_deliverables(session, report)
  return report


async def _mesh_ifc_deliverables(session: taskbridge.Session, report: dict) -> None:
  """Mesh IFC deliverables here when ifcopenshell is installed in the harness."""
  for path in report.get("checked") or []:
    if not str(path).lower().endswith(".ifc"):
      continue
    try:
      data = await session.read_file(path)
    except taskbridge.TaskError:
      continue
    with tempfile.TemporaryDirectory() as tmp:
      local = os.path.join(tmp, "model.ifc")
      with open(local, "wb") as handle:
        handle.write(data)
      found = await asyncio.to_thread(ifc_check.ifc_mesh_issues, local)
    for problem, fix in found:
      report.setdefault("failures", []).append({"path": path, "problem": problem, "fix": fix})
      report["ok"] = False
      report["status"] = "fail"


async def _run_constraint_check(
    session: taskbridge.Session,
    task: str,
    paths: list[str],
) -> dict:
  script_path = posixpath.join(session.workdir, "_work", "check_constraints.py")
  task_path = posixpath.join(session.workdir, "_work", "constraint_task.txt")
  paths_path = posixpath.join(session.workdir, "_work", "constraint_paths.json")
  try:
    source_path = os.path.join(os.path.dirname(__file__), "constraints.py")
    with open(source_path, encoding="utf-8") as handle:
      source = handle.read()
    await session.write_file(script_path, source)
    await session.write_file(task_path, task)
    await session.write_file(paths_path, json.dumps(paths))
    result = await session.exec(
        f"python3 {script_path} {task_path} {paths_path} {session.workdir}"
    )
    output = (result.get("output") or "").strip()
    report = json.loads(output.splitlines()[-1] if output else "{}")
  except (taskbridge.TaskError, OSError, ValueError) as exc:
    return {
        "ok": False,
        "status": "unverified",
        "results": [{
            "constraint": "hard constraints from the task",
            "status": "unverified",
            "evidence": f"constraint checker failed ({exc})",
        }],
        "unverified": [],
        "failures": [],
    }
  measure_path = posixpath.join(session.workdir, "_work", "constraints", "measure.py")
  measurements: list[dict] = []
  try:
    measured = await session.exec(f"python3 {shlex.quote(measure_path)}")
    if measured.get("exit_code") not in (0, None):
      reason = (
          "measure.py crashed: "
          + str(measured.get("output") or f"exit {measured.get('exit_code')}")[:400]
      )
      await session.log(reason)
      return constraints.unverified_report(reason, report)
    payload = constraints.parse_measure_payload(str(measured.get("output") or ""))
    rows = payload.get("results") if isinstance(payload, dict) else payload
    if isinstance(rows, list):
      measurements = [row for row in rows if isinstance(row, dict)]
  except (taskbridge.TaskError, ValueError, IndexError, json.JSONDecodeError) as exc:
    reason = f"measure.py crashed: {exc}"
    await session.log(reason)
    return constraints.unverified_report(reason, report)
  return constraints.merge_measurements(report, measurements)


async def solve(session: taskbridge.Session) -> str:
  mcp = MCPBridge(session)
  mcp_blurb = await mcp.connect()
  executor = ToolExecutor(session, mcp if mcp.mcp else None)
  planner_executor = ToolExecutor(
      session,
      mcp if mcp.mcp else None,
      planner_only=True,
  )
  read_executor = ToolExecutor(session, None, read_only_only=True)
  measure_executor = ToolExecutor(session, None, measure_only=True)
  audit_executor = ToolExecutor(
      session,
      mcp if mcp.read_only_mcp else None,
      read_only_only=True,
      audit_only=True,
  )

  calc_path = prompts.calc_dir(session.workdir)
  try:
    await session.exec(
        f"mkdir -p {calc_path} {posixpath.join(session.workdir, '_work', 'constraints')}"
    )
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

  outage: ModelUnavailable | None = None

  async def agent(*args, **kwargs) -> str:
    """Run one stage; once the model is unavailable, skip every later stage."""
    nonlocal outage
    if outage is not None:
      return ""
    try:
      return await run_agent(*args, **kwargs, raise_unavailable=True)
    except ModelUnavailable as exc:
      outage = exc
      return ""  # callers keep their last complete summary

  def time_for(wrap_up: float) -> bool:
    if outage is not None:
      return False
    left = session.time_left()
    if left is None:
      return True
    return left - wrap_up >= config.MIN_STEP_SEC and not past_stop(session)

  def stop_now() -> bool:
    return outage is not None or past_stop(session)

  task = session.instruction
  plan = ""
  try:
    preexisting = await _snapshot_files(session, session.workdir)
  except taskbridge.TaskError as exc:
    preexisting = set()
    await session.log(f"input snapshot skipped: {exc}")
  preexisting_paths = sorted(preexisting)
  await session.log(f"pre-planner snapshot: {len(preexisting_paths)} path(s)")
  modify_baselines = await _sha256sum_paths(session, preexisting_paths)
  await session.log(f"pre-planner hashes: {len(modify_baselines)} file(s)")
  manifest_items = deliverables.select_deliverables(
      task, plan, session.workdir, preexisting
  )
  trivial = constraints.is_trivial_task(task, len(manifest_items))
  if trivial:
    await session.log("trivial task: extra planner/auditor/verifier stages may be skipped")
  try:
    await _write_manifest(session, manifest_items)
  except taskbridge.TaskError as exc:
    await session.log(f"deliverable manifest setup skipped: {exc}")

  async def review_context(summary_text: str) -> tuple[str, str, str]:
    calc_list = await _calc_manifest(session, read_executor)
    calc_log = await _calc_log_excerpt(session)
    body = _review_body(task, plan, summary_text, calc_list, calc_log)
    checklist = constraints.extract_hard_constraints(task)
    if checklist:
      body += "\n\n## Hard constraint checklist\n" + "\n".join(
          f"- {item}" for item in checklist
      )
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
        verifier_tools(None),
        deadline,
        measure_executor,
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
    if trivial:
      await session.log(f"{role}: skipping extra numerical verifier (trivial task)")
      return primary
    if not time_for(config.WRAP_UP_SEC * 2):
      await session.log(f"{role}: skipping numerical pass (low time)")
      return primary
    numerical = await run_numerical_verifier(
        summary_text, f"{role}-numerical", until(config.WRAP_UP_SEC)
    )
    await session.log(f"numerical pass: {numerical[:800]}")
    return prompts.merge_verdicts(primary, numerical)

  unknown_repairs_used = 0

  async def run_completion_gate(work_messages: list, summary_text: str) -> tuple[str, dict]:
    nonlocal unknown_repairs_used
    report = await _run_gate(session)
    rounds = 0
    while (
        not report.get("ok")
        and rounds < deliverables.completion_repair_budget(report, unknown_repairs_used)
        and not stop_now()
        and time_for(config.WRAP_UP_SEC)
    ):
      rounds += 1
      if report.get("status") == "unknown":
        unknown_repairs_used += 1
      await session.log(
          f"--- stage: completion-repair {rounds} --- "
          f"{len(report.get('failures') or [])} failure(s)"
      )
      work_messages.append({
          "role": "user",
          "content": deliverables.repair_prompt(report),
      })
      summary_text = (
          await agent(
              session,
              work_messages,
              worker_tools(mcp if mcp.mcp else None),
              config.WRAP_UP_SEC,
              executor,
              final=True,
              role="worker-complete",
          )
          or summary_text
      )
      reloaded = await _load_manifest_items(session)
      if reloaded:
        reloaded = deliverables.restore_modify_baselines(
            reloaded, modify_baselines, session.workdir
        )
        reloaded = deliverables.promote_preexisting_outputs(
            reloaded, preexisting, session.workdir
        )
        reloaded = await _attach_modify_hashes(
            session, reloaded, modify_baselines
        )
        for path in deliverables.missing_modify_baselines(reloaded):
          await session.log(f"modify baseline missing: {path}")
        manifest_items[:] = reloaded
        try:
          await _write_manifest(session, manifest_items)
        except taskbridge.TaskError as exc:
          await session.log(f"repaired manifest hash restore skipped: {exc}")
      report = await _run_gate(session)
    await session.log(
        "completion gate: "
        + ("PASS" if report.get("ok") else json.dumps(report.get("failures") or [])[:800])
    )
    return summary_text, report

  if stop_now():
    return _done_text(session)

  planner_backup: tuple[list[str], dict[str, str], str] | None = None
  if trivial:
    await session.log("--- stage: planner skipped (trivial task) ---")
    plan = prompts.fallback_plan(task, session.workdir)
  else:
    try:
      planner_backup = await backup_planner_baseline(session)
    except taskbridge.TaskError as exc:
      await session.log(f"pre-planner backup skipped: {exc}")
    await session.log("--- stage: planner ---")
    plan = await agent(
        session,
        conversation_system(
            prompts.planner_system(session.workdir, mcp_blurb, task),
            task,
        ),
        read_only_tools(mcp, allow_mcp=True),
        until(1 - config.PLAN_SHARE),
        planner_executor,
        role="planner",
        max_turns=config.PLANNER_MAX_TURNS,
        last_turn_prompt=(
            "This is your last planner turn. Do not call tools. Reply with the"
            " final plan and the fenced JSON deliverables list."
        ),
    )
    if not (plan or "").strip():
      plan = prompts.fallback_plan(task, session.workdir)
      await session.log("planner returned an empty plan; using fallback plan")
    if planner_backup is not None:
      try:
        await restore_planner_workdir(session, *planner_backup)
      except taskbridge.TaskError as exc:
        await session.log(f"planner file restore skipped: {exc}")
    await session.log(f"plan preview: {plan[:800]}")
  manifest_items = deliverables.select_deliverables(
      task, plan, session.workdir, preexisting
  )
  try:
    await _write_manifest(session, manifest_items)
    await session.log(
        f"deliverable manifest: {len(manifest_items)} path(s) in"
        f" {deliverables.deliverables_manifest_path(session.workdir)}"
    )
  except taskbridge.TaskError as exc:
    await session.log(f"deliverable manifest update skipped: {exc}")

  if outage is not None:
    return await _outage_text(session, outage, "", modify_baselines, preexisting)
  if stop_now():
    return _done_text(session, plan)

  manifest_items = deliverables.exclude_preexisting(
      manifest_items, preexisting, task
  )
  manifest_items = await _attach_modify_hashes(
      session, manifest_items, modify_baselines
  )
  for item in manifest_items:
    path = posixpath.normpath(str(item.get("path") or ""))
    digest = str(item.get("baseline_sha256") or "")
    if path and digest:
      modify_baselines[path] = digest
  try:
    await _write_manifest(session, manifest_items)
  except taskbridge.TaskError as exc:
    await session.log(f"pre-worker manifest update skipped: {exc}")

  await session.log("--- stage: worker ---")
  draft_paths = [str(item.get("path")) for item in manifest_items]
  work = conversation_system(
      prompts.worker_system(session.workdir, mcp_blurb, task),
      (
          f"{task}\n\n## Plan\n{plan}\n\n"
          f"{prompts.early_draft_user(draft_paths)}\n\n"
          f"Calc log path: `{prompts.calc_log_path(session.workdir)}` (already"
          " created; append after each script run)."
      ),
  )
  nudge_turn = draft_nudge_turn(config.WORKER_TURN_BUDGET)

  async def draft_check() -> str:
    return await _draft_nudge(
        session, draft_paths, modify_baselines, preexisting, nudge_turn
    )

  summary = await agent(
      session,
      work,
      worker_tools(mcp if mcp.mcp else None),
      until(config.CHECK_SHARE),
      executor,
      final=True,
      role="worker",
      checkpoint=(nudge_turn, draft_check) if nudge_turn else None,
  )

  if time_for(until(config.CHECK_SHARE / 2)) and not stop_now():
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

  if not stop_now():
    await session.log("--- stage: deliverable gate (pre-audit) ---")
    summary, gate_report = await run_completion_gate(work, summary)
  else:
    gate_report = {"ok": False, "failures": []}

  last_verdict = ""
  skip_polish = False
  if trivial:
    await session.log("--- stage: blind auditor skipped (trivial task) ---")
  elif not stop_now() and time_for(config.WRAP_UP_SEC):
    await session.log("--- stage: blind auditor ---")
    source_list = await _list_files(session, session.workdir, exclude_work=True)
    deliverable_list = "\n".join(
        f"- {item.get('path')}" for item in manifest_items
    ) or "(none parsed; inspect files named in the task)"
    # Fresh context: no worker trace, plan, or log.md.
    audit_messages = conversation_system(
        prompts.auditor_system(
            session.workdir,
            (
                "\n\nRead-only task MCP inspection tools are available."
                if mcp.read_only_mcp
                else ""
            ),
        ),
        prompts.auditor_user(task, deliverable_list, source_list),
    )
    last_verdict = await agent(
        session,
        audit_messages,
        read_only_tools(
            mcp if mcp.read_only_mcp else None,
            allow_mcp=bool(mcp.read_only_mcp),
            read_only_only=True,
        ),
        until(config.CHECK_SHARE / 2),
        audit_executor,
        role="auditor",
    )
    await session.log(f"auditor verdict: {last_verdict[:1200]}")
    audit_rounds = 0
    while (
        prompts.has_tier1_gaps(last_verdict)
        and audit_rounds < config.MAX_AUDIT_REPAIR_ROUNDS
        and time_for(config.WRAP_UP_SEC)
        and not stop_now()
    ):
      audit_rounds += 1
      await session.log(f"--- stage: worker audit-fix {audit_rounds} ---")
      work.append({
          "role": "user",
          "content": prompts.audit_fix_message(last_verdict),
      })
      summary = (
          await agent(
              session,
              work,
              worker_tools(mcp if mcp.mcp else None),
              config.WRAP_UP_SEC,
              executor,
              final=True,
              role="worker-audit",
          )
          or summary
      )
      if stop_now() or not time_for(config.WRAP_UP_SEC):
        break
      audit_messages = conversation_system(
          prompts.auditor_system(session.workdir, ""),
          prompts.auditor_user(task, deliverable_list, source_list),
      )
      last_verdict = await agent(
          session,
          audit_messages,
          read_only_tools(None),
          config.WRAP_UP_SEC,
          audit_executor,
          role="auditor-recheck",
      )
      await session.log(f"auditor recheck: {last_verdict[:800]}")

  if not stop_now() and time_for(config.WRAP_UP_SEC):
    await session.log("--- stage: deliverable gate (pre-verifier) ---")
    gate_report = await _run_gate(session)
    if not gate_report.get("ok"):
      summary, gate_report = await run_completion_gate(work, summary)
    await session.log("--- stage: verifier ---")
    verifier_verdict = await verify_with_numerical(
        summary, "verifier", until(config.CHECK_SHARE / 2)
    )
    await session.log(f"verdict: {verifier_verdict[:1200]}")
    last_verdict = (
        prompts.merge_verdicts(last_verdict, verifier_verdict)
        if last_verdict
        else verifier_verdict
    )

  constraint_report = {"ok": False, "status": "unverified", "results": []}
  if not stop_now():
    constraint_report = await _run_constraint_check(
        session, task, [str(item.get("path")) for item in manifest_items]
    )
    await session.log(constraints.constraint_report_text(constraint_report)[:1200])
    if constraint_report.get("failures"):
      last_verdict = (
          (last_verdict + "\n" if last_verdict else "")
          + constraints.constraint_gaps_block(constraint_report)
      )
    elif constraint_report.get("unverified") and time_for(config.WRAP_UP_SEC):
      await session.log("--- stage: verifier follow-up for unverified constraints ---")
      last_verdict = await run_verifier(
          summary,
          "verifier-unverified",
          until(config.WRAP_UP_SEC),
          "Measure every unverified hard constraint from the reopened"
          " deliverable. Do not mark an unmeasured item as passed.\n"
          + constraints.constraint_report_text(constraint_report),
      )
      constraint_report = await _run_constraint_check(
          session, task, [str(item.get("path")) for item in manifest_items]
      )
      await session.log(constraints.constraint_report_text(constraint_report)[:1200])
      if constraint_report.get("failures"):
        last_verdict = (
            (last_verdict + "\n" if last_verdict else "")
            + constraints.constraint_gaps_block(constraint_report)
        )

  skip_polish = (
      deliverables.gate_allows_early_exit(gate_report)
      and prompts.is_verifier_pass(last_verdict)
      and not prompts.has_tier1_gaps(last_verdict)
      and not constraint_report.get("failures")
  )
  if skip_polish:
    await session.log(
        "early-exit: deliverable gate and Tier-1 verification passed;"
        " skipping optional polish rounds"
    )

  constraint_rounds = 0
  while (
      prompts.has_tier1_gaps(last_verdict)
      and constraint_rounds < config.MAX_CONSTRAINT_FIX_ROUNDS
      and time_for(config.WRAP_UP_SEC)
      and not stop_now()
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
    if not time_for(until(config.CHECK_SHARE / 2)) or stop_now():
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
      not skip_polish
      and not prompts.is_verifier_pass(last_verdict)
      and not prompts.has_tier1_gaps(last_verdict)
      and fixes < config.MAX_FIX_ROUNDS
      and time_for(config.WRAP_UP_SEC)
      and not stop_now()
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
    if not time_for(until(config.CHECK_SHARE / 2)) or stop_now():
      break
    last_verdict = await verify_with_numerical(
        summary, "verifier", until(config.WRAP_UP_SEC)
    )
    await session.log(f"verdict after fix {fixes}: {last_verdict[:1200]}")

  if (
      config.CONSTRAINT_RECHECK
      and prompts.has_tier1_gaps(last_verdict)
      and time_for(config.WRAP_UP_SEC)
      and not stop_now()
  ):
    last_verdict = await verify_with_numerical(
        summary,
        "verifier-tier1-final",
        config.WRAP_UP_SEC,
        prompts.tier1_verifier_user_suffix(),
    )
    await session.log(f"final tier1 recheck: {last_verdict[:800]}")

  if not stop_now():
    await session.log("--- stage: deliverable gate (pre-done) ---")
    summary, gate_report = await run_completion_gate(work, summary)

  constraint_report = {"ok": False, "status": "unverified", "results": []}
  if not stop_now():
    await session.log("--- stage: reopen deliverables and check constraints ---")
    constraint_report = await _run_constraint_check(
        session, task, [str(item.get("path")) for item in manifest_items]
    )
    await session.log(constraints.constraint_report_text(constraint_report)[:1200])
    if constraint_report.get("failures"):
      last_verdict = (
          (last_verdict + "\n" if last_verdict else "")
          + constraints.constraint_gaps_block(constraint_report)
      )

  if time_for(config.WRAP_UP_SEC) and not stop_now():
    await session.log("--- stage: summarizer ---")
    _, calc_list, calc_log = await review_context(summary)
    summarizer_input = _review_body(task, plan, summary, calc_list, calc_log)
    if last_verdict and not prompts.is_verifier_pass(last_verdict):
      summarizer_input += (
          "\n\n## Reviewer verdict (report in Constraints status)\n"
          f"{last_verdict}"
      )
    if not gate_report.get("ok"):
      summarizer_input += (
          "\n\n## Deliverable gate\n"
          + json.dumps(gate_report.get("failures") or [], indent=2)
      )
    summarizer_input += (
        "\n\n## Hard constraint check (unverified is not a pass)\n"
        + constraints.constraint_report_text(constraint_report)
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
    if outage is not None:
      return await _outage_text(
          session, outage, summary, modify_baselines, preexisting
      )
    await session.log("--- pipeline complete ---")
    return _done_text(session, final, summary)
  if outage is not None:
    return await _outage_text(
        session, outage, summary, modify_baselines, preexisting
    )
  await session.log("--- pipeline complete (no summarizer; low time) ---")
  return _done_text(session, summary)
