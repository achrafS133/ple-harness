# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the worker draft nudge and per-stage retry logging."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest
import taskbridge

from harness import agent, config, prompts, solve

NUDGE = "no deliverable has been written or changed"


class _Session:
  def __init__(self, workdir):
    self.workdir = str(workdir)
    self.logs: list[str] = []
    self.final_message = ""
    self.mcp_servers = []
    self.instruction = "Review the brief and write the results to output/results.csv."

  def time_left(self):
    return 21600.0

  async def log(self, message):
    self.logs.append(message)

  async def usage(self, *args, **kwargs):
    return None

  async def write_file(self, path, data, append=False):
    dest = Path(self.workdir, path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = data.encode() if isinstance(data, str) else data
    dest.write_bytes(raw)
    return len(raw)

  async def read_file(self, path):
    try:
      return Path(self.workdir, path).read_bytes()
    except OSError as exc:
      raise taskbridge.TaskError(str(exc)) from exc

  async def exec(self, command, timeout_sec=120):
    proc = subprocess.run(
        ["bash", "-c", command], cwd=self.workdir, capture_output=True,
        text=True, timeout=timeout_sec,
    )
    return {"exit_code": proc.returncode, "output": proc.stdout + proc.stderr}


class _Exec:
  calc_runs = 0

  async def run_tool(self, fn):
    return "ok"

  def pop_pending_images(self):
    return []


def _error(status):
  body = {"error": {"message": "busy"}}
  request = httpx2.Request("POST", "https://example.test/v1/chat/completions")
  response = httpx2.Response(status, request=request, json=body)
  return openai.APIStatusError("busy", response=response, body=body)


def _reply(text="done", tool=None):
  calls = [{"id": "c1", "type": "function", "function": tool}] if tool else None
  dump = {"role": "assistant", "content": text}
  if calls:
    dump["tool_calls"] = calls
  message = SimpleNamespace(
      content=text, tool_calls=calls,
      model_dump=lambda exclude_none=True: dict(dump),
  )
  return SimpleNamespace(
      usage=None, choices=[SimpleNamespace(message=message, finish_reason="stop")]
  )


def _tool(name="bash", **args):
  return _reply("", {"name": name, "arguments": json.dumps(args or {"command": "true"})})


@pytest.fixture
def model(monkeypatch):
  """Script model replies and record the conversation seen on each call."""
  async def _sleep(wait):
    return None

  monkeypatch.setattr(agent.asyncio, "sleep", _sleep)
  monkeypatch.setattr(agent, "jittered_wait", float)
  monkeypatch.setattr(config, "RETRY_WAITS", (5, 15))
  monkeypatch.setattr(config, "OVERLOAD_RETRY_SEC", 0.0)
  monkeypatch.setattr(config, "CACHE_MARK", False)

  def script(outcomes):
    queue, seen = list(outcomes), []

    async def fake_complete(session, create_kwargs, timeout):
      seen.append([dict(m) for m in create_kwargs["messages"]])
      item = queue.pop(0) if len(queue) > 1 else queue[0]
      if isinstance(item, BaseException):
        raise item
      return item

    monkeypatch.setattr(agent, "complete", fake_complete)
    return seen

  return script


def _nudges(messages):
  return [m["content"] for m in messages if NUDGE in str(m.get("content"))]


def _run(session, **kwargs):
  return asyncio.run(agent.agent(
      session, [{"role": "user", "content": "go"}], [], 0, _Exec(), **kwargs
  ))


def _hash(text):
  return hashlib.sha256(text.encode()).hexdigest()


def _check(tmp_path, paths, baselines=None, preexisting=()):
  return asyncio.run(solve._draft_nudge(
      _Session(tmp_path), paths, baselines or {}, set(preexisting), 20
  ))


def test_nudge_turn_is_forty_percent_of_budget():
  assert solve.draft_nudge_turn(50) == 20
  assert solve.draft_nudge_turn(10) == 4
  assert solve.draft_nudge_turn(1) == 1
  assert solve.draft_nudge_turn(0) == 0


def test_worker_prompt_asks_for_early_complete_version():
  text = prompts.worker_system("/app", "", "task")
  assert "complete first version of every" in text
  assert "Improve in place" in text
  assert "never copied from the requirement" in text
  assert "complete first version" in prompts.early_draft_user(["/app/out.csv"])


def test_nudge_when_nothing_written(tmp_path):
  target = str(tmp_path / "output" / "a.csv")
  note = _check(tmp_path, [target])
  assert NUDGE in note and target in note and "now" in note


def test_nudge_when_existing_file_is_unchanged(tmp_path):
  target = tmp_path / "a.csv"
  target.write_text("stub\n")
  (tmp_path / "_work").mkdir()
  (tmp_path / "_work" / "calc.py").write_text("print(1)\n")
  assert NUDGE in _check(tmp_path, [str(target)], {str(target): _hash("stub\n")})


def test_no_nudge_when_one_deliverable_written_or_changed(tmp_path):
  target = tmp_path / "a.csv"
  target.write_text("x\n1\n")
  paths = [str(tmp_path / "b.csv"), str(target)]
  assert _check(tmp_path, paths) == ""
  assert _check(tmp_path, paths, {str(target): _hash("stub\n")}) == ""


def test_paths_added_to_manifest_count(tmp_path):
  (tmp_path / "_work").mkdir()
  (tmp_path / "extra.csv").write_text("x\n1\n")
  (tmp_path / "_work" / "deliverables.json").write_text(
      json.dumps({"deliverables": [{"path": "extra.csv", "mode": "create"}]})
  )
  assert _check(tmp_path, [str(tmp_path / "a.csv")]) == ""


def test_without_known_paths_any_new_file_counts(tmp_path):
  brief = tmp_path / "brief.md"
  brief.write_text("in\n")
  args = ({str(brief): _hash("in\n")}, {str(brief)})
  assert NUDGE in _check(tmp_path, [], *args)
  (tmp_path / "answer.txt").write_text("42\n")
  assert _check(tmp_path, [], *args) == ""


def test_checkpoint_fires_once_after_its_turn(model, tmp_path):
  seen = model([_error(503), _tool(), _tool(), _error(503), _tool(), _tool(), _reply()])
  calls = []

  async def check():
    calls.append(1)
    return NUDGE

  _run(_Session(tmp_path), checkpoint=(2, check))
  # Calls 0 and 3 failed, so the third real turn is call 4.
  assert [len(_nudges(m)) for m in seen] == [0, 0, 0, 1, 1, 1, 1]
  assert len(calls) == 1


def test_checkpoint_silent_when_check_returns_nothing(model, tmp_path):
  seen = model([_tool(), _tool(), _reply()])

  async def check():
    return ""

  _run(_Session(tmp_path), checkpoint=(1, check))
  assert [m["role"] for m in seen[-1]] == ["user", "assistant", "tool", "assistant", "tool"]


def _solve(tmp_path, monkeypatch, model, first):
  monkeypatch.setattr(config, "WORKER_TURN_BUDGET", 10)
  seen = model([_reply("plan"), first, *[_tool()] * 6, _error(503)])
  session = _Session(tmp_path)
  asyncio.run(solve.solve(session))
  return session, seen


def test_pipeline_nudges_idle_worker(tmp_path, monkeypatch, model):
  session, seen = _solve(tmp_path, monkeypatch, model, _tool())
  # seen[0] is the planner; the nudge follows worker turn 4 of 10.
  assert not _nudges(seen[4])
  assert len(_nudges(seen[5])) == 1
  assert "output/results.csv" in _nudges(seen[5])[0]
  assert len(_nudges(seen[-1])) == 1
  assert "stage worker retries: count=2 waited=20.0s" in session.logs


def test_pipeline_skips_nudge_after_draft(tmp_path, monkeypatch, model):
  draft = _tool("write_file", path="output/results.csv", content="a,b\n1,2\n")
  session, seen = _solve(tmp_path, monkeypatch, model, draft)
  assert not _nudges(seen[-1])
  assert any("draft check after 4 turns" in line for line in session.logs)


def test_retries_logged_with_delay_and_stage_total(model, tmp_path):
  model([_error(503), _error(429), _reply(), _reply()])
  session = _Session(tmp_path)
  _run(session, role="worker")
  _run(session, role="verifier")
  retries = [line for line in session.logs if ": retry " in line]
  assert retries[0].startswith("worker: retry 1 after HTTP 503, delay=5.0s, stage_waited=5.0s")
  assert retries[1].startswith("worker: retry 2 after HTTP 429, delay=15.0s, stage_waited=20.0s")
  assert "stage worker retries: count=2 waited=20.0s" in session.logs
  assert "stage verifier retries: count=0 waited=0.0s" in session.logs
