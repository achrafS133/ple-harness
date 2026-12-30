# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for extended 5xx retries and a clean exit during an outage."""

from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MODEL_NAME", "google-cloud/claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "offline-test-key")

import httpx2
import openai
import pytest
import taskbridge

from harness import agent, solve
from harness.stream import StreamCut, is_overloaded


def _error(status: int, message: str = "high demand", headers=None):
  body = {"error": {"message": message}}
  request = httpx2.Request("POST", "https://example.test/v1/chat/completions")
  response = httpx2.Response(status, request=request, json=body, headers=headers or {})
  return openai.APIStatusError(message, response=response, body=body)


def _reply(text="done", tool=None):
  calls = None
  dump = {"role": "assistant", "content": text}
  if tool:
    calls = [{"id": "c1", "type": "function", "function": tool}]
    dump["tool_calls"] = calls
  message = SimpleNamespace(
      content=text,
      tool_calls=calls,
      model_dump=lambda exclude_none=True: dict(dump),
  )
  return SimpleNamespace(
      usage=None,
      choices=[SimpleNamespace(message=message, finish_reason="stop")],
  )


class _Session:
  def __init__(self, workdir="/app", left=21600.0):
    self.workdir = str(workdir)
    self.left = left
    self.logs: list[str] = []
    self.final_message = ""
    self.mcp_servers = []
    self.instruction = "Review the brief and write a design report to output/report.txt."

  def time_left(self):
    return self.left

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
        ["bash", "-c", command],
        cwd=self.workdir,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return {"exit_code": proc.returncode, "output": proc.stdout + proc.stderr}


class _Exec:
  calc_runs = 0

  async def run_tool(self, fn):
    return "ok"

  def pop_pending_images(self):
    return []


@pytest.fixture
def slept(monkeypatch):
  waits: list[float] = []

  async def _sleep(wait):
    waits.append(wait)

  monkeypatch.setattr(agent.asyncio, "sleep", _sleep)
  monkeypatch.setattr(agent, "jittered_wait", float)
  monkeypatch.setattr(agent.config, "RETRY_WAITS", (5, 15, 30, 60, 120))
  monkeypatch.setattr(agent.config, "OVERLOAD_RETRY_SEC", 1800.0)
  monkeypatch.setattr(agent.config, "STREAM", False)
  return waits


def _script(monkeypatch, outcomes):
  calls = []
  queue = list(outcomes)

  async def fake_complete(session, create_kwargs, timeout):
    calls.append(create_kwargs)
    item = queue.pop(0) if len(queue) > 1 else queue[0]
    if isinstance(item, BaseException):
      raise item
    return item

  monkeypatch.setattr(agent, "complete", fake_complete)
  return calls


def _run_agent(session, **kwargs):
  return asyncio.run(agent.agent(
      session, [{"role": "user", "content": "go"}], [], 0, _Exec(), **kwargs
  ))


def test_503_keeps_retrying_past_the_base_schedule(monkeypatch, slept):
  calls = _script(monkeypatch, [_error(503)] * 9 + [_reply("back")])
  assert _run_agent(_Session()) == "back"
  assert len(calls) == 10
  assert slept == [5, 15, 30, 60, 120, 120, 120, 120, 120]


def test_lasting_outage_stops_at_the_budget(monkeypatch, slept):
  _script(monkeypatch, [_error(503)])
  with pytest.raises(agent.ModelUnavailable) as caught:
    _run_agent(_Session(), role="worker", raise_unavailable=True)
  assert 1680 < sum(slept) <= 1800
  assert caught.value.role == "worker"
  assert caught.value.reason == "HTTP 503"


def test_extended_retries_respect_the_task_clock(monkeypatch, slept):
  session = _Session(left=900.0)

  async def _sleep(wait):
    slept.append(wait)
    session.left -= wait

  monkeypatch.setattr(agent.asyncio, "sleep", _sleep)
  _script(monkeypatch, [_error(503)])
  with pytest.raises(agent.ModelUnavailable):
    _run_agent(session, raise_unavailable=True)
  assert sum(slept) > 230
  assert session.left >= agent.config.STOP_BEFORE_SEC + agent.config.MIN_STEP_SEC


def test_zero_retry_after_cannot_spin(monkeypatch, slept):
  calls = _script(monkeypatch, [_error(503, headers={"Retry-After": "0"})])
  with pytest.raises(agent.ModelUnavailable):
    _run_agent(_Session(left=None), raise_unavailable=True)
  assert len(calls) < 100


def test_retries_do_not_use_up_planner_turns(monkeypatch, slept):
  tool = {"name": "read_file", "arguments": "{}"}
  calls = _script(
      monkeypatch, [_error(503)] * 4 + [_reply("", tool), _reply("the plan")]
  )
  assert _run_agent(_Session(), role="planner", max_turns=2) == "the plan"
  assert len(calls) == 6


@pytest.mark.parametrize("status", [400, 401, 404])
def test_permanent_errors_still_raise(monkeypatch, slept, status):
  _script(monkeypatch, [_error(status, "nope")])
  with pytest.raises(openai.APIStatusError):
    _run_agent(_Session(), raise_unavailable=True)
  assert slept == []


def test_overload_classification():
  assert is_overloaded(_error(503))
  assert is_overloaded(StreamCut("mid-stream error: {'status': 'UNAVAILABLE'}"))
  assert not is_overloaded(StreamCut("stream ended without a finish_reason"))
  assert not is_overloaded(_error(429, "overloaded"))


def test_outage_in_planner_exits_cleanly(monkeypatch, slept, tmp_path):
  calls = _script(monkeypatch, [_error(503)])
  text = asyncio.run(solve.solve(_Session(tmp_path)))
  assert "planner stage" in text
  assert "No output files" in text
  assert len(calls) == len(slept) + 1


def test_outage_in_worker_keeps_partial_work(monkeypatch, slept, tmp_path):
  (tmp_path / "brief.md").write_text("input\n")
  tool = {
      "name": "write_file",
      "arguments": '{"path": "output/report.txt", "content": "draft"}',
  }
  _script(monkeypatch, [_reply("plan"), _reply("Draft written.", tool), _error(503)])
  session = _Session(tmp_path)
  text = asyncio.run(solve.solve(session))
  assert text.startswith("Draft written.")
  assert "worker stage" in text
  assert "output/report.txt" in text
  assert "brief.md" not in text
  assert not any("stage: blind auditor" in line for line in session.logs)


@pytest.mark.parametrize("stage", ["auditor", "verifier", "summarizer"])
def test_outage_in_later_stage_keeps_summary(monkeypatch, tmp_path, stage):
  roles = []

  async def fake_agent(session, *args, role="", **kwargs):
    roles.append(role)
    if role == stage:
      raise agent.ModelUnavailable(role, "HTTP 503")
    if role.startswith("worker"):
      await session.write_file("output/report.txt", "report\n")
      return "Worker summary."
    return "plan" if role == "planner" else "PASS"

  monkeypatch.setattr(solve, "run_agent", fake_agent)
  text = asyncio.run(solve.solve(_Session(tmp_path)))
  assert roles[-1] == stage
  assert text.startswith("Worker summary.")
  assert f"{stage} stage" in text
