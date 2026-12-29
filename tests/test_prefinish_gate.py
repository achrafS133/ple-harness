# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for snapshot promotion, planner guards, IFC checks, constraints, quota, and stage skips."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MODEL_NAME", "google-cloud/claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "offline-test-key")

import httpx2
import openai
import pytest

from harness import agent
from harness.agent import log_stage_usage
from harness.constraints import (
    check_hard_constraints,
    extract_hard_constraints,
    is_trivial_task,
)
from harness.deliverables import evaluate_manifest, select_deliverables
from harness.tools import ToolExecutor, planner_bash_error


def _write(path: Path, data: str) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(data, encoding="utf-8")


def _ifc(body: str) -> str:
  return (
      "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
      f"DATA;\n{body}\nENDSEC;\nEND-ISO-10303-21;\n"
  )


def test_listed_preexisting_output_becomes_modify_and_must_change(tmp_path: Path):
  existing = tmp_path / "inputs" / "schedule.csv"
  _write(existing, "item,qty\nbeam,2\n")
  plan = """
```json
{"deliverables": [{"path": "inputs/schedule.csv", "mode": "create"}]}
```
"""
  items = select_deliverables(
      "Correct the provided workbook.",
      plan,
      str(tmp_path),
      {str(existing)},
  )
  assert items[0]["mode"] == "modify"
  items[0]["baseline_sha256"] = __import__(
      "harness.deliverables", fromlist=["file_sha256"]
  ).file_sha256(str(existing))
  report = evaluate_manifest({"deliverables": items})
  assert report["ok"] is False
  assert any("unchanged" in item["problem"] for item in report["failures"])
  existing.write_text("item,qty\nbeam,3\n", encoding="utf-8")
  changed = evaluate_manifest({"deliverables": items})
  assert changed["ok"] is True, changed


def test_planner_tools_block_writes_and_turn_cap_is_configured():
  from harness import config

  assert planner_bash_error("cat docs/readme.txt") == ""
  blocked = planner_bash_error("echo out > output/model.ifc")
  assert blocked.startswith("error:")
  assert config.PLANNER_MAX_TURNS >= 1

  class _Session:
    workdir = "/app/files/task"

    async def write_file(self, path, content):
      raise AssertionError("planner must not write files")

  executor = ToolExecutor(_Session(), planner_only=True)
  result = asyncio.run(
      executor.run_tool({
          "name": "write_file",
          "arguments": '{"path": "output/model.ifc", "content": "x"}',
      })
  )
  assert "read-only" in result


def test_ifc_detects_malformed_number_undefined_ref_and_duplicate_id(tmp_path: Path):
  bad_num = tmp_path / "bad_num.ifc"
  _write(bad_num, _ifc("#1=IFCCARTESIANPOINT((8.0.,0.,0.));"))
  report = evaluate_manifest({"deliverables": [{"path": str(bad_num)}]})
  assert report["ok"] is False
  assert any("malformed number" in item["problem"] for item in report["failures"])

  missing = tmp_path / "missing.ifc"
  _write(missing, _ifc("#1=IFCPROJECT('guid',$,'site',$,$,$,$,#9,$);"))
  report = evaluate_manifest({"deliverables": [{"path": str(missing)}]})
  assert any("undefined reference" in item["problem"] for item in report["failures"])

  dup = tmp_path / "dup.ifc"
  _write(
      dup,
      _ifc("#1=IFCPROJECT('guid',$,'site',$,$,$,$,$,$);\n#1=IFCSITE('guid',$,'pad',$,$,$,$,$,$);"),
  )
  report = evaluate_manifest({"deliverables": [{"path": str(dup)}]})
  assert any("duplicate id" in item["problem"] for item in report["failures"])


def test_constraint_check_reopens_file_and_marks_unchecked_unverified(tmp_path: Path):
  path = tmp_path / "output" / "summary.csv"
  _write(path, "height_m,4.2\n")
  task = "The height must not exceed 5.0. Members shall not intersect."
  assert extract_hard_constraints(task)
  report = check_hard_constraints(task, [str(path)])
  statuses = {row["constraint"]: row["status"] for row in report["results"]}
  assert any(status == "pass" for status in statuses.values())
  assert any(status == "unverified" for status in statuses.values())
  assert report["status"] != "pass"
  assert report["ok"] is False

  _write(path, "height_m,6.5\n")
  failed = check_hard_constraints("The height must not exceed 5.0.", [str(path)])
  assert failed["status"] == "fail"


class _QuotaSession:
  def __init__(self, left=600.0):
    self.logs: list[str] = []
    self._left = left

  def time_left(self):
    return self._left

  async def log(self, message: str) -> None:
    self.logs.append(message)


def _status_error(status: int, body: dict) -> openai.APIStatusError:
  request = httpx2.Request("POST", "https://example.test/v1/chat/completions")
  response = httpx2.Response(status, request=request, json=body)
  return openai.APIStatusError(
      body.get("error", {}).get("message") or f"HTTP {status}",
      response=response,
      body=body,
  )


@pytest.fixture
def no_sleep(monkeypatch):
  async def _sleep(_wait):
    return None

  monkeypatch.setattr(agent.asyncio, "sleep", _sleep)
  monkeypatch.setattr(agent.config, "RETRY_WAITS", (5, 15))
  monkeypatch.setattr(agent.config, "STREAM", True)


def test_daily_quota_429_stops_without_retry(monkeypatch, no_sleep):
  calls = {"n": 0}

  async def fake_create(**_kwargs):
    calls["n"] += 1
    raise _status_error(429, {"error": {"message": "You exceeded your current quota, daily limit"}})

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _QuotaSession()
  with pytest.raises(openai.APIStatusError):
    asyncio.run(
        agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
    )
  assert calls["n"] == 1
  assert any(line == "quota exhausted" or "quota exhausted" in line for line in session.logs)


def test_retry_delay_longer_than_remaining_time_stops(monkeypatch, no_sleep):
  calls = {"n": 0}

  async def fake_create(**_kwargs):
    calls["n"] += 1
    raise _status_error(429, {"error": {"message": "rate limited"}})

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  monkeypatch.setattr(agent, "jittered_wait", lambda wait: 30.0)
  session = _QuotaSession(left=10.0)
  with pytest.raises(openai.APIStatusError):
    asyncio.run(
        agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
    )
  assert calls["n"] == 1
  assert any("quota exhausted" in line for line in session.logs)


def test_trivial_task_skip_heuristic_and_stage_usage_log():
  assert is_trivial_task("Write output/hello.txt with the word ready.", 1) is True
  assert is_trivial_task(
      "The clearance must be at least 2.0 m and members shall not intersect.",
      1,
  ) is False

  class _Session:
    def __init__(self):
      self.logs: list[str] = []
      self.stage_usage = {
          "planner": {"requests": 2, "input_tokens": 11, "output_tokens": 7}
      }

    async def log(self, message: str) -> None:
      self.logs.append(message)

  session = _Session()
  asyncio.run(log_stage_usage(session, "planner"))
  assert session.logs == ["stage planner: requests=2 tokens_in=11 tokens_out=7"]


def test_agent_honors_max_turns(monkeypatch):
  calls = {"n": 0}

  async def fake_complete(session, create_kwargs, timeout):
    calls["n"] += 1
    message = SimpleNamespace(
        content="",
        tool_calls=[{
            "id": "c1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
        }],
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
            }],
        },
    )
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
    )

  class _Session:
    final_message = ""

    def time_left(self):
      return 600.0

    async def log(self, message: str) -> None:
      return None

    async def usage(self, *args, **kwargs) -> None:
      return None

  class _Exec:
    calc_runs = 0

    async def run_tool(self, fn):
      return "ok"

    def pop_pending_images(self):
      return []

  monkeypatch.setattr(agent, "complete", fake_complete)
  monkeypatch.setattr(agent.config, "STREAM", False)
  text = asyncio.run(
      agent.agent(
          _Session(),
          [{"role": "user", "content": "plan"}],
          [],
          0,
          _Exec(),
          role="planner",
          max_turns=2,
      )
  )
  assert calls["n"] == 2
  assert text == ""
