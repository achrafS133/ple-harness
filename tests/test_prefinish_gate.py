# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for snapshot promotion, planner guards, IFC checks, constraints, quota, and stage skips."""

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

from harness import agent
from harness.agent import log_stage_usage
from harness.constraints import (
    check_hard_constraints,
    constraint_gaps_block,
    constraint_report_text,
    extract_hard_constraints,
    is_trivial_task,
    merge_measurements,
    parse_measure_payload,
)
from harness.prompts import fallback_plan, has_tier1_gaps
from harness.stream import is_daily_quota, retry_delay_seconds
from harness.deliverables import evaluate_manifest, select_deliverables
from harness.solve import _run_constraint_check, backup_planner_baseline, restore_planner_workdir
from harness.tools import ToolExecutor, planner_bash_error


def _write(path: Path, data: str) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(data, encoding="utf-8")


def _ifc(body: str) -> str:
  return (
      "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\n"
      "FILE_NAME('m','',(''),(''),'','','');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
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
  assert planner_bash_error("find . -type f 2>/dev/null") == ""
  assert planner_bash_error("python3 -c \"print(open('docs/readme.txt').read())\"") == ""
  blocked = planner_bash_error("echo out > output/model.ifc")
  assert blocked.startswith("error:")
  assert planner_bash_error("sed -i 's/a/b/' output/model.ifc").startswith("error:")
  assert planner_bash_error("sed -n -i 's/a/b/' output/model.ifc").startswith("error:")
  assert planner_bash_error("sed --in-place 's/a/b/' output/model.ifc").startswith("error:")
  assert planner_bash_error("sed -n 's/a/b/p' docs/readme.txt") == ""
  assert planner_bash_error("python3 build.py").startswith("error:")
  assert planner_bash_error("python3 scripts/build.py").startswith("error:")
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

  quoted = tmp_path / "quoted.ifc"
  _write(
      quoted,
      _ifc("#1=IFCPROJECT('guid',$,'see #9 and 8.0.',$,$,$,$,$,$);\n/* #8= and 8.0. */\n#2=IFCSITE('guid',$,'pad',$,$,$,$,$,$);"),
  )
  quoted_report = evaluate_manifest({"deliverables": [{"path": str(quoted)}]})
  assert quoted_report["ok"] is True, quoted_report


def test_constraint_check_reopens_file_and_marks_unchecked_unverified(tmp_path: Path):
  path = tmp_path / "output" / "summary.csv"
  _write(path, "height_m,4.2\n")
  task = "The height must not exceed 5.0. Members shall not intersect."
  assert extract_hard_constraints(task)
  report = check_hard_constraints(task, [str(path)])
  assert report["results"]
  assert all(row["status"] == "unverified" for row in report["results"])
  assert report["status"] == "unverified"
  assert report["ok"] is False
  assert not any(row["status"] in {"pass", "fail"} for row in report["results"])

  measured = merge_measurements(
      report,
      [{
          "constraint": report["results"][0]["constraint"],
          "status": "fail",
          "evidence": "script measured 6.5",
      }],
  )
  assert measured["failures"]
  assert any(row["status"] == "unverified" for row in measured["results"])

  brief = tmp_path / "inputs" / "brief.md"
  _write(brief, "The slab thickness must be at least 0.2 m.\n")
  brief_report = check_hard_constraints(
      "Read inputs/brief.md and write output/summary.csv.",
      [str(path)],
      str(tmp_path),
  )
  assert any("slab thickness" in row["constraint"] for row in brief_report["results"])
  assert all(row["status"] == "unverified" for row in brief_report["results"])
  assert not any(row["status"] in {"pass", "fail"} for row in brief_report["results"])


def test_unverified_constraints_do_not_count_as_tier1_gaps(tmp_path: Path):
  path = tmp_path / "output" / "summary.csv"
  _write(path, "height_m,4.2\n")
  report = check_hard_constraints(
      "The height must not exceed 5.0.",
      [str(path)],
  )
  text = constraint_report_text(report)
  assert report["unverified"]
  assert not report["failures"]
  assert constraint_gaps_block(report) == ""
  assert has_tier1_gaps(text) is False
  failed = merge_measurements(
      report,
      [{
          "constraint": report["results"][0]["constraint"],
          "status": "fail",
          "evidence": "script measured 6.5",
      }],
  )
  gaps = constraint_gaps_block(failed)
  assert gaps.startswith("CONSTRAINT GAPS:")
  assert has_tier1_gaps(gaps) is True


def test_paraphrased_measure_failure_starts_fix_round(tmp_path: Path):
  path = tmp_path / "output" / "summary.csv"
  _write(path, "height_m,6.5\n")
  report = check_hard_constraints("The height must not exceed 5.0.", [str(path)])
  merged = merge_measurements(
      report,
      [{
          "constraint": "peak height is over the stated limit",
          "status": "fail",
          "evidence": "reopened file shows 6.5",
      }],
  )
  assert any(
      row["constraint"] == "peak height is over the stated limit"
      for row in merged["failures"]
  )
  last_verdict = "PASS\n" + constraint_gaps_block(merged)
  assert has_tier1_gaps(last_verdict) is True
  pretty = """
{
  "results": [
    {
      "constraint": "peak height is over the stated limit",
      "status": "fail",
      "evidence": "reopened file shows 6.5"
    }
  ]
}
"""
  payload = parse_measure_payload(pretty)
  assert payload["results"][0]["status"] == "fail"


class _LocalSession:
  def __init__(self, workdir: Path):
    self.workdir = str(workdir)
    self.logs: list[str] = []

  async def log(self, message: str) -> None:
    self.logs.append(message)

  async def write_file(self, path: str, data) -> int:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = data.encode("utf-8") if isinstance(data, str) else data
    dest.write_bytes(raw)
    return len(raw)

  async def exec(self, command: str, timeout_sec: int = 120) -> dict:
    proc = subprocess.run(
        ["bash", "-lc", command],
        cwd=self.workdir,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return {
        "exit_code": proc.returncode,
        "output": (proc.stdout or "") + (proc.stderr or ""),
    }


def test_measure_script_crash_logs_and_reports_unverified(tmp_path: Path):
  session = _LocalSession(tmp_path)
  out = tmp_path / "output" / "summary.csv"
  _write(out, "height_m,4.2\n")
  measure = tmp_path / "_work" / "constraints" / "measure.py"
  _write(measure, "raise SystemExit('boom')\n")
  report = asyncio.run(
      _run_constraint_check(
          session,
          "The height must not exceed 5.0.",
          [str(out)],
      )
  )
  assert report["status"] == "unverified"
  assert not report["failures"]
  assert all(row["status"] == "unverified" for row in report["results"])
  assert any("measure.py crashed" in line for line in session.logs)


def test_planner_hash_restore_reverts_changed_and_new_files(tmp_path: Path):
  session = _LocalSession(tmp_path)
  original = tmp_path / "inputs" / "brief.md"
  _write(original, "keep me\n")
  before_files, before_hashes, backup = asyncio.run(backup_planner_baseline(session))
  original.write_text("changed by planner\n", encoding="utf-8")
  created = tmp_path / "output" / "scratch.txt"
  _write(created, "new file\n")
  changed, new = asyncio.run(
      restore_planner_workdir(session, before_files, before_hashes, backup)
  )
  assert original.read_text(encoding="utf-8") == "keep me\n"
  assert not created.exists()
  assert any(path.endswith("brief.md") for path in changed)
  assert any(path.endswith("scratch.txt") for path in new)
  assert any("planner changed" in line for line in session.logs)
  assert any("planner created" in line for line in session.logs)


class _QuotaSession:
  def __init__(self, left=600.0):
    self.logs: list[str] = []
    self._left = left

  def time_left(self):
    return self._left

  async def log(self, message: str) -> None:
    self.logs.append(message)


def _status_error(status: int, body: dict, headers: dict | None = None) -> openai.APIStatusError:
  request = httpx2.Request("POST", "https://example.test/v1/chat/completions")
  response = httpx2.Response(status, request=request, json=body, headers=headers or {})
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
    raise _status_error(429, {"error": {"message": "Quota exceeded for quota metric PerDay"}})

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _QuotaSession()
  with pytest.raises(openai.APIStatusError):
    asyncio.run(
        agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
    )
  assert calls["n"] == 1
  assert any(line == "quota exhausted" or "quota exhausted" in line for line in session.logs)


def test_daily_word_429_stops_without_retry(monkeypatch, no_sleep):
  calls = {"n": 0}

  async def fake_create(**_kwargs):
    calls["n"] += 1
    raise _status_error(429, {"error": {"message": "You exceeded your daily quota"}})

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _QuotaSession()
  with pytest.raises(openai.APIStatusError):
    asyncio.run(
        agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
    )
  assert calls["n"] == 1
  assert any("quota exhausted" in line for line in session.logs)
  daily = _status_error(429, {"error": {"message": "daily quota exceeded"}})
  assert is_daily_quota(daily) is True


def test_retry_delay_longer_than_remaining_time_stops(monkeypatch, no_sleep):
  calls = {"n": 0}

  async def fake_create(**_kwargs):
    calls["n"] += 1
    raise _status_error(
        429,
        {"error": {"message": "rate limited"}},
        headers={"Retry-After": "30"},
    )

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _QuotaSession(left=10.0)
  with pytest.raises(openai.APIStatusError):
    asyncio.run(
        agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
    )
  assert calls["n"] == 1
  assert any("quota exhausted" in line for line in session.logs)
  delayed = _status_error(
      429,
      {"error": {"message": "rate limited"}},
      headers={"Retry-After": "30"},
  )
  assert is_daily_quota(delayed, remaining_time=10.0) is True
  assert is_daily_quota(delayed, remaining_time=60.0) is False


def test_per_minute_and_resource_exhausted_429s_are_retried(monkeypatch, no_sleep):
  calls = {"n": 0}

  async def fake_create(**_kwargs):
    calls["n"] += 1
    if calls["n"] == 1:
      raise _status_error(
          429,
          {"error": {"message": "Quota exceeded for quota metric PerMinute"}},
      )
    if calls["n"] == 2:
      raise _status_error(
          429,
          {"error": {"status": "RESOURCE_EXHAUSTED", "message": "RESOURCE_EXHAUSTED"}},
      )
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="after-retry"),
            finish_reason="stop",
        )],
    )

  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  monkeypatch.setattr(agent.config, "STREAM", False)
  session = _QuotaSession()
  reply = asyncio.run(
      agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
  )
  assert calls["n"] == 3
  assert reply.choices[0].message.content == "after-retry"
  minute = _status_error(429, {"error": {"message": "limit PerMinute"}})
  generic = _status_error(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})
  assert is_daily_quota(minute) is False
  assert is_daily_quota(generic) is False


def test_retry_after_and_retrydelay_are_parsed():
  header_exc = _status_error(
      429,
      {"error": {"message": "rate limited"}},
      headers={"Retry-After": "7"},
  )
  assert retry_delay_seconds(header_exc) == 7
  body_exc = _status_error(
      429,
      {"error": {"details": [{"retryDelay": "12s"}]}},
  )
  assert retry_delay_seconds(body_exc) == 12
  info_exc = _status_error(
      429,
      {"error": {"details": [{
          "@type": "type.googleapis.com/google.rpc.RetryInfo",
          "retryDelay": "9s",
      }]}},
  )
  assert retry_delay_seconds(info_exc) == 9


def test_per_minute_429_waits_server_retry_delay(monkeypatch):
  calls = {"n": 0}
  waits: list[float] = []

  async def fake_sleep(wait):
    waits.append(wait)

  async def fake_create(**_kwargs):
    calls["n"] += 1
    if calls["n"] == 1:
      raise _status_error(
          429,
          {"error": {"message": "Quota exceeded for quota metric PerMinute"}},
          headers={"Retry-After": "7"},
      )
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="after-wait"),
            finish_reason="stop",
        )],
    )

  monkeypatch.setattr(agent.asyncio, "sleep", fake_sleep)
  monkeypatch.setattr(agent.config, "RETRY_WAITS", (5, 15))
  monkeypatch.setattr(agent.config, "STREAM", False)
  monkeypatch.setattr(agent.client.chat.completions, "create", fake_create)
  session = _QuotaSession()
  reply = asyncio.run(
      agent.complete_with_retries(session, {"model": "x", "messages": []}, 5)
  )
  assert calls["n"] == 2
  assert waits == [7]
  assert reply.choices[0].message.content == "after-wait"


def test_trivial_task_skip_heuristic_and_stage_usage_log():
  assert is_trivial_task("Write output/hello.txt with the word ready.", 1) is True
  assert is_trivial_task(
      "The clearance must be at least 2.0 m and members shall not intersect.",
      1,
  ) is False
  assert is_trivial_task("Review the provided input file and write a memo.", 1) is False
  assert is_trivial_task("Design the layout and write output/hello.txt with the word ready.", 1) is False
  assert is_trivial_task(
      "Calculate the load and write output/hello.txt with the word ready.",
      1,
  ) is False
  assert is_trivial_task("Write output/hello.txt.", 1) is False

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

    def __init__(self):
      self.ran = []

    async def run_tool(self, fn):
      self.ran.append(fn)
      return "ok"

    def pop_pending_images(self):
      return []

  seen_tools = []
  seen_choice = []
  executor = _Exec()

  async def fake_complete_last(session, create_kwargs, timeout):
    seen_tools.append(create_kwargs.get("tools"))
    seen_choice.append(create_kwargs.get("tool_choice"))
    if calls["n"] == 0:
      return await fake_complete(session, create_kwargs, timeout)
    calls["n"] += 1
    message = SimpleNamespace(
        content="## Plan\n```json\n{\"deliverables\": []}\n```",
        tool_calls=[{
            "id": "c2",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
        }],
        model_dump=lambda exclude_none=True: {
            "role": "assistant",
            "content": "## Plan\n```json\n{\"deliverables\": []}\n```",
            "tool_calls": [{
                "id": "c2",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
            }],
        },
    )
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
    )

  monkeypatch.setattr(agent, "complete", fake_complete_last)
  monkeypatch.setattr(agent.config, "STREAM", False)
  text = asyncio.run(
      agent.agent(
          _Session(),
          [{"role": "user", "content": "plan"}],
          [{"type": "function", "function": {"name": "read_file"}}],
          0,
          executor,
          role="planner",
          max_turns=2,
          last_turn_prompt="Reply with the final plan and JSON deliverables list.",
      )
  )
  assert calls["n"] == 2
  assert seen_tools[-1] == [{"type": "function", "function": {"name": "read_file"}}]
  assert seen_choice[-1] == "none"
  assert len(executor.ran) == 1
  assert "deliverables" in text
  assert fallback_plan("Write output/hello.txt with the word ready.", "/app").strip()
