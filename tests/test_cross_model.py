# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for cross-model compatibility and comparison reporting."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MODEL_NAME", "google-cloud/claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "offline-test-key")

from harness.agent import marked
from harness.config import reasoning_effort_value
from scripts.compare_models import comparison_markdown, failure_modes
from scripts.plot_results import load_run_tasks, summarize_run


def test_cache_control_omitted_for_non_claude(monkeypatch):
  from harness import config

  monkeypatch.setattr(config, "CACHE_MARK", False)
  messages = [
      {"role": "system", "content": "sys"},
      {
          "role": "assistant",
          "content": None,
          "tool_calls": [{
              "id": "c1",
              "type": "function",
              "function": {"name": "bash", "arguments": "{}"},
          }],
          "extra_content": {"google": {"thought_signature": "sig-1"}},
      },
  ]
  out = marked(messages)
  assert out is messages
  assert out[1]["extra_content"]["google"]["thought_signature"] == "sig-1"
  assert "cache_control" not in json.dumps(out)


def test_reasoning_effort_omitted_when_disabled_or_unsupported():
  assert reasoning_effort_value("gemini-3.8-flash", "none") is None
  assert reasoning_effort_value("gemini-3.5-flash-lite", "off") is None
  assert reasoning_effort_value("gemini-3.8-flash", "max") is None
  assert reasoning_effort_value("gemini-3.8-flash", "high") == "high"
  assert reasoning_effort_value("claude-opus-5-5", "max") == "max"
  assert reasoning_effort_value("gpt-oss-120b", "high") == "high"


def _write_results(path: Path, tasks: list[dict]) -> None:
  path.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")


def test_compare_models_table_from_synthetic_results(tmp_path):
  lite = tmp_path / "lite.json"
  flash = tmp_path / "flash.json"
  _write_results(lite, [
      {
          "id": "wind-diaphragm-shear",
          "score": 0.07,
          "seconds": 800,
          "tokens": {"input": 1000, "output": 50},
          "status": "ok",
      },
      {
          "id": "data-center-site-model",
          "score": 0.0,
          "seconds": 700,
          "tokens": {"input": 900, "output": 40},
          "status": "ok",
      },
      {
          "id": "cable-tray-routing",
          "score": 0.9,
          "seconds": 100,
          "tokens": {"input": 200, "output": 20},
          "status": "ok",
      },
  ])
  _write_results(flash, [
      {
          "id": "wind-diaphragm-shear",
          "score": 0.2,
          "seconds": 500,
          "tokens": {"input": 800, "output": 40},
          "status": "ok",
      },
      {
          "id": "data-center-site-model",
          "score": 0.0,
          "seconds": 640,
          "tokens": {"input": 700, "output": 30},
          "status": "ok",
      },
      {
          "id": "cable-tray-routing",
          "score": 0.1,
          "seconds": 120,
          "tokens": {"input": 220, "output": 10},
          "status": "ok",
      },
  ])
  loaded = [
      ("gemini-3.5-flash-lite", load_run_tasks(lite)),
      ("gemini-3.8-flash", load_run_tasks(flash)),
  ]
  summaries = [summarize_run(label, tasks) for label, tasks in loaded]
  modes = failure_modes(loaded)
  markdown = comparison_markdown(summaries, modes)
  assert "gemini-3.5-flash-lite" in markdown
  assert "gemini-3.8-flash" in markdown
  assert "structural mean" in markdown
  assert "Mean tokens/task" in markdown
  assert "data-center-site-model" in markdown
  assert "Shared failures" in markdown
  assert "cable-tray-routing" in markdown
  assert modes["shared"]
  assert any("cable-tray-routing" in item for item in modes["model_specific"]["gemini-3.8-flash"])
  assert summaries[0]["mean_runtime_sec"] == 1600 / 3
