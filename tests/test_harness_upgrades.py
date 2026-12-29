# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for usage accounting, shutdown cutoff, and auditor bash limits."""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("MODEL_NAME", "google-cloud/claude-opus-5-5")

from harness.agent import past_stop, usage_counts
from harness.config import STOP_BEFORE_SEC
from harness.tools import audit_bash_error


class _Session:
  def __init__(self, left):
    self._left = left

  def time_left(self):
    return self._left


def test_stop_before_sec_is_ninety():
  assert STOP_BEFORE_SEC == 90
  assert past_stop(_Session(90)) is True
  assert past_stop(_Session(91)) is False
  assert past_stop(_Session(None)) is False


def test_usage_counts_include_cache_reads():
  usage = SimpleNamespace(
      prompt_tokens=1200,
      completion_tokens=80,
      prompt_tokens_details=SimpleNamespace(cached_tokens=900),
  )
  assert usage_counts(usage) == (1200, 80, 900)


def test_usage_counts_add_separate_cache_write():
  usage = SimpleNamespace(
      prompt_tokens=100,
      completion_tokens=20,
      cache_creation_input_tokens=40,
      prompt_tokens_details=SimpleNamespace(cached_tokens=0),
  )
  input_tokens, output_tokens, cache_read = usage_counts(usage)
  assert output_tokens == 20
  assert cache_read == 0
  assert input_tokens >= 100


def test_auditor_bash_allows_scratch_dir_and_blocks_task_writes():
  assert audit_bash_error("python3 /tmp/audit_calcs/check.py") == ""
  blocked = audit_bash_error("echo hacked > /app/files/output/model.ifc")
  assert blocked.startswith("error:")
  parent = audit_bash_error("cat ../secret.txt")
  assert parent.startswith("error:")
