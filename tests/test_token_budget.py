# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for cache marks, compaction pairing, and token-budget triggers."""

from __future__ import annotations

import os

os.environ.setdefault("MODEL_NAME", "google-cloud/claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "offline-test-key")

from harness import config
from harness.agent import compact_messages, marked
from harness.budget import TokenBudget
from harness.config import TOKEN_CAP_TOTAL, TOKEN_COMPACT_AT


def test_cache_control_only_on_content_blocks_not_tool_call_only_assistant():
  messages = [
      {"role": "system", "content": "You are a careful engineer."},
      {"role": "user", "content": "Solve the task."},
      {
          "role": "assistant",
          "content": None,
          "tool_calls": [{
              "id": "call_1",
              "type": "function",
              "function": {"name": "bash", "arguments": "{}"},
          }],
          "extra_content": {"google": {"thought_signature": "sig"}},
      },
      {"role": "tool", "tool_call_id": "call_1", "content": "exit code 0"},
      {"role": "user", "content": "Continue."},
  ]
  out = marked(messages)
  assert out[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
  assistant = out[2]
  assert "cache_control" not in assistant
  assert assistant["extra_content"]["google"]["thought_signature"] == "sig"
  newest = out[-1]
  assert newest["content"][0]["cache_control"] == {"type": "ephemeral"}
  breakpoints = 0
  for message in out:
    content = message.get("content")
    if isinstance(content, list):
      breakpoints += sum(
          1 for block in content if isinstance(block, dict) and block.get("cache_control")
      )
    assert not (
        message.get("role") == "assistant"
        and message.get("tool_calls")
        and message.get("cache_control")
    )
  assert breakpoints <= 4


def test_compaction_preserves_tool_pairing_and_thought_signature():
  bulky = "ROW " * 2000
  messages = [
      {"role": "system", "content": "sys"},
      {
          "role": "assistant",
          "content": "checking",
          "tool_calls": [{
              "id": "call_9",
              "type": "function",
              "function": {"name": "read_file", "arguments": "{}"},
          }],
          "extra_content": {"google": {"thought_signature": "keep-me"}},
      },
      {"role": "tool", "tool_call_id": "call_9", "content": bulky},
      {
          "role": "user",
          "content": [
              {"type": "text", "text": "images"},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,aaa"}},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,bbb"}},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,ccc"}},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,ddd"}},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,eee"}},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,fff"}},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,ggg"}},
          ],
      },
  ]
  cut, dropped = compact_messages(messages, aggressive=True)
  assert cut == 1
  assert dropped >= 1
  assert messages[1]["tool_calls"][0]["id"] == "call_9"
  assert messages[1]["extra_content"]["google"]["thought_signature"] == "keep-me"
  assert messages[2]["tool_call_id"] == "call_9"
  assert "compacted tool output" in messages[2]["content"]
  images = [
      block
      for block in messages[3]["content"]
      if isinstance(block, dict) and block.get("type") == "image_url"
  ]
  assert len(images) <= 6


def test_budget_triggers_at_70m_and_100m():
  budget = TokenBudget()
  budget.add(input_tokens=10_000_000, output_tokens=1_000_000, cache_read_tokens=4_000_000)
  assert budget.should_compact(prompt_tokens=1000) is False
  assert budget.should_compact(prompt_tokens=160_000) is True
  budget.add(input_tokens=60_000_000, cache_read_tokens=10_000_000)
  assert budget.total >= TOKEN_COMPACT_AT
  assert budget.should_compact() is True
  assert budget.exhausted() is False
  budget.add(input_tokens=40_000_000)
  assert budget.total >= TOKEN_CAP_TOTAL
  assert budget.exhausted() is True


def test_cache_marks_skipped_when_cache_mark_disabled(monkeypatch):
  monkeypatch.setattr(config, "CACHE_MARK", False)
  messages = [
      {"role": "system", "content": "sys"},
      {"role": "user", "content": "hello"},
  ]
  assert marked(messages) is messages
  assert "cache_control" not in str(marked(messages))
