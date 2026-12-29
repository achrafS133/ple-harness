# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Per-task token accounting for the Stage 2 budget cap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from harness import config


@dataclass
class TokenBudget:
  """Cumulative tokens for one task across every role."""

  input_tokens: int = 0
  cache_read_tokens: int = 0
  cache_write_tokens: int = 0
  output_tokens: int = 0

  def add(
      self,
      input_tokens: int = 0,
      output_tokens: int = 0,
      cache_read_tokens: int = 0,
      cache_write_tokens: int = 0,
  ) -> None:
    self.input_tokens += max(0, int(input_tokens or 0))
    self.output_tokens += max(0, int(output_tokens or 0))
    self.cache_read_tokens += max(0, int(cache_read_tokens or 0))
    self.cache_write_tokens += max(0, int(cache_write_tokens or 0))

  @property
  def total(self) -> int:
    """Cap accounting: cached reads count, without dropping uncached input."""
    uncached = max(0, self.input_tokens - self.cache_read_tokens)
    return (
        uncached
        + self.cache_read_tokens
        + self.cache_write_tokens
        + self.output_tokens
    )

  def should_compact(self, prompt_tokens: int = 0) -> bool:
    return (
        prompt_tokens >= config.PROACTIVE_TRIM_TOKENS
        or self.total >= config.TOKEN_COMPACT_AT
    )

  def exhausted(self) -> bool:
    return self.total >= config.TOKEN_CAP_TOTAL


def budget_for(session: Any) -> TokenBudget:
  budget = getattr(session, "token_budget", None)
  if not isinstance(budget, TokenBudget):
    budget = TokenBudget()
    setattr(session, "token_budget", budget)
  return budget
