# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Environment-driven limits and time budgets for the multi-role harness."""

import os
import re

MODEL = os.environ["MODEL_NAME"]
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)

WRAP_UP_SEC = 240
RESERVE_FOR_DONE_SEC = 90
# Hard cutoff before agent_timeout_sec: stop new model/tool work and return done.
STOP_BEFORE_SEC = 90
MAX_COMPLETION_REPAIR_ROUNDS = 2
MAX_AUDIT_REPAIR_ROUNDS = 2
PLANNER_MAX_TURNS = int(os.environ.get("PLANNER_MAX_TURNS", "8"))
# Reference length of the worker stage, used only to time the draft nudge.
# It does not stop the worker.
WORKER_TURN_BUDGET = int(os.environ.get("WORKER_TURN_BUDGET", "50"))
DRAFT_NUDGE_SHARE = 0.4
AUDIT_CALC_DIR = "/tmp/audit_calcs"
TIME_URGENT_SEC = 600
# Stronger nudge: stop exploration, ship deliverables.
TIME_CRITICAL_SEC = 900
RESULT_CHARS = 20_000
TOOL_RESULT_CHARS = 30_000
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_PENDING_IMAGES = 4
MAX_CONTEXT_IMAGES = 6
PROACTIVE_TRIM_TOKENS = int(os.environ.get("PROACTIVE_TRIM_TOKENS", "160000"))
TOKEN_COMPACT_AT = int(os.environ.get("TOKEN_COMPACT_AT", "70000000"))
TOKEN_CAP_TOTAL = int(os.environ.get("TOKEN_CAP_TOTAL", "100000000"))
CACHE_BREAKPOINTS_MAX = 4
RETRY_WAITS = (5, 15, 30, 60, 120)
# Total backoff allowed for one run of consecutive 5xx/overload errors. After
# RETRY_WAITS runs out, the last wait repeats until this budget is spent.
OVERLOAD_RETRY_SEC = float(os.environ.get("OVERLOAD_RETRY_SEC", "1800"))
OVERLOAD_MIN_WAIT_SEC = 30.0
STREAM = os.environ.get("STREAM", "1") != "0"
# Abort a stream that transfers no bytes; keep this well under the 30-minute
# egress-proxy idle cutoff while allowing multi-minute silent reasoning.
STREAM_SILENCE_SEC = int(os.environ.get("STREAM_SILENCE_SEC", "480"))
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_EMPTY_NUDGES = 3
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()
_DISABLED_EFFORT = frozenset({"", "none", "off", "disabled", "false", "0"})
_GEMINI_EFFORT = frozenset({"low", "medium", "high"})
_CLAUDE_EFFORT = frozenset({"low", "medium", "high", "max"})


def reasoning_effort_value(
    model: str | None = None, effort: str | None = None
) -> str | None:
  """Return a reasoning_effort the target model accepts, or None to omit it."""
  raw = EFFORT if effort is None else effort
  if raw is None:
    return None
  value = str(raw).strip().lower()
  if value in _DISABLED_EFFORT:
    return None
  name = (model or MODEL).lower()
  if "gemini" in name:
    return value if value in _GEMINI_EFFORT else None
  if "claude" in name:
    return value if value in _CLAUDE_EFFORT else None
  return value

PLAN_SHARE = 0.1
CHECK_SHARE = 0.25
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = int(os.environ.get("MAX_FIX_ROUNDS", "2"))
MAX_CONSTRAINT_FIX_ROUNDS = int(os.environ.get("MAX_CONSTRAINT_FIX_ROUNDS", "3"))
CONSTRAINT_RECHECK = True

DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128
BASE_TOOL_COUNT = 5

WRAP_UP = {
    "role": "user",
    "content": (
        "Time is up for this step. Stop tool use and reply with your best"
        " complete answer now."
    ),
}
TIME_URGENT = {
    "role": "user",
    "content": (
        "Less than ten minutes remain on the task clock. Finish the current"
        " step; prioritize hard-constraint checks and skip optional polish."
    ),
}
TIME_CRITICAL = {
    "role": "user",
    "content": (
        "Less than fifteen minutes remain. Stop new exploration: write or fix"
        " required deliverable files, run only essential calc scripts, update"
        " log.md, then self-check and finish. No optimization."
    ),
}
TOOL_ERROR_HINT = (
    "\n(hint: read the error, correct the tool call, and retry; do not assume"
    " success or skip the step.)"
)
EMPTY_TOOL_HINT = (
    "\n(hint: output was empty; verify the path/command and retry.)"
)
EMPTY_REPLY = {
    "role": "user",
    "content": (
        "Your last turn had no text and no valid tool calls. Either call a tool"
        " or provide a complete written answer."
    ),
}
INVALID_TOOL_REPLY = {
    "role": "user",
    "content": (
        "One or more tool calls were invalid. Use the exact tool names and valid"
        " JSON arguments; then continue the task."
    ),
}