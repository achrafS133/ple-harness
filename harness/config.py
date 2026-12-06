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
RESULT_CHARS = 20_000
TOOL_RESULT_CHARS = 30_000
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()

PLAN_SHARE = 0.1
CHECK_SHARE = 0.25
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = int(os.environ.get("MAX_FIX_ROUNDS", "2"))

# MCP: expose tools directly when the JSON fits; otherwise use mcp_find/mcp_call.
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128
BASE_TOOL_COUNT = 4  # bash, read_file, write_file, edit_file

WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}