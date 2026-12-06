# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Built-in tools and dispatch to the task container / MCP."""

from __future__ import annotations

import json
import posixpath
import re
from typing import Any

import taskbridge

from harness.config import RESULT_CHARS, TOOL_RESULT_CHARS
from harness.mcp import MCPBridge
from harness.prompts import calc_dir

_CALC_CMD = re.compile(r"python3?\s+.*\.py|\.py['\"]?\s*$", re.I)


def tool(name: str, description: str, **params: str) -> dict[str, Any]:
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


READ_ONLY_TOOLS = [
    tool(
        "bash",
        "Run bash in the task container (default 120 s). Required for"
        " `python3 path/to/script.py` calc runs under _work/calcs/. Returns"
        " exit code and combined stdout/stderr.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
]

WORKER_BASE_TOOLS = READ_ONLY_TOOLS + [
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created. Use for"
        " deliverables and Python calc scripts.",
        path="string",
        content="string",
    ),
]

EDIT_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": (
            "Replace exact text in a file. old_text must occur once unless"
            " replace_all is true."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "replace_all": {"type": "boolean"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
}

WORKER_BASE_TOOLS = WORKER_BASE_TOOLS + [EDIT_FILE_TOOL]


def clip_text(text: str, limit: int = RESULT_CHARS) -> str:
  if len(text) <= limit:
    return text
  half = limit // 2
  return (
      f"{text[:half]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-half:]}"
  )


def clip_mcp(text: str) -> str:
  if len(text) <= TOOL_RESULT_CHARS:
    return text
  head = TOOL_RESULT_CHARS * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - TOOL_RESULT_CHARS} characters cut"
      f" ...]\n{text[-(TOOL_RESULT_CHARS - head):]}"
  )


def normalize_tool_call(fn: dict[str, Any]) -> tuple[str | None, str]:
  """Validate tool call shape; return (name, error_message). error empty if ok."""
  name = fn.get("name")
  if not name or not isinstance(name, str):
    return None, "error: tool call missing function name"
  if not str(name).strip():
    return None, "error: tool name is empty"
  return str(name), ""


class ToolExecutor:
  """Runs model tool calls against the task container and MCP bridge."""

  def __init__(
      self,
      session: taskbridge.Session,
      mcp: MCPBridge | None = None,
  ):
    self.session = session
    self.mcp = mcp
    self.calc_runs = 0

  def _path(self, path: str) -> str:
    if path.startswith("/"):
      return path
    return posixpath.join(self.session.workdir, path)

  async def list_calc_scripts(self) -> str:
    """Return a manifest of Python files under the calc directory."""
    directory = calc_dir(self.session.workdir)
    result = await self.session.exec(
        f"find {directory} -name '*.py' -type f 2>/dev/null | sort || true"
    )
    lines = [ln for ln in result["output"].splitlines() if ln.strip()]
    if not lines:
      return f"(no .py files under {directory})"
    return "\n".join(lines)

  async def run_tool(self, fn: dict[str, Any]) -> str:
    name, err = normalize_tool_call(fn)
    if err:
      return err
    fn["name"] = name
    try:
      args = json.loads(fn.get("arguments") or "{}")
      if not isinstance(args, dict):
        raise TypeError("not a JSON object")
      fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
      fn["arguments"] = "{}"
      return (
          f"error: the arguments are not a JSON object ({exc}); send the call"
          " again"
      )
    try:
      if name == "mcp_find":
        if not self.mcp or not self.mcp.mcp:
          return "error: this task has no MCP tools"
        return clip_mcp(self.mcp.find_mcp(str(args.get("query", ""))))
      if name == "mcp_call":
        if not self.mcp:
          return "error: this task has no MCP tools"
        tool_name = str(args.get("tool", ""))
        arguments = args.get("arguments") or {}
        if isinstance(arguments, str):
          arguments = json.loads(arguments)
        return clip_mcp(await self.mcp.call_named(tool_name, arguments))
      if self.mcp and name in self.mcp.mcp:
        server, t = self.mcp.mcp[name]
        return clip_mcp(await server.call(t["name"], args))
      if name == "bash":
        command = args.get("command")
        if not command or not str(command).strip():
          return "error: bash requires non-empty command"
        command = str(command)
        result = await self.session.exec(command)
        cdir = calc_dir(self.session.workdir)
        prefix = ""
        if _CALC_CMD.search(command) or cdir in command:
          self.calc_runs += 1
          prefix = f"[calc run #{self.calc_runs}] "
          await self.session.log(f"calc: {command[:300]}")
        return clip_text(
            f"{prefix}exit code {result['exit_code']}\n{result['output']}"
        )
      if name == "read_file":
        path = args.get("path")
        if not path:
          return "error: read_file requires path"
        raw = (await self.session.read_file(str(path))).decode(
            "utf-8", "replace"
        )
        if not raw.strip():
          return f"error: file is empty or unreadable at {path}"
        return clip_text(raw)
      if name == "write_file":
        if "path" not in args or "content" not in args:
          return "error: write_file requires path and content"
        size = await self.session.write_file(
            args["path"], args["content"]
        )
        return f"wrote {size} bytes to {args['path']}"
      if name == "edit_file":
        for key in ("path", "old_text", "new_text"):
          if key not in args:
            return f"error: edit_file requires {key}"
        return await self._edit_file(
            args["path"],
            args["old_text"],
            args["new_text"],
            bool(args.get("replace_all")),
        )
      return f"error: there is no tool named {name}"
    except (taskbridge.TaskError, KeyError, ValueError) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def _edit_file(
      self,
      path: str,
      old_text: str,
      new_text: str,
      replace_all: bool,
  ) -> str:
    full = self._path(path)
    text = (await self.session.read_file(full)).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context or set"
          " replace_all"
      )
    await self.session.write_file(
        full,
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"


def worker_tools(mcp: MCPBridge | None) -> list[dict[str, Any]]:
  tools = list(WORKER_BASE_TOOLS)
  if mcp:
    tools.extend(mcp.worker_tool_defs())
  return tools


def read_only_tools(mcp: MCPBridge | None, allow_mcp: bool = False) -> list:
  tools = list(READ_ONLY_TOOLS)
  if allow_mcp and mcp and mcp.mcp:
    tools.extend(mcp.planner_tool_defs())
  return tools