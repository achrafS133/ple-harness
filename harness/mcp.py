# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Task MCP server discovery and tool registration."""

from __future__ import annotations

import json
import re
from typing import Any

import taskbridge

from harness.config import (
    BASE_TOOL_COUNT,
    DIRECT_MCP_CHARS,
    MAX_TOOLS,
    TOOL_RESULT_CHARS,
)

MCP_META_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "mcp_find",
            "description": (
                "Show description and parameters of the task's own tools"
                " matching a query."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Tool name or keywords.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Run one of the task's own tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "description": "Tool name as listed.",
                    },
                    "arguments": {"type": "object"},
                },
                "required": ["tool", "arguments"],
            },
        },
    },
]

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

_READ_ONLY_TOOL_RE = re.compile(
    r"^(get|list|read|query|search|inspect|describe|check|stat|view|find|"
    r"measure|show|fetch|dump|count|lookup|validate|verify)(_|$|-)",
    re.I,
)


def is_read_only_tool(tool_def: dict[str, Any]) -> bool:
  """Return True if an MCP tool looks safe for read-only inspection."""
  name = str(tool_def.get("name") or "")
  if _READ_ONLY_TOOL_RE.search(name):
    return True
  annotations = tool_def.get("annotations") or {}
  if isinstance(annotations, dict) and annotations.get("readOnlyHint") is True:
    return True
  return False


MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""


class MCPServer(taskbridge.MCPClient):
  """Client for one task MCP server and its tool catalog."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="my-ple-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    result = await self.call_tool(name, arguments)
    parts: list[str] = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind in ("resource", "resource_link"):
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


def unique_name(name: str, taken: Any) -> str:
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


class MCPBridge:
  """Registers MCP tools and builds OpenAI tool definitions for the worker."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.read_only_mcp: set[str] = set()
    self.use_catalog = False
    self._worker_extra: list[dict[str, Any]] = []

  async def connect(self) -> str:
    """Connect to task MCP servers; return a system-prompt suffix (or empty)."""
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        registered = unique_name(name, self.mcp)
        self.mcp[registered] = (server, t)
        if is_read_only_tool(t):
          self.read_only_mcp.add(registered)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and BASE_TOOL_COUNT + len(functions) <= MAX_TOOLS
    ):
      self._worker_extra = functions
      self.use_catalog = False
      return MCP_DIRECT
    self._worker_extra = list(MCP_META_TOOLS)
    self.use_catalog = True
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def worker_tool_defs(self) -> list[dict[str, Any]]:
    return list(self._worker_extra)

  def planner_tool_defs(self) -> list[dict[str, Any]]:
    if not self.mcp:
      return []
    if self.use_catalog:
      return list(MCP_META_TOOLS)
    return list(self._worker_extra)

  def read_only_tool_defs(self) -> list[dict[str, Any]]:
    if not self.mcp:
      return []
    if self.use_catalog:
      return list(MCP_META_TOOLS)
    return [
        item
        for item in self._worker_extra
        if item.get("function", {}).get("name") in self.read_only_mcp
    ]

  def find_mcp(self, query: str) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item: tuple[str, tuple[MCPServer, dict[str, Any]]]) -> int:
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; names are listed in the system prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def call_named(self, name: str, arguments: dict[str, Any]) -> str:
    if name not in self.mcp:
      return f"error: no tool named {name!r}; use mcp_find"
    server, t = self.mcp[name]
    return await server.call(t["name"], arguments)