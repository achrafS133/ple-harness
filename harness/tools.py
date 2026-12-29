# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Built-in tools and dispatch to the task container / MCP."""

from __future__ import annotations

import base64
import json
import posixpath
import re
from typing import Any

import taskbridge

from harness.config import (
    AUDIT_CALC_DIR,
    MAX_IMAGE_BYTES,
    MAX_PENDING_IMAGES,
    RESULT_CHARS,
    TOOL_RESULT_CHARS,
)
from harness.mcp import MCPBridge
from harness.prompts import calc_dir

_CALC_CMD = re.compile(r"python3?\s+.*\.py|\.py['\"]?\s*$", re.I)
_IMAGE_EXTS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_AUDIT_WRITE_RE = re.compile(
    r"(^|[;&|]\s*|\s)(rm|mv|cp|chmod|chown|truncate|tee|dd|install|mkdir|touch|"
    r"python3?\s+-c)\b|[>]{1,2}",
    re.I,
)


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


READ_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_image",
        "description": (
            "View an image file (PNG, JPEG, WebP, GIF) visually using model"
            " vision. Use for drawings, rendered PDF pages, and verification"
            " plots."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "detail": {
                    "type": "string",
                    "enum": ["auto", "low", "high"],
                },
            },
            "required": ["path"],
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
    READ_IMAGE_TOOL,
]


def detect_image_mime(data: bytes, path: str) -> str | None:
  if data.startswith(b"\x89PNG\r\n\x1a\n"):
    return "image/png"
  if data.startswith(b"\xff\xd8\xff"):
    return "image/jpeg"
  if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
    return "image/webp"
  if data.startswith((b"GIF87a", b"GIF89a")):
    return "image/gif"
  ext = posixpath.splitext(path.lower())[1]
  return _IMAGE_EXTS.get(ext)


_PLANNER_WRITE_RE = re.compile(
    r"(^|[;&|]\s*|\s)(rm|mv|cp|chmod|chown|truncate|tee|dd|install|mkdir|touch)\b"
    r"|(?<![0-9>/])>{1,2}(?!\s*/dev/null)",
    re.I,
)
_PY_WRITE_RE = re.compile(
    r"open\s*\([^)]*['\"]w|write_text|write_bytes|\.write\s*\(|Path\([^)]*\)\.write",
    re.I,
)
_PY_SCRIPT_RE = re.compile(
    r"\bpython3?\b(?:\s+-[^\s]+)*\s+(?!-c\b)(?:[^\s;|&]*[/\\])?[^\s;|&]+\.py\b",
    re.I,
)
_SED_INPLACE_RE = re.compile(
    r"(?:^|\s)(?:-[A-Za-z]*i[A-Za-z.]*|--in-place)\b",
    re.I,
)


def _sed_writes_in_place(command: str) -> bool:
  for match in re.finditer(r"\bsed\b([^;|&]*)", command, re.I):
    if _SED_INPLACE_RE.search(match.group(1) or ""):
      return True
  return False


def planner_bash_error(command: str) -> str:
  """Reject planner bash writes; allow read-only redirects and python3 -c reads."""
  text = command.strip()
  if not text:
    return "error: bash requires non-empty command"
  if (
      _PLANNER_WRITE_RE.search(text)
      or _PY_WRITE_RE.search(text)
      or _PY_SCRIPT_RE.search(text)
      or _sed_writes_in_place(text)
  ):
    return "error: planner bash may inspect files only; do not create or write files"
  return ""


def audit_bash_error(command: str) -> str:
  """Reject auditor bash that writes outside /tmp/audit_calcs."""
  text = command.strip()
  if not text:
    return "error: bash requires non-empty command"
  if ".." in text:
    return "error: auditor bash may not use parent-directory paths"
  writes = bool(_AUDIT_WRITE_RE.search(text))
  if writes and AUDIT_CALC_DIR not in text:
    return (
        f"error: auditor bash may write only under {AUDIT_CALC_DIR};"
        " use read_file/read_image for task files"
    )
  for match in re.finditer(r"(?:^|[\s\"'])(/[^ \t\"';&|]+)", text):
    path = match.group(1)
    if path.startswith(AUDIT_CALC_DIR) or path.startswith("/tmp/audit_calcs"):
      continue
    if writes:
      return (
          f"error: auditor bash may not write or modify {path};"
          f" scratch work belongs in {AUDIT_CALC_DIR}"
      )
  return ""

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
      read_only_only: bool = False,
      audit_only: bool = False,
      planner_only: bool = False,
      measure_only: bool = False,
  ):
    self.session = session
    self.mcp = mcp
    self.measure_only = measure_only
    self.read_only_only = (
        (read_only_only or audit_only or planner_only) and not measure_only
    )
    self.audit_only = audit_only
    self.planner_only = planner_only
    self.calc_runs = 0
    self.image_reads = 0
    self._pending_images: list[dict[str, Any]] = []

  def pop_pending_images(self) -> list[dict[str, Any]]:
    images = self._pending_images
    self._pending_images = []
    return images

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
        if self.read_only_only and tool_name not in self.mcp.read_only_mcp:
          return (
              f"error: MCP tool {tool_name!r} is not marked read-only and"
              " cannot be called in this read-only stage"
          )
        arguments = args.get("arguments") or {}
        if isinstance(arguments, str):
          arguments = json.loads(arguments)
        return clip_mcp(await self.mcp.call_named(tool_name, arguments))
      if self.mcp and name in self.mcp.mcp:
        if self.read_only_only and name not in self.mcp.read_only_mcp:
          return (
              f"error: MCP tool {name!r} is not marked read-only and cannot be"
              " called in this read-only stage"
          )
        server, t = self.mcp.mcp[name]
        return clip_mcp(await server.call(t["name"], args))
      if name == "bash":
        command = args.get("command")
        if not command or not str(command).strip():
          return "error: bash requires non-empty command"
        command = str(command)
        if self.planner_only:
          blocked = planner_bash_error(command)
          if blocked:
            return blocked
        if self.audit_only:
          blocked = audit_bash_error(command)
          if blocked:
            return blocked
          command = f"mkdir -p {AUDIT_CALC_DIR} && {command}"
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
        path_str = str(path)
        ext = posixpath.splitext(path_str.lower())[1]
        if ext in _IMAGE_EXTS:
          return (
              f"error: {path_str} is an image ({ext}); use read_image to view"
              " it visually"
          )
        raw = (await self.session.read_file(path_str)).decode(
            "utf-8", "replace"
        )
        if not raw.strip():
          return f"error: file is empty or unreadable at {path}"
        return clip_text(raw)
      if name == "read_image":
        path = args.get("path")
        if not path:
          return "error: read_image requires path"
        if len(self._pending_images) >= MAX_PENDING_IMAGES:
          return (
              f"error: max {MAX_PENDING_IMAGES} images per turn; view fewer"
              " images at once or call read_image in the next turn"
          )
        path_str = str(path)
        data = await self.session.read_file(self._path(path_str))
        if not data:
          return f"error: image is empty or unreadable at {path_str}"
        if len(data) > MAX_IMAGE_BYTES:
          return (
              f"error: image {path_str} is {len(data) // 1024} KB (limit"
              f" {MAX_IMAGE_BYTES // 1024} KB)"
          )
        mime = detect_image_mime(data, path_str)
        if not mime:
          return (
              f"error: {path_str} is not a supported image (PNG, JPEG, WebP,"
              " GIF); render PDF/CAD pages to PNG first"
          )
        detail = str(args.get("detail") or "high")
        if detail not in ("auto", "low", "high"):
          detail = "auto"
        self._pending_images.append({
            "path": path_str,
            "mime": mime,
            "size_kb": max(1, len(data) // 1024),
            "detail": detail,
            "data_url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}",
        })
        self.image_reads += 1
        return (
            f"loaded image {path_str} ({mime}, {max(1, len(data) // 1024)} KB,"
            f" detail={detail}) — attached in the next user message"
        )
      if name in ("write_file", "edit_file") and self.read_only_only:
        return f"error: {name} is disabled in this read-only stage"
      if name == "write_file":
        if "path" not in args or "content" not in args:
          return "error: write_file requires path and content"
        if self.measure_only:
          dest = self._path(str(args["path"]))
          allowed = posixpath.join(self.session.workdir, "_work", "constraints")
          if not dest.startswith(allowed + "/") and dest != allowed:
            return (
                "error: verifier may write only the constraint measurement"
                f" script under {allowed}"
            )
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


def verifier_tools(mcp: MCPBridge | None) -> list[dict[str, Any]]:
  tools = list(READ_ONLY_TOOLS) + [
      tool(
          "write_file",
          "Write the constraint measurement script under _work/constraints/.",
          path="string",
          content="string",
      ),
  ]
  if mcp:
    tools.extend(mcp.read_only_tool_defs())
  return tools


def read_only_tools(
    mcp: MCPBridge | None,
    allow_mcp: bool = False,
    read_only_only: bool = False,
) -> list:
  tools = list(READ_ONLY_TOOLS)
  if allow_mcp and mcp and mcp.mcp:
    tools.extend(
        mcp.read_only_tool_defs() if read_only_only else mcp.planner_tool_defs()
    )
  return tools