# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Parse required deliverable paths and run zero-token format sanity checks."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import posixpath
import py_compile
import re
import shlex
import zipfile
from typing import Any
from xml.etree import ElementTree

DELIVERABLE_EXTS = (
    ".zip",
    ".xlsx",
    ".xls",
    ".csv",
    ".ifc",
    ".docx",
    ".pdf",
    ".py",
)
_EXT_RE = "|".join(ext[1:] for ext in DELIVERABLE_EXTS)
_PATH_RE = re.compile(
    rf"(?P<path>(?:/|\./)?(?:[\w.+-]+/)*[\w.+-]+\.(?:{_EXT_RE}))\b",
    re.I,
)
_OUTPUT_HINT = re.compile(
    r"\b(deliverable|submit|submission|output|write|save|produce|required|"
    r"export|generate|create|provide|return)\b",
    re.I,
)
_INPUT_HINT = re.compile(
    r"\b(provided|given|input|source|example|see|attached|reference)\b",
    re.I,
)
_INPLACE_HINT = re.compile(
    r"\b(in[- ]place|modify|update|edit|overwrite|revise|correct|replace)\b",
    re.I,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.S | re.I)
_SKIP_DIR_RE = re.compile(
    r"(^|/)(docs?|inputs?|data|examples?|reference|src)/",
    re.I,
)
_CALC_PY_RE = re.compile(r"(^|/)_work/calcs/", re.I)
_SHA256SUM_RE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.*)$")
_XLSX_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NULL!", "#NUM!")
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def deliverables_manifest_path(workdir: str) -> str:
  return posixpath.join(workdir.rstrip("/") or "/", "_work", "deliverables.json")


def _norm_rel(path: str) -> str:
  text = path.strip().strip("`\"'")
  text = text.replace("\\", "/")
  while text.startswith("./"):
    text = text[2:]
  return text


def resolve_path(workdir: str, path: str) -> str:
  rel = _norm_rel(path)
  if rel.startswith("/"):
    return posixpath.normpath(rel)
  base = workdir.rstrip("/") or "/"
  return posixpath.normpath(posixpath.join(base, rel))


def _format_of(path: str) -> str:
  ext = posixpath.splitext(path.lower())[1]
  return ext[1:] if ext else ""


def _sentence_window(text: str, start: int, end: int) -> str:
  left = max(0, text.rfind("\n", 0, start), text.rfind(".", 0, start))
  right_candidates = [i for i in (text.find("\n", end), text.find(".", end)) if i >= 0]
  right = min(right_candidates) if right_candidates else len(text)
  return text[left:right]


def _looks_like_output(path: str, window: str) -> bool:
  lowered = path.lower()
  if any(token in lowered for token in ("/output/", "submission.", "/submission/")):
    return True
  if _CALC_PY_RE.search(lowered):
    return False
  if _INPLACE_HINT.search(window):
    return True
  if _SKIP_DIR_RE.search(lowered) and not _OUTPUT_HINT.search(window):
    return False
  if _OUTPUT_HINT.search(window):
    return True
  if _INPUT_HINT.search(window) and not _OUTPUT_HINT.search(window):
    return False
  # Bare required filenames such as model.ifc or report.docx are treated as outputs.
  return "/" not in path.strip("/")


def parse_deliverables(instruction: str, workdir: str) -> list[dict[str, Any]]:
  """Extract explicit output file paths from free-form task text."""
  found: dict[str, dict[str, Any]] = {}
  for match in _PATH_RE.finditer(instruction or ""):
    raw = _norm_rel(match.group("path"))
    if not raw or raw.startswith("http"):
      continue
    window = _sentence_window(instruction, match.start(), match.end())
    if not _looks_like_output(raw, window):
      continue
    abs_path = resolve_path(workdir, raw)
    found[abs_path] = {
        "path": abs_path,
        "requested": raw,
        "format": _format_of(abs_path),
        "required": True,
        "mode": "modify" if asks_inplace_modify(instruction, abs_path) else "create",
    }
  return [found[key] for key in sorted(found)]


def merge_deliverables(
    *groups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
  merged: dict[str, dict[str, Any]] = {}
  for group in groups:
    for item in group:
      path = str(item.get("path") or "")
      if path:
        merged[path] = dict(item)
  return [merged[key] for key in sorted(merged)]


def normalize_mode(value: Any) -> str:
  return "modify" if str(value or "create").strip().lower() == "modify" else "create"


def _item_for(path: str, workdir: str, mode: str = "create") -> dict[str, Any] | None:
  raw = _norm_rel(str(path or ""))
  if not raw or raw.startswith("http"):
    return None
  abs_path = resolve_path(workdir, raw)
  if _CALC_PY_RE.search(abs_path.lower()):
    return None
  return {
      "path": abs_path,
      "requested": raw,
      "format": _format_of(abs_path),
      "required": True,
      "mode": normalize_mode(mode),
  }


def _entries_from_json_obj(data: Any) -> list[dict[str, str]]:
  if isinstance(data, list):
    entries: list[dict[str, str]] = []
    for item in data:
      if isinstance(item, str):
        entries.append({"path": item, "mode": "create"})
      elif isinstance(item, dict) and item.get("path"):
        entries.append({
            "path": str(item["path"]),
            "mode": normalize_mode(item.get("mode")),
        })
    return entries
  if isinstance(data, dict):
    for key in ("deliverables", "outputs", "paths"):
      if key in data:
        return _entries_from_json_obj(data[key])
  return []


def parse_planner_deliverables(plan: str, workdir: str) -> list[dict[str, Any]]:
  """Read the planner's explicit JSON deliverable list; this is the main source."""
  text = plan or ""
  candidates: list[str] = [match.group(1) for match in _JSON_FENCE_RE.finditer(text)]
  if not candidates:
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
      candidates.append(text[start : end + 1])
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
      candidates.append(text[start : end + 1])
  found: dict[str, dict[str, Any]] = {}
  for raw_json in candidates:
    try:
      data = json.loads(raw_json)
    except ValueError:
      continue
    for entry in _entries_from_json_obj(data):
      item = _item_for(entry["path"], workdir, entry.get("mode", "create"))
      if item:
        found[item["path"]] = item
    if found:
      break
  return [found[key] for key in sorted(found)]


def asks_inplace_modify(instruction: str, path: str) -> bool:
  """True when the task text asks to change this existing file in place."""
  text = instruction or ""
  base = posixpath.basename(path)
  for needle in {path, base, _norm_rel(path)}:
    if not needle:
      continue
    idx = text.lower().find(needle.lower())
    while idx >= 0:
      window = _sentence_window(text, idx, idx + len(needle))
      if _INPLACE_HINT.search(window):
        return True
      idx = text.lower().find(needle.lower(), idx + len(needle))
  return False


def exclude_preexisting(
    items: list[dict[str, Any]],
    preexisting: set[str] | list[str] | None,
    instruction: str = "",
) -> list[dict[str, Any]]:
  """Listed pre-existing outputs stay in the gate as modify targets."""
  del instruction
  return promote_preexisting_outputs(items, preexisting)


def promote_preexisting_outputs(
    items: list[dict[str, Any]],
    preexisting: set[str] | list[str] | None,
    workdir: str = "",
) -> list[dict[str, Any]]:
  """If a listed output already existed, keep it as modify and never drop it."""
  existing = {posixpath.normpath(str(path)) for path in (preexisting or [])}
  kept: list[dict[str, Any]] = []
  for item in items:
    row = dict(item)
    path = str(row.get("path") or "")
    if workdir and path:
      path = resolve_path(workdir, path)
    path = posixpath.normpath(path) if path else ""
    row["path"] = path or row.get("path")
    mode = normalize_mode(row.get("mode"))
    if path and path in existing:
      mode = "modify"
    kept.append({**row, "mode": mode})
  return kept


def modify_hash_targets(items: list[dict[str, Any]]) -> list[str]:
  """Return only modify-mode paths; other preexisting files stay a path list."""
  targets: list[str] = []
  seen: set[str] = set()
  for item in items:
    if normalize_mode(item.get("mode")) != "modify":
      continue
    path = posixpath.normpath(str(item.get("path") or ""))
    if path and path not in seen:
      seen.add(path)
      targets.append(path)
  return targets


def sha256sum_command(paths: list[str]) -> str:
  quoted = " ".join(shlex.quote(path) for path in paths)
  return f"sha256sum -- {quoted}"


def parse_sha256sum_output(text: str) -> dict[str, str]:
  hashes: dict[str, str] = {}
  for raw in (text or "").splitlines():
    match = _SHA256SUM_RE.match(raw.rstrip("\n"))
    if not match:
      continue
    digest, path = match.group(1).lower(), match.group(2)
    if path:
      hashes[posixpath.normpath(path)] = digest
  return hashes


def missing_modify_baselines(items: list[dict[str, Any]]) -> list[str]:
  missing: list[str] = []
  for item in items:
    if normalize_mode(item.get("mode")) != "modify":
      continue
    path = str(item.get("path") or "")
    if path and not str(item.get("baseline_sha256") or "").strip():
      missing.append(path)
  return missing


def file_sha256(path: str) -> str:
  digest = hashlib.sha256()
  with open(path, "rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 16), b""):
      digest.update(chunk)
  return digest.hexdigest()


def attach_modify_hashes(
    items: list[dict[str, Any]],
    root: str | None = None,
) -> list[dict[str, Any]]:
  """Record SHA-256 baselines for modify targets before the worker starts."""
  attached: list[dict[str, Any]] = []
  for item in items:
    row = dict(item)
    row["mode"] = normalize_mode(row.get("mode"))
    if row["mode"] == "modify":
      path = str(row.get("path") or "")
      local = os.path.join(root, path.lstrip("/")) if root else path
      if path and os.path.isfile(local):
        row["baseline_sha256"] = file_sha256(local)
    attached.append(row)
  return attached


def restore_modify_baselines(
    items: list[dict[str, Any]],
    baselines: dict[str, str] | None,
    workdir: str = "",
) -> list[dict[str, Any]]:
  """Reapply pre-worker SHA-256 values after the worker rewrites the manifest."""
  stored = {
      posixpath.normpath(str(path)): digest
      for path, digest in (baselines or {}).items()
      if path and digest
  }
  restored: list[dict[str, Any]] = []
  for item in items:
    row = dict(item)
    path = str(row.get("path") or "")
    if workdir and path:
      path = resolve_path(workdir, path)
      row["path"] = path
    row["mode"] = normalize_mode(row.get("mode"))
    digest = stored.get(posixpath.normpath(path)) if path else None
    if row["mode"] == "modify" and digest:
      row["baseline_sha256"] = digest
    restored.append(row)
  return restored


def select_deliverables(
    instruction: str,
    plan: str,
    workdir: str,
    preexisting: set[str] | list[str] | None = None,
) -> list[dict[str, Any]]:
  """Planner JSON is the main source; regex parsing is only a fallback."""
  planned = parse_planner_deliverables(plan, workdir)
  if planned:
    items = planned
  else:
    items = merge_deliverables(
        parse_deliverables(instruction, workdir),
        parse_deliverables(plan, workdir),
    )
  return exclude_preexisting(items, preexisting, instruction)


def manifest_payload(
    workdir: str, deliverables: list[dict[str, Any]]
) -> dict[str, Any]:
  return {"workdir": workdir, "deliverables": deliverables}


def _issue(path: str, problem: str, fix: str) -> dict[str, str]:
  return {"path": path, "problem": problem, "fix": fix}


def _read_bytes(path: str) -> bytes:
  with open(path, "rb") as handle:
    return handle.read()


def _check_zip(path: str) -> list[dict[str, str]]:
  issues: list[dict[str, str]] = []
  try:
    with zipfile.ZipFile(path) as archive:
      bad = archive.testzip()
      if bad:
        issues.append(_issue(path, f"corrupt zip member {bad}", "rewrite a valid zip archive"))
      names = [info for info in archive.infolist() if not info.is_dir()]
      if not names:
        issues.append(_issue(path, "zip has no file entries", "add the required non-empty files"))
      elif not any(info.file_size > 0 for info in names):
        issues.append(_issue(path, "zip entries are empty", "write non-empty files into the archive"))
  except zipfile.BadZipFile:
    issues.append(_issue(path, "not a readable zip archive", "regenerate the zip with zipfile"))
  return issues


def _xlsx_error_cells_openpyxl(path: str) -> list[str] | None:
  try:
    import openpyxl  # type: ignore
  except ImportError:
    return None
  found: list[str] = []
  workbook = openpyxl.load_workbook(path, data_only=False, read_only=True)
  try:
    for sheet in workbook.worksheets:
      for row in sheet.iter_rows():
        for cell in row:
          value = cell.value
          if value is None:
            continue
          text = str(value)
          if any(token in text for token in _XLSX_ERRORS):
            found.append(f"{sheet.title}!{cell.coordinate}={text}")
          elif isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            found.append(f"{sheet.title}!{cell.coordinate}={value}")
  finally:
    workbook.close()
  return found


def _xlsx_error_cells_xml(path: str) -> list[str]:
  found: list[str] = []
  with zipfile.ZipFile(path) as archive:
    names = archive.namelist()
    shared: list[str] = []
    if "xl/sharedStrings.xml" in names:
      root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
      for node in root.findall(".//m:t", _NS):
        shared.append(node.text or "")
    for name in names:
      if not name.startswith("xl/worksheets/") or not name.endswith(".xml"):
        continue
      xml = archive.read(name).decode("utf-8", "replace")
      for token in _XLSX_ERRORS:
        if token in xml:
          found.append(f"{name}:{token}")
      if re.search(r">\s*NaN\s*<", xml, re.I):
        found.append(f"{name}:NaN")
    for text in shared:
      if any(token in text for token in _XLSX_ERRORS) or text.strip().lower() == "nan":
        found.append(f"sharedString:{text}")
  return found


def _check_xlsx(path: str) -> list[dict[str, str]]:
  issues = _check_zip(path)
  if issues:
    return issues
  try:
    cells = _xlsx_error_cells_openpyxl(path)
    if cells is None:
      cells = _xlsx_error_cells_xml(path)
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return [_issue(path, f"xlsx failed to load ({exc})", "rewrite a valid workbook")]
  if cells:
    preview = ", ".join(cells[:8])
    return [_issue(path, f"spreadsheet error cells: {preview}", "replace error/NaN cells with computed values")]
  return []


def _check_csv(path: str) -> list[dict[str, str]]:
  try:
    text = _read_bytes(path).decode("utf-8", "replace")
  except OSError as exc:
    return [_issue(path, f"csv unreadable ({exc})", "rewrite the csv")]
  if not text.strip():
    return [_issue(path, "csv is empty", "write header and data rows")]
  issues: list[dict[str, str]] = []
  reader = csv.reader(io.StringIO(text))
  for ridx, row in enumerate(reader, start=1):
    for cidx, cell in enumerate(row, start=1):
      value = cell.strip()
      if value.lower() == "nan" or any(token in value for token in _XLSX_ERRORS):
        issues.append(
            _issue(path, f"csv error cell r{ridx}c{cidx}={value}", "replace NaN/error cells")
        )
        if len(issues) >= 8:
          return issues
  return issues


def strip_ifc_strings_and_comments(text: str) -> str:
  """Remove IFC quoted strings and /* comments */ before syntax scans."""
  out: list[str] = []
  i = 0
  n = len(text)
  while i < n:
    if text.startswith("/*", i):
      end = text.find("*/", i + 2)
      i = n if end < 0 else end + 2
      out.append(" ")
      continue
    if text[i] == "'":
      i += 1
      while i < n:
        if text[i] == "'" and i + 1 < n and text[i + 1] == "'":
          i += 2
          continue
        if text[i] == "'":
          i += 1
          break
        i += 1
      out.append("''")
      continue
    out.append(text[i])
    i += 1
  return "".join(out)


def _ifc_syntax_issues(path: str, text: str) -> list[dict[str, str]]:
  issues: list[dict[str, str]] = []
  header = text.lstrip()[:80].upper()
  if not header.startswith("ISO-10303-21"):
    issues.append(_issue(path, "missing ISO-10303-21 IFC header", "write a valid IFC STEP file"))
  if "HEADER;" not in text.upper() or "DATA;" not in text.upper():
    issues.append(_issue(path, "IFC HEADER/DATA sections missing", "emit HEADER and DATA sections"))
  scanned = strip_ifc_strings_and_comments(text)
  defined = re.findall(r"#(\d+)\s*=", scanned)
  if not defined:
    issues.append(_issue(path, "IFC contains no entities", "add IFC entities for the model"))
  malformed = re.findall(r"(?<![0-9.])\d+\.\d*\.(?![0-9])", scanned)
  if malformed:
    issues.append(_issue(
        path,
        f"IFC malformed number {malformed[0]}",
        "rewrite numeric literals without a trailing extra decimal point",
    ))
  seen: set[str] = set()
  dupes: list[str] = []
  for ident in defined:
    if ident in seen and ident not in dupes:
      dupes.append(ident)
    seen.add(ident)
  if dupes:
    issues.append(_issue(
        path,
        f"IFC duplicate id #{dupes[0]}",
        "give every entity a unique #id",
    ))
  referenced = set(re.findall(r"#(\d+)", scanned))
  missing = sorted(referenced - set(defined), key=lambda item: int(item))
  if missing:
    issues.append(_issue(
        path,
        f"IFC undefined reference #{missing[0]}",
        "define every referenced #id in the DATA section",
    ))
  return issues


def _ifc_geometry_issues(path: str) -> list[dict[str, str]]:
  try:
    import ifcopenshell
    import ifcopenshell.geom
  except ImportError:
    return []
  try:
    model = ifcopenshell.open(path)
    settings = ifcopenshell.geom.settings()
    built = 0
    for product in model.by_type("IfcProduct"):
      if not getattr(product, "Representation", None):
        continue
      ifcopenshell.geom.create_shape(settings, product)
      built += 1
    if built == 0 and model.by_type("IfcProduct"):
      return [_issue(path, "IFC geometry produced no shapes", "add representations that ifcopenshell can mesh")]
  except Exception as exc:
    return [_issue(path, f"IFC parse/geometry failed ({exc})", "rewrite a valid IFC that ifcopenshell can open")]
  return []


def _check_ifc(path: str) -> list[dict[str, str]]:
  try:
    text = _read_bytes(path).decode("utf-8", "replace")
  except OSError as exc:
    return [_issue(path, f"ifc unreadable ({exc})", "rewrite the IFC model")]
  issues = _ifc_syntax_issues(path, text)
  issues.extend(_ifc_geometry_issues(path))
  return issues


def _check_py(path: str) -> list[dict[str, str]]:
  try:
    py_compile.compile(path, doraise=True)
  except py_compile.PyCompileError as exc:
    return [_issue(path, f"python syntax error ({exc.msg})", "fix the script so py_compile succeeds")]
  except OSError as exc:
    return [_issue(path, f"python file unreadable ({exc})", "rewrite the script")]
  try:
    source = _read_bytes(path).decode("utf-8", "replace")
  except OSError:
    source = ""
  if "def " not in source and "import " not in source and source.strip():
    # Syntax is valid; still require some executable content.
    if not any(line.strip() and not line.strip().startswith("#") for line in source.splitlines()):
      return [_issue(path, "python file has no executable statements", "add the required solver/routing code")]
  return []


def _check_docx(path: str) -> list[dict[str, str]]:
  issues = _check_zip(path)
  if issues:
    return [_issue(path, "docx is not a valid Office zip", "regenerate the .docx report")]
  try:
    with zipfile.ZipFile(path) as archive:
      if "word/document.xml" not in archive.namelist():
        return [_issue(path, "docx missing word/document.xml", "write a real Word document")]
  except zipfile.BadZipFile:
    return [_issue(path, "docx is corrupt", "regenerate the .docx report")]
  return []


def _check_pdf(path: str) -> list[dict[str, str]]:
  data = _read_bytes(path)
  if not data.startswith(b"%PDF"):
    return [_issue(path, "pdf header missing", "write a valid PDF starting with %PDF")]
  return []


def check_one(path: str) -> list[dict[str, str]]:
  """Return sanity-check failures for one deliverable path on the local filesystem."""
  if not os.path.exists(path):
    return [_issue(path, "missing", f"write the required file at {path}")]
  if not os.path.isfile(path):
    return [_issue(path, "not a file", f"write a file at {path}")]
  size = os.path.getsize(path)
  if size <= 0:
    return [_issue(path, "empty (0 bytes)", f"write non-empty content to {path}")]
  fmt = _format_of(path)
  if fmt == "zip":
    return _check_zip(path)
  if fmt in ("xlsx", "xls"):
    return _check_xlsx(path)
  if fmt == "csv":
    return _check_csv(path)
  if fmt == "ifc":
    return _check_ifc(path)
  if fmt == "py":
    return _check_py(path)
  if fmt == "docx":
    return _check_docx(path)
  if fmt == "pdf":
    return _check_pdf(path)
  return []


def evaluate_manifest(
    manifest: dict[str, Any], root: str | None = None
) -> dict[str, Any]:
  """Check every required deliverable. `root` remaps absolute paths for offline tests."""
  failures: list[dict[str, str]] = []
  checked: list[str] = []
  missing_baseline = False
  for item in manifest.get("deliverables") or []:
    path = str(item.get("path") or "")
    if not path:
      continue
    local = path
    if root:
      local = os.path.join(root, path.lstrip("/"))
    checked.append(path)
    failures.extend(check_one(local))
    if normalize_mode(item.get("mode")) == "modify":
      baseline = str(item.get("baseline_sha256") or "")
      if not baseline:
        missing_baseline = True
        failures.append(
            _issue(
                path,
                "modify target missing baseline hash",
                "record the pre-worker SHA-256 with sha256sum before editing",
            )
        )
      elif os.path.isfile(local) and file_sha256(local) == baseline:
        failures.append(
            _issue(
                path,
                "modify target unchanged",
                "edit the existing file in place so its SHA-256 changes",
            )
        )
  if not checked:
    return {
        "ok": False,
        "status": "unknown",
        "checked": [],
        "failures": [
            _issue(
                "n/a",
                "no deliverable paths listed",
                "list required output paths in the planner JSON and deliverables manifest",
            )
        ],
    }
  if missing_baseline:
    return {
        "ok": False,
        "status": "unknown",
        "checked": checked,
        "failures": failures,
    }
  return {
      "ok": not failures,
      "status": "pass" if not failures else "fail",
      "checked": checked,
      "failures": failures,
  }


def gate_allows_early_exit(report: dict[str, Any] | None) -> bool:
  """Early exit is allowed only after a non-empty manifest fully passes."""
  if not report:
    return False
  if report.get("status") == "unknown":
    return False
  if not report.get("checked"):
    return False
  return bool(report.get("ok")) and report.get("status", "pass") == "pass"


def completion_repair_budget(report: dict[str, Any] | None, unknown_repairs_used: int) -> int:
  """Unknown gates get one repair round per task; other failures keep the normal cap."""
  if report and report.get("status") == "unknown":
    return 0 if unknown_repairs_used >= 1 else 1
  from harness import config
  return config.MAX_COMPLETION_REPAIR_ROUNDS


def repair_prompt(report: dict[str, Any]) -> str:
  if report.get("status") == "unknown":
    failures = report.get("failures") or []
    if any("baseline" in str(item.get("problem") or "") for item in failures):
      return (
          "STOP: a modify deliverable is missing its pre-worker SHA-256 baseline."
          " Keep each `_work/deliverables.json` entry as"
          ' `{"path": "...", "mode": "create"}` or'
          ' `{"path": "...", "mode": "modify"}`.'
          " Do not finish yet."
      )
    return (
        "STOP: the deliverable list is unknown. Add the real output paths to"
        " `_work/deliverables.json` as objects"
        ' `{"path": "...", "mode": "create"}` or'
        ' `{"path": "...", "mode": "modify"}`.'
        " Write or update those files, then re-check. Do not finish yet."
    )
  lines = [
      "STOP: required deliverables are missing, empty, or failed format checks.",
      "Do not finish. Write or repair each path below, then re-check:",
  ]
  for i, item in enumerate(report.get("failures") or [], start=1):
    lines.append(
        f"{i}. deliverable={item.get('path')} | found={item.get('problem')} |"
        f" fix={item.get('fix')}"
    )
  if not report.get("failures"):
    lines.append("1. deliverable=n/a | found=unknown gate failure | fix=re-read the manifest and rewrite outputs")
  lines.append(
      "Keep refining files in place. Reply with **Deliverables** listing every required path."
  )
  return "\n".join(lines)


# Self-contained checker executed inside the task container (no harness imports).
CONTAINER_CHECK_SCRIPT = r'''
import csv, hashlib, io, json, math, os, py_compile, re, sys, zipfile
from xml.etree import ElementTree

MANIFEST = sys.argv[1]
XLSX_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NULL!", "#NUM!")
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

def issue(path, problem, fix):
    return {"path": path, "problem": problem, "fix": fix}

def check_zip(path):
    issues = []
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                issues.append(issue(path, "corrupt zip member " + bad, "rewrite a valid zip archive"))
            names = [info for info in archive.infolist() if not info.is_dir()]
            if not names:
                issues.append(issue(path, "zip has no file entries", "add the required non-empty files"))
            elif not any(info.file_size > 0 for info in names):
                issues.append(issue(path, "zip entries are empty", "write non-empty files into the archive"))
    except zipfile.BadZipFile:
        issues.append(issue(path, "not a readable zip archive", "regenerate the zip with zipfile"))
    return issues

def xlsx_errors(path):
    try:
        import openpyxl
    except ImportError:
        openpyxl = None
    found = []
    if openpyxl is not None:
        wb = openpyxl.load_workbook(path, data_only=False, read_only=True)
        try:
            for sheet in wb.worksheets:
                for row in sheet.iter_rows():
                    for cell in row:
                        value = cell.value
                        if value is None:
                            continue
                        text = str(value)
                        if any(tok in text for tok in XLSX_ERRORS):
                            found.append("%s!%s=%s" % (sheet.title, cell.coordinate, text))
                        elif isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                            found.append("%s!%s=%s" % (sheet.title, cell.coordinate, value))
        finally:
            wb.close()
        return found
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            for node in root.findall(".//m:t", NS):
                text = node.text or ""
                if any(tok in text for tok in XLSX_ERRORS) or text.strip().lower() == "nan":
                    found.append("sharedString:" + text)
        for name in names:
            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                xml = archive.read(name).decode("utf-8", "replace")
                for tok in XLSX_ERRORS:
                    if tok in xml:
                        found.append(name + ":" + tok)
    return found

def check_one(path):
    if not os.path.exists(path):
        return [issue(path, "missing", "write the required file at " + path)]
    if not os.path.isfile(path):
        return [issue(path, "not a file", "write a file at " + path)]
    if os.path.getsize(path) <= 0:
        return [issue(path, "empty (0 bytes)", "write non-empty content to " + path)]
    ext = os.path.splitext(path.lower())[1]
    if ext == ".zip":
        return check_zip(path)
    if ext in (".xlsx", ".xls"):
        issues = check_zip(path)
        if issues:
            return issues
        try:
            cells = xlsx_errors(path)
        except Exception as exc:
            return [issue(path, "xlsx failed to load (%s)" % exc, "rewrite a valid workbook")]
        if cells:
            return [issue(path, "spreadsheet error cells: " + ", ".join(cells[:8]), "replace error/NaN cells with computed values")]
        return []
    if ext == ".csv":
        text = open(path, "r", encoding="utf-8", errors="replace").read()
        if not text.strip():
            return [issue(path, "csv is empty", "write header and data rows")]
        out = []
        for ridx, row in enumerate(csv.reader(io.StringIO(text)), start=1):
            for cidx, cell in enumerate(row, start=1):
                value = cell.strip()
                if value.lower() == "nan" or any(tok in value for tok in XLSX_ERRORS):
                    out.append(issue(path, "csv error cell r%sc%s=%s" % (ridx, cidx, value), "replace NaN/error cells"))
                    if len(out) >= 8:
                        return out
        return out
    if ext == ".ifc":
        text = open(path, "r", encoding="utf-8", errors="replace").read()
        issues = []
        if not text.lstrip()[:80].upper().startswith("ISO-10303-21"):
            issues.append(issue(path, "missing ISO-10303-21 IFC header", "write a valid IFC STEP file"))
        upper = text.upper()
        if "HEADER;" not in upper or "DATA;" not in upper:
            issues.append(issue(path, "IFC HEADER/DATA sections missing", "emit HEADER and DATA sections"))
        scanned = []
        i = 0
        n = len(text)
        while i < n:
            if text.startswith("/*", i):
                end = text.find("*/", i + 2)
                i = n if end < 0 else end + 2
                scanned.append(" ")
                continue
            if text[i] == "'":
                i += 1
                while i < n:
                    if text[i] == "'" and i + 1 < n and text[i + 1] == "'":
                        i += 2
                        continue
                    if text[i] == "'":
                        i += 1
                        break
                    i += 1
                scanned.append("''")
                continue
            scanned.append(text[i])
            i += 1
        scanned = "".join(scanned)
        defined = re.findall(r"#(\d+)\s*=", scanned)
        if not defined:
            issues.append(issue(path, "IFC contains no entities", "add IFC entities for the model"))
        malformed = re.findall(r"(?<![0-9.])\d+\.\d*\.(?![0-9])", scanned)
        if malformed:
            issues.append(issue(path, "IFC malformed number %s" % malformed[0], "rewrite numeric literals without a trailing extra decimal point"))
        seen = set()
        dupes = []
        for ident in defined:
            if ident in seen and ident not in dupes:
                dupes.append(ident)
            seen.add(ident)
        if dupes:
            issues.append(issue(path, "IFC duplicate id #%s" % dupes[0], "give every entity a unique #id"))
        missing = sorted(set(re.findall(r"#(\d+)", scanned)) - set(defined), key=lambda item: int(item))
        if missing:
            issues.append(issue(path, "IFC undefined reference #%s" % missing[0], "define every referenced #id in the DATA section"))
        try:
            import ifcopenshell
            import ifcopenshell.geom
        except ImportError:
            ifcopenshell = None
        if ifcopenshell is not None:
            try:
                model = ifcopenshell.open(path)
                settings = ifcopenshell.geom.settings()
                built = 0
                for product in model.by_type("IfcProduct"):
                    if not getattr(product, "Representation", None):
                        continue
                    ifcopenshell.geom.create_shape(settings, product)
                    built += 1
                if built == 0 and model.by_type("IfcProduct"):
                    issues.append(issue(path, "IFC geometry produced no shapes", "add representations that ifcopenshell can mesh"))
            except Exception as exc:
                issues.append(issue(path, "IFC parse/geometry failed (%s)" % exc, "rewrite a valid IFC that ifcopenshell can open"))
        return issues
    if ext == ".py":
        try:
            py_compile.compile(path, doraise=True)
        except py_compile.PyCompileError as exc:
            return [issue(path, "python syntax error (%s)" % exc.msg, "fix the script so py_compile succeeds")]
        return []
    if ext == ".docx":
        issues = check_zip(path)
        if issues:
            return [issue(path, "docx is not a valid Office zip", "regenerate the .docx report")]
        with zipfile.ZipFile(path) as archive:
            if "word/document.xml" not in archive.namelist():
                return [issue(path, "docx missing word/document.xml", "write a real Word document")]
        return []
    if ext == ".pdf":
        data = open(path, "rb").read()
        if not data.startswith(b"%PDF"):
            return [issue(path, "pdf header missing", "write a valid PDF starting with %PDF")]
        return []
    return []

def main():
    manifest = json.load(open(MANIFEST, "r", encoding="utf-8"))
    failures = []
    checked = []
    missing_baseline = False
    for item in manifest.get("deliverables") or []:
        path = item.get("path") or ""
        if not path:
            continue
        checked.append(path)
        failures.extend(check_one(path))
        mode = str(item.get("mode") or "create").strip().lower()
        baseline = str(item.get("baseline_sha256") or "")
        if mode == "modify":
            if not baseline:
                missing_baseline = True
                failures.append(issue(
                    path,
                    "modify target missing baseline hash",
                    "record the pre-worker SHA-256 with sha256sum before editing",
                ))
            elif os.path.isfile(path):
                digest = hashlib.sha256()
                with open(path, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 16), b""):
                        digest.update(chunk)
                if digest.hexdigest() == baseline:
                    failures.append(issue(
                        path,
                        "modify target unchanged",
                        "edit the existing file in place so its SHA-256 changes",
                    ))
    if not checked:
        json.dump({
            "ok": False,
            "status": "unknown",
            "checked": [],
            "failures": [issue(
                "n/a",
                "no deliverable paths listed",
                "list required output paths in the planner JSON and deliverables manifest",
            )],
        }, sys.stdout)
        return
    if missing_baseline:
        json.dump({
            "ok": False,
            "status": "unknown",
            "checked": checked,
            "failures": failures,
        }, sys.stdout)
        return
    json.dump({
        "ok": not failures,
        "status": "pass" if not failures else "fail",
        "checked": checked,
        "failures": failures,
    }, sys.stdout)

if __name__ == "__main__":
    main()
'''
