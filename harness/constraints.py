# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Re-open final deliverables and check task hard constraints against file values."""

from __future__ import annotations

import os
import re
import zipfile
from typing import Any

_HARD_RE = re.compile(
    r"(?P<sent>[^.!?\n]*\b(?:must not|shall not|must|shall|cannot|at least|"
    r"at most|minimum|maximum|no more than|no less than|not exceed|"
    r"clearance|intersect(?:ion|s)?|overlap|clash)\b[^.!?\n]*)",
    re.I,
)
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_UPPER_RE = re.compile(
    r"\b(?:shall not|must not|at most|maximum|no more than|not exceed|cannot exceed)\b",
    re.I,
)
_LOWER_RE = re.compile(
    r"\b(?:at least|minimum|no less than)\b",
    re.I,
)
_GEOM_RE = re.compile(r"\b(?:intersect(?:ion|s)?|overlap|clash|clearance)\b", re.I)
_TRIVIAL_HARD_RE = re.compile(
    r"\b(calculat|comput|simulat|optimiz|constraint|shall|must not|intersect|"
    r"clash|clearance|mesh|iteration|finite[- ]element)\w*\b",
    re.I,
)


def extract_hard_constraints(task: str) -> list[str]:
  found: list[str] = []
  for match in _HARD_RE.finditer(task or ""):
    sent = " ".join(match.group("sent").split())
    if sent and sent not in found:
      found.append(sent)
  return found


def is_trivial_task(instruction: str, deliverable_count: int = 0) -> bool:
  """Skip extra model stages only for short tasks without hard-constraint language."""
  text = instruction or ""
  if len(text) > 1200:
    return False
  if deliverable_count > 2:
    return False
  if _TRIVIAL_HARD_RE.search(text):
    return False
  return True


def _read_text(path: str) -> str:
  with open(path, "rb") as handle:
    data = handle.read()
  lower = path.lower()
  if lower.endswith((".xlsx", ".docx", ".zip")):
    try:
      with zipfile.ZipFile(path) as archive:
        chunks = []
        for name in archive.namelist():
          if name.endswith((".xml", ".csv", ".txt", ".json")):
            chunks.append(archive.read(name).decode("utf-8", "replace"))
        return "\n".join(chunks)
    except (OSError, zipfile.BadZipFile):
      return data.decode("utf-8", "replace")
  return data.decode("utf-8", "replace")


def reopen_deliverable(path: str) -> dict[str, Any]:
  """Read the finished file from disk; never trust an earlier in-memory summary."""
  record: dict[str, Any] = {
      "path": path,
      "exists": os.path.isfile(path),
      "text": "",
      "numbers": [],
      "geometry": "unavailable",
  }
  if not record["exists"]:
    return record
  try:
    text = _read_text(path)
  except OSError:
    return record
  record["text"] = text
  record["numbers"] = [float(tok) for tok in _NUM_RE.findall(text)]
  if path.lower().endswith(".ifc"):
    record["geometry"] = _ifc_geometry_status(path)
  return record


def _ifc_geometry_status(path: str) -> str:
  try:
    import ifcopenshell
    import ifcopenshell.geom
  except ImportError:
    return "unavailable"
  try:
    model = ifcopenshell.open(path)
    settings = ifcopenshell.geom.settings()
    boxes = []
    for product in model.by_type("IfcProduct"):
      if not getattr(product, "Representation", None):
        continue
      shape = ifcopenshell.geom.create_shape(settings, product)
      verts = list(getattr(shape.geometry, "verts", []) or [])
      if len(verts) < 3:
        continue
      xs, ys, zs = verts[0::3], verts[1::3], verts[2::3]
      boxes.append((min(xs), min(ys), min(zs), max(xs), max(ys), max(zs), product.id()))
    return boxes
  except Exception:
    return "error"


def _boxes_intersect(a: tuple, b: tuple) -> bool:
  return not (
      a[3] < b[0] or b[3] < a[0]
      or a[4] < b[1] or b[4] < a[1]
      or a[5] < b[2] or b[5] < a[2]
  )


def _geometry_intersection_status(files: dict[str, dict[str, Any]]) -> str:
  boxes: list[tuple] = []
  saw_ifc = False
  for record in files.values():
    geom = record.get("geometry")
    if geom == "unavailable":
      if str(record.get("path") or "").lower().endswith(".ifc"):
        return "unverified"
      continue
    if geom == "error":
      return "unverified"
    if isinstance(geom, list):
      saw_ifc = True
      boxes.extend(geom)
  if not saw_ifc:
    return "unverified"
  for i, left in enumerate(boxes):
    for right in boxes[i + 1 :]:
      if left[6] != right[6] and _boxes_intersect(left, right):
        return "fail"
  return "pass"


def _constraint_limit(constraint: str) -> tuple[str, float] | None:
  nums = [float(tok) for tok in _NUM_RE.findall(constraint)]
  if not nums:
    return None
  limit = nums[-1]
  if _UPPER_RE.search(constraint):
    return "upper", limit
  if _LOWER_RE.search(constraint):
    return "lower", limit
  return None


def _values_for_constraint(constraint: str, files: dict[str, dict[str, Any]]) -> list[float]:
  values: list[float] = []
  words = [
      tok.lower()
      for tok in re.findall(r"[A-Za-z]{4,}", constraint)
      if tok.lower() not in {
          "must", "shall", "least", "most", "minimum", "maximum", "more",
          "than", "less", "exceed", "cannot", "with", "from", "that", "this",
          "have", "been", "will", "into", "onto",
      }
  ]
  all_numbers: list[float] = []
  for record in files.values():
    text = str(record.get("text") or "")
    all_numbers.extend(float(n) for n in record.get("numbers") or [])
    for line in text.splitlines():
      lower = line.lower()
      if words and not any(word in lower for word in words):
        continue
      values.extend(float(tok) for tok in _NUM_RE.findall(line))
  if values:
    return values
  if len(all_numbers) == 1:
    return all_numbers
  return []


def evaluate_constraint(
    constraint: str,
    files: dict[str, dict[str, Any]],
) -> dict[str, str]:
  if _GEOM_RE.search(constraint):
    status = _geometry_intersection_status(files)
    return {
        "constraint": constraint,
        "status": status,
        "evidence": (
            "geometric intersection check"
            if status != "unverified"
            else "geometry could not be rebuilt from the deliverable"
        ),
    }
  limit = _constraint_limit(constraint)
  values = _values_for_constraint(constraint, files)
  if limit is None or not values:
    return {
        "constraint": constraint,
        "status": "unverified",
        "evidence": "no comparable value was read from the reopened deliverable",
    }
  kind, bound = limit
  if kind == "upper":
    failed = [value for value in values if value > bound]
    return {
        "constraint": constraint,
        "status": "fail" if failed else "pass",
        "evidence": f"limit<={bound}; values={values[:8]}",
    }
  failed = [value for value in values if value < bound]
  return {
      "constraint": constraint,
      "status": "fail" if failed else "pass",
      "evidence": f"limit>={bound}; values={values[:8]}",
  }


def check_hard_constraints(task: str, paths: list[str]) -> dict[str, Any]:
  """Re-open every deliverable and score each hard constraint as pass/fail/unverified."""
  files = {path: reopen_deliverable(path) for path in paths if path}
  results = [
      evaluate_constraint(constraint, files)
      for constraint in extract_hard_constraints(task)
  ]
  failed = [row for row in results if row["status"] == "fail"]
  unverified = [row for row in results if row["status"] == "unverified"]
  if failed:
    status = "fail"
  elif unverified:
    status = "unverified"
  else:
    status = "pass"
  return {
      "ok": status == "pass",
      "status": status,
      "checked": list(files),
      "results": results,
      "unverified": unverified,
      "failures": failed,
  }


def constraint_report_text(report: dict[str, Any]) -> str:
  lines = [f"constraint check: {report.get('status')}"]
  for row in report.get("results") or []:
    lines.append(
        f"- {row.get('status')}: {row.get('constraint')} | {row.get('evidence')}"
    )
  return "\n".join(lines)


def main() -> None:
  import json
  import sys

  task = open(sys.argv[1], encoding="utf-8").read()
  paths = json.load(open(sys.argv[2], encoding="utf-8"))
  json.dump(check_hard_constraints(task, list(paths)), sys.stdout)


if __name__ == "__main__":
  main()
