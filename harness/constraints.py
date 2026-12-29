# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Re-open final deliverables and list hard constraints as unverified until measured."""

from __future__ import annotations

import json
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
_TEXT_OUT_RE = re.compile(r"\b[\w./-]+\.(?:txt|md)\b", re.I)
_CONTENT_GIVEN_RE = re.compile(
    r"\b(?:with the (?:word|text|content)|containing the (?:word|text)|"
    r"that says|whose content is)\b",
    re.I,
)
_NONTRIVIAL_RE = re.compile(
    r"\b(review|design|memo|calculat\w*|input|provided|drawing|workbook|"
    r"spreadsheet|ifc|xlsx|pdf|docx|brief)\b",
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
  """Trivial only when the task asks for one simple text file with given content."""
  text = instruction or ""
  if deliverable_count > 1:
    return False
  if _NONTRIVIAL_RE.search(text):
    return False
  outputs = _TEXT_OUT_RE.findall(text)
  if len(set(outputs)) != 1:
    return False
  return bool(_CONTENT_GIVEN_RE.search(text))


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
  }
  if not record["exists"]:
    return record
  try:
    record["text"] = _read_text(path)
  except OSError:
    return record
  return record


_BRIEF_PATH_RE = re.compile(
    r"(?:^|[\s`\"'(])((?:[\w.-]+/)*[\w.-]+\.(?:txt|md|csv|json))",
    re.I,
)


def task_with_briefs(task: str, workdir: str = "") -> str:
  """Append readable brief/input files named in the task."""
  chunks = [task or ""]
  seen: set[str] = set()
  for match in _BRIEF_PATH_RE.finditer(task or ""):
    raw = match.group(1)
    candidates = [raw]
    if workdir and not os.path.isabs(raw):
      candidates.append(os.path.join(workdir, raw))
    for path in candidates:
      if path in seen or not os.path.isfile(path):
        continue
      seen.add(path)
      try:
        chunks.append(reopen_deliverable(path).get("text") or "")
      except OSError:
        continue
  return "\n".join(chunk for chunk in chunks if chunk)


def check_hard_constraints(
    task: str,
    paths: list[str],
    workdir: str = "",
) -> dict[str, Any]:
  """Re-open deliverables and mark every hard constraint unverified.

  This module never scores pass or fail. Measurement belongs to the verifier
  script that reads the reopened files.
  """
  files = {path: reopen_deliverable(path) for path in paths if path}
  source = task_with_briefs(task, workdir)
  results = [
      {
          "constraint": constraint,
          "status": "unverified",
          "evidence": "not measured from the reopened deliverable",
      }
      for constraint in extract_hard_constraints(source)
  ]
  return {
      "ok": False if results else True,
      "status": "unverified" if results else "none",
      "checked": list(files),
      "results": results,
      "unverified": results,
      "failures": [],
  }


def parse_measure_payload(text: str) -> Any:
  """Parse measure.py JSON, including pretty-printed multi-line output."""
  blob = (text or "").strip()
  if not blob:
    raise ValueError("empty measure.py output")
  try:
    return json.loads(blob)
  except json.JSONDecodeError:
    starts = [idx for idx in (blob.find("{"), blob.find("[")) if idx >= 0]
    if not starts:
      raise
    return json.loads(blob[min(starts) :])


def _normalize_measurement(row: dict[str, Any]) -> dict[str, Any] | None:
  constraint = str(row.get("constraint") or "").strip()
  if not constraint:
    return None
  status = str(row.get("status") or "unverified").lower()
  if status not in {"pass", "fail", "unverified"}:
    status = "unverified"
  return {
      "constraint": constraint,
      "status": status,
      "evidence": str(row.get("evidence") or "measured from the reopened deliverable"),
  }


def merge_measurements(
    report: dict[str, Any],
    measurements: list[dict[str, Any]] | None,
) -> dict[str, Any]:
  """Keep every measure.py row. Extracted sentences are only a leftover checklist."""
  results: list[dict[str, Any]] = []
  measured_keys: set[str] = set()
  for row in measurements or []:
    if not isinstance(row, dict):
      continue
    normalized = _normalize_measurement(row)
    if not normalized:
      continue
    results.append(normalized)
    measured_keys.add(normalized["constraint"])
  for row in report.get("results") or []:
    key = str(row.get("constraint") or "")
    if key and key not in measured_keys:
      results.append({
          "constraint": key,
          "status": "unverified",
          "evidence": "not measured from the reopened deliverable",
      })
  failed = [row for row in results if row["status"] == "fail"]
  unverified = [row for row in results if row["status"] == "unverified"]
  if failed:
    status = "fail"
  elif unverified:
    status = "unverified"
  elif results:
    status = "measured"
  else:
    status = "none"
  return {
      "ok": status in {"measured", "none"} and not failed and not unverified,
      "status": status,
      "checked": report.get("checked") or [],
      "results": results,
      "unverified": unverified,
      "failures": failed,
  }


def unverified_report(reason: str, report: dict[str, Any] | None = None) -> dict[str, Any]:
  """Mark constraints unverified after a measurement script crash or parse error."""
  base = dict(report or {})
  results = []
  for row in base.get("results") or []:
    results.append({
        "constraint": str(row.get("constraint") or "hard constraints from the task"),
        "status": "unverified",
        "evidence": reason,
    })
  if not results:
    results = [{
        "constraint": "hard constraints from the task",
        "status": "unverified",
        "evidence": reason,
    }]
  return {
      "ok": False,
      "status": "unverified",
      "checked": base.get("checked") or [],
      "results": results,
      "unverified": results,
      "failures": [],
  }


def constraint_report_text(report: dict[str, Any]) -> str:
  lines = [f"constraint check: {report.get('status')}"]
  for row in report.get("results") or []:
    lines.append(
        f"- {row.get('status')}: {row.get('constraint')} | {row.get('evidence')}"
    )
  return "\n".join(lines)


def constraint_gaps_block(report: dict[str, Any]) -> str:
  """Numbered CONSTRAINT GAPS for measured failures only."""
  failures = report.get("failures") or []
  if not failures:
    return ""
  lines = ["CONSTRAINT GAPS:"]
  for index, row in enumerate(failures, start=1):
    lines.append(
        f"{index}. deliverable=n/a | check={row.get('constraint')} |"
        f" found={row.get('evidence')} | required=per task |"
        " fix=correct the deliverable so the measured constraint holds"
    )
  return "\n".join(lines)


def main() -> None:
  import json
  import sys

  task = open(sys.argv[1], encoding="utf-8").read()
  paths = json.load(open(sys.argv[2], encoding="utf-8"))
  workdir = sys.argv[3] if len(sys.argv) > 3 else ""
  json.dump(check_hard_constraints(task, list(paths), workdir), sys.stdout)


if __name__ == "__main__":
  main()
