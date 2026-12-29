# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for deliverable parsing and the completion gate."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

from harness.deliverables import (
    CONTAINER_CHECK_SCRIPT,
    evaluate_manifest,
    gate_allows_early_exit,
    parse_deliverables,
    parse_planner_deliverables,
    repair_prompt,
    select_deliverables,
)


INSTRUCTION = """
Read the provided drawings in docs/site_plan.pdf.
Write the IFC model to output/model.ifc.
Submit output/submission.zip containing the spreadsheet output/results.xlsx
and the memo output/review.docx. Also export output/summary.csv and
output/report.pdf. Place the solver script at output/solve_route.py.
"""


def _write(path: Path, data: bytes | str) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  if isinstance(data, str):
    path.write_text(data, encoding="utf-8")
  else:
    path.write_bytes(data)


def _valid_ifc() -> str:
  return (
      "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
      "DATA;\n#1=IFCPROJECT('guid',$,'site',$,$,$,$,$,$);\nENDSEC;\n"
      "END-ISO-10303-21;\n"
  )


def _valid_zip(path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with zipfile.ZipFile(path, "w") as archive:
    archive.writestr("results.csv", "item,qty\nbeam,2\n")


def _valid_docx(path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with zipfile.ZipFile(path, "w") as archive:
    archive.writestr("word/document.xml", "<w:document>memo</w:document>")
    archive.writestr("[Content_Types].xml", "<Types></Types>")


def _valid_xlsx(path: Path, cell_xml: str = '<c r="A1"><v>12</v></c>') -> None:
  """Write a minimal Office Open XML workbook openpyxl and the XML fallback can load."""
  path.parent.mkdir(parents=True, exist_ok=True)
  content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>
"""
  rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>
"""
  workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Sheet1" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>
"""
  workbook_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>
"""
  sheet = (
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
      f'<sheetData><row r="1">{cell_xml}</row></sheetData>'
      "</worksheet>"
  )
  styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>
  <fills count="1"><fill><patternFill patternType="none"/></fill></fills>
  <borders count="1"><border/></borders>
  <cellStyleXfs count="1"><xf/></cellStyleXfs>
  <cellXfs count="1"><xf/></cellXfs>
</styleSheet>
"""
  with zipfile.ZipFile(path, "w") as archive:
    archive.writestr("[Content_Types].xml", content_types)
    archive.writestr("_rels/.rels", rels)
    archive.writestr("xl/workbook.xml", workbook)
    archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
    archive.writestr("xl/worksheets/sheet1.xml", sheet)
    archive.writestr("xl/styles.xml", styles)


def test_parse_extracts_required_output_paths_without_task_names():
  items = parse_deliverables(INSTRUCTION, "/app/files/task")
  paths = {item["path"] for item in items}
  assert "/app/files/task/output/model.ifc" in paths
  assert "/app/files/task/output/submission.zip" in paths
  assert "/app/files/task/output/results.xlsx" in paths
  assert "/app/files/task/output/review.docx" in paths
  assert "/app/files/task/output/summary.csv" in paths
  assert "/app/files/task/output/report.pdf" in paths
  assert "/app/files/task/output/solve_route.py" in paths
  assert "/app/files/task/docs/site_plan.pdf" not in paths


def test_missing_and_empty_deliverables_fail(tmp_path: Path):
  empty = tmp_path / "output" / "model.ifc"
  _write(empty, "")
  manifest = {
      "deliverables": [
          {"path": str(tmp_path / "output" / "submission.zip")},
          {"path": str(empty)},
      ]
  }
  report = evaluate_manifest(manifest)
  assert report["ok"] is False
  problems = {item["path"]: item["problem"] for item in report["failures"]}
  assert "missing" in problems[str(tmp_path / "output" / "submission.zip")]
  assert "empty" in problems[str(empty)]
  prompt = repair_prompt(report)
  assert "submission.zip" in prompt
  assert "fix=" in prompt


def test_corrupt_zip_fails(tmp_path: Path):
  bad = tmp_path / "output" / "submission.zip"
  _write(bad, b"this is not a zip")
  report = evaluate_manifest({"deliverables": [{"path": str(bad)}]})
  assert report["ok"] is False
  assert any("zip" in item["problem"] for item in report["failures"])


def test_valid_deliverable_set_passes(tmp_path: Path):
  root = tmp_path / "work"
  _write(root / "output" / "model.ifc", _valid_ifc())
  _valid_zip(root / "output" / "submission.zip")
  _valid_xlsx(root / "output" / "results.xlsx")
  _valid_docx(root / "output" / "review.docx")
  _write(root / "output" / "summary.csv", "item,qty\nbeam,2\n")
  _write(root / "output" / "report.pdf", b"%PDF-1.4\n1 0 obj<<>>endobj\n%%EOF\n")
  _write(root / "output" / "solve_route.py", "def main():\n    return 1\n")
  manifest = {
      "deliverables": [
          {"path": str(root / "output" / "model.ifc")},
          {"path": str(root / "output" / "submission.zip")},
          {"path": str(root / "output" / "results.xlsx")},
          {"path": str(root / "output" / "review.docx")},
          {"path": str(root / "output" / "summary.csv")},
          {"path": str(root / "output" / "report.pdf")},
          {"path": str(root / "output" / "solve_route.py")},
      ]
  }
  report = evaluate_manifest(manifest)
  assert report["ok"] is True, report
  assert report["failures"] == []


def test_xlsx_error_cells_fail(tmp_path: Path):
  path = tmp_path / "bad.xlsx"
  _valid_xlsx(path, cell_xml='<c r="A1" t="e"><v>#REF!</v></c>')
  report = evaluate_manifest({"deliverables": [{"path": str(path)}]})
  assert report["ok"] is False
  assert any("error cells" in item["problem"] for item in report["failures"])


def test_empty_manifest_is_unknown_and_blocks_early_exit():
  report = evaluate_manifest({"deliverables": []})
  assert report["ok"] is False
  assert report["status"] == "unknown"
  assert report["checked"] == []
  assert gate_allows_early_exit(report) is False
  assert gate_allows_early_exit({"ok": True, "status": "unknown", "checked": []}) is False
  assert gate_allows_early_exit({"ok": True, "checked": ["/tmp/out.pdf"]}) is True


def test_preexisting_inputs_are_not_deliverables_unless_inplace():
  instruction = (
      "Read the provided workbook inputs/schedule.xlsx. "
      "Write the IFC model to output/model.ifc."
  )
  preexisting = {
      "/app/files/task/inputs/schedule.xlsx",
      "/app/files/task/docs/site_plan.pdf",
  }
  items = select_deliverables(instruction, "", "/app/files/task", preexisting)
  paths = {item["path"] for item in items}
  assert "/app/files/task/output/model.ifc" in paths
  assert "/app/files/task/inputs/schedule.xlsx" not in paths

  inplace = (
      "Update inputs/schedule.xlsx in place with the corrected quantities. "
      "Write the IFC model to output/model.ifc."
  )
  kept = select_deliverables(inplace, "", "/app/files/task", preexisting)
  kept_paths = {item["path"] for item in kept}
  assert "/app/files/task/inputs/schedule.xlsx" in kept_paths
  assert "/app/files/task/output/model.ifc" in kept_paths


def test_planner_json_is_main_deliverable_source():
  instruction = "Write output/model.ifc and also export output/summary.csv."
  plan = """
## Deliverables
Create the submission archive only.
```json
{"deliverables": ["output/submission.zip"]}
```
"""
  planned = parse_planner_deliverables(plan, "/app/files/task")
  assert [item["path"] for item in planned] == ["/app/files/task/output/submission.zip"]
  items = select_deliverables(instruction, plan, "/app/files/task", set())
  assert [item["path"] for item in items] == ["/app/files/task/output/submission.zip"]


def test_container_script_matches_local_gate(tmp_path: Path):
  bad = tmp_path / "submission.zip"
  _write(bad, b"nope")
  manifest_path = tmp_path / "deliverables.json"
  script_path = tmp_path / "check_deliverables.py"
  manifest_path.write_text(
      json.dumps({"deliverables": [{"path": str(bad)}]}), encoding="utf-8"
  )
  script_path.write_text(CONTAINER_CHECK_SCRIPT, encoding="utf-8")
  import subprocess
  import sys

  proc = subprocess.run(
      [sys.executable, str(script_path), str(manifest_path)],
      check=False,
      capture_output=True,
      text=True,
  )
  assert proc.returncode == 0, proc.stderr
  report = json.loads(proc.stdout)
  assert report["ok"] is False


def test_container_script_empty_manifest_is_unknown(tmp_path: Path):
  manifest_path = tmp_path / "deliverables.json"
  script_path = tmp_path / "check_deliverables.py"
  manifest_path.write_text(json.dumps({"deliverables": []}), encoding="utf-8")
  script_path.write_text(CONTAINER_CHECK_SCRIPT, encoding="utf-8")
  import subprocess
  import sys

  proc = subprocess.run(
      [sys.executable, str(script_path), str(manifest_path)],
      check=False,
      capture_output=True,
      text=True,
  )
  assert proc.returncode == 0, proc.stderr
  report = json.loads(proc.stdout)
  assert report["ok"] is False
  assert report["status"] == "unknown"
