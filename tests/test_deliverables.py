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
    attach_modify_hashes,
    completion_repair_budget,
    evaluate_manifest,
    file_sha256,
    gate_allows_early_exit,
    missing_modify_baselines,
    modify_hash_targets,
    parse_deliverables,
    parse_planner_deliverables,
    parse_sha256sum_output,
    promote_preexisting_outputs,
    repair_prompt,
    restore_modify_baselines,
    select_deliverables,
    sha256sum_command,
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
      "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\n"
      "FILE_NAME('m','',(''),(''),'','','');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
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
  assert planned[0]["mode"] == "create"
  items = select_deliverables(instruction, plan, "/app/files/task", set())
  assert [item["path"] for item in items] == ["/app/files/task/output/submission.zip"]


def test_planner_json_accepts_create_and_modify_objects():
  plan = """
```json
{"deliverables": [
  {"path": "output/model.ifc", "mode": "create"},
  {"path": "inputs/schedule.xlsx", "mode": "modify"},
  "output/summary.csv"
]}
```
"""
  planned = parse_planner_deliverables(plan, "/app/files/task")
  by_path = {item["path"]: item["mode"] for item in planned}
  assert by_path["/app/files/task/output/model.ifc"] == "create"
  assert by_path["/app/files/task/inputs/schedule.xlsx"] == "modify"
  assert by_path["/app/files/task/output/summary.csv"] == "create"


def test_modify_mode_keeps_preexisting_file_without_filename_in_task():
  instruction = "Correct the provided workbook, then write the IFC model."
  plan = """
```json
{"deliverables": [
  {"path": "inputs/schedule.xlsx", "mode": "modify"},
  {"path": "docs/site_plan.pdf", "mode": "create"},
  {"path": "output/model.ifc", "mode": "create"}
]}
```
"""
  preexisting = {
      "/app/files/task/inputs/schedule.xlsx",
      "/app/files/task/docs/site_plan.pdf",
  }
  items = select_deliverables(instruction, plan, "/app/files/task", preexisting)
  by_path = {item["path"]: item["mode"] for item in items}
  assert by_path["/app/files/task/inputs/schedule.xlsx"] == "modify"
  assert by_path["/app/files/task/docs/site_plan.pdf"] == "modify"
  assert by_path["/app/files/task/output/model.ifc"] == "create"


def test_unchanged_modify_target_fails_gate(tmp_path: Path):
  path = tmp_path / "inputs" / "schedule.xlsx"
  _valid_xlsx(path)
  items = attach_modify_hashes(
      [{"path": str(path), "mode": "modify"}],
  )
  assert items[0]["baseline_sha256"] == file_sha256(str(path))
  report = evaluate_manifest({"deliverables": items})
  assert report["ok"] is False
  assert any("unchanged" in item["problem"] for item in report["failures"])
  path.write_bytes(path.read_bytes() + b" ")
  changed = evaluate_manifest({"deliverables": items})
  # Appending bytes makes a non-xlsx; the gate must still see a content change
  # rather than the unchanged-hash failure.
  assert not any("unchanged" in item["problem"] for item in changed["failures"])
  restored = restore_modify_baselines(
      [{"path": "inputs/schedule.xlsx", "mode": "modify"}],
      {str(path): items[0]["baseline_sha256"]},
      str(tmp_path),
  )
  assert restored[0]["baseline_sha256"] == items[0]["baseline_sha256"]


def test_unknown_status_allows_one_repair_and_asks_for_manifest_paths():
  report = evaluate_manifest({"deliverables": []})
  assert completion_repair_budget(report, 0) == 1
  assert completion_repair_budget(report, 1) == 0
  prompt = repair_prompt(report)
  assert "_work/deliverables.json" in prompt
  assert "real output paths" in prompt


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


def test_container_script_fails_unchanged_modify_target(tmp_path: Path):
  path = tmp_path / "sheet.csv"
  _write(path, "item,qty\nbeam,2\n")
  digest = file_sha256(str(path))
  manifest_path = tmp_path / "deliverables.json"
  script_path = tmp_path / "check_deliverables.py"
  manifest_path.write_text(
      json.dumps({
          "deliverables": [{
              "path": str(path),
              "mode": "modify",
              "baseline_sha256": digest,
          }]
      }),
      encoding="utf-8",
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
  assert any("unchanged" in item["problem"] for item in report["failures"])


def test_sha256sum_hashes_only_modify_targets_including_file_over_10mb(tmp_path: Path):
  modify_path = tmp_path / "inputs" / "model.bin"
  other_path = tmp_path / "docs" / "notes.txt"
  modify_path.parent.mkdir(parents=True, exist_ok=True)
  other_path.parent.mkdir(parents=True, exist_ok=True)
  modify_path.write_bytes(b"a" * (10 * 1024 * 1024 + 1))
  other_path.write_text("provided input\n", encoding="utf-8")
  items = [
      {"path": str(modify_path), "mode": "modify"},
      {"path": str(other_path), "mode": "create"},
      {"path": str(tmp_path / "output" / "summary.csv"), "mode": "create"},
  ]
  targets = modify_hash_targets(items)
  assert targets == [str(modify_path)]
  assert str(other_path) not in targets
  command = sha256sum_command(targets)
  assert command.startswith("sha256sum -- ")
  assert str(modify_path) in command
  assert str(other_path) not in command
  import subprocess

  proc = subprocess.run(
      ["sha256sum", "--", str(modify_path)],
      check=True,
      capture_output=True,
      text=True,
  )
  parsed = parse_sha256sum_output(proc.stdout)
  digest = parsed[str(modify_path)]
  assert digest == file_sha256(str(modify_path))
  assert modify_path.stat().st_size > 10 * 1024 * 1024
  preexisting_paths = [str(modify_path), str(other_path)]
  assert other_path.name in {Path(path).name for path in preexisting_paths}


def test_missing_modify_baseline_sets_unknown_not_pass(tmp_path: Path):
  path = tmp_path / "sheet.csv"
  _write(path, "item,qty\nbeam,2\n")
  items = [{"path": str(path), "mode": "modify"}]
  assert missing_modify_baselines(items) == [str(path)]
  report = evaluate_manifest({"deliverables": items})
  assert report["ok"] is False
  assert report["status"] == "unknown"
  assert report["status"] != "pass"
  assert any("baseline" in item["problem"] for item in report["failures"])
  prompt = repair_prompt(report)
  assert "baseline" in prompt


def test_container_script_missing_modify_baseline_is_unknown(tmp_path: Path):
  path = tmp_path / "sheet.csv"
  _write(path, "item,qty\nbeam,2\n")
  manifest_path = tmp_path / "deliverables.json"
  script_path = tmp_path / "check_deliverables.py"
  manifest_path.write_text(
      json.dumps({"deliverables": [{"path": str(path), "mode": "modify"}]}),
      encoding="utf-8",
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
  assert report["status"] == "unknown"
  assert any("baseline" in item["problem"] for item in report["failures"])


def test_reload_keeps_preexisting_outputs_as_modify():
  preexisting = {
      "/app/files/task/inputs/schedule.xlsx",
      "/app/files/task/docs/site_plan.pdf",
  }
  reloaded = [
      {"path": "inputs/schedule.xlsx", "mode": "create"},
      {"path": "docs/site_plan.pdf", "mode": "modify"},
      {"path": "output/model.ifc", "mode": "create"},
  ]
  kept = promote_preexisting_outputs(
      reloaded, preexisting, "/app/files/task"
  )
  kept_paths = {item["path"]: item["mode"] for item in kept}
  assert kept_paths["/app/files/task/inputs/schedule.xlsx"] == "modify"
  assert kept_paths["/app/files/task/docs/site_plan.pdf"] == "modify"
  assert kept_paths["/app/files/task/output/model.ifc"] == "create"
