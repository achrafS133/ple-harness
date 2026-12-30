# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for IFC schema and geometry validation."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from harness import ifc_check, solve
from harness.deliverables import CONTAINER_CHECK_SCRIPT, check_one

GUID = "0YvctVUKr0kugbFTf53O9L"
BODY = f"""
#1=IFCPROJECT('{GUID}',$,'p',$,$,$,$,(#5),#3);
#2=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#3=IFCUNITASSIGNMENT((#2));
#4=IFCCARTESIANPOINT((0.,0.,0.));
#5=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#7,$);
#6=IFCDIRECTION((0.,0.,1.));
#7=IFCAXIS2PLACEMENT3D(#4,#6,$);
#8=IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#5,$,.MODEL_VIEW.,$);
#9=IFCLOCALPLACEMENT($,#7);
#10=IFCCARTESIANPOINTLIST2D(((0.,0.),(4.,0.),(4.,3.),(0.,3.),(0.,0.)));
#11=IFCINDEXEDPOLYCURVE(#10,(IFCLINEINDEX((1,2,3,4,5))),$);
#12=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#11);
#13=IFCDIRECTION((0.,0.,1.));
#14=IFCEXTRUDEDAREASOLID(#12,#7,#13,2.5);
#15=IFCSHAPEREPRESENTATION(#8,'Body','SweptSolid',(#14));
#16=IFCPRODUCTDEFINITIONSHAPE($,$,(#15));
#17=IFCWALL('{GUID}',$,'it''s; a wall',$,$,#9,#16,$,.NOTDEFINED.);
#18=IFCPROPERTYSINGLEVALUE('Load',$,IFCREAL(5),$);
"""


def _ifc(body: str = BODY, schema: str = "IFC4") -> str:
  return (
      "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\n"
      "FILE_NAME('m.ifc','2026-01-01T00:00:00',(''),(''),'','','');\n"
      f"FILE_SCHEMA(('{schema}'));\nENDSEC;\nDATA;\n/* model */{body}ENDSEC;\nEND-ISO-10303-21;\n"
  )


def _problems(old: str, new: str) -> str:
  assert old in BODY
  return "\n".join(f"{p} | {f}" for p, f in ifc_check.ifc_model_issues(_ifc(BODY.replace(old, new))))


def test_valid_model_passes():
  assert ifc_check.ifc_model_issues(_ifc()) == []
  assert ifc_check.ifc_model_issues(_ifc(schema="IFC4X3_ADD2")) == []


def test_ifc2x3_model_passes_and_unknown_schema_is_skipped():
  body = f"""
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCAXIS2PLACEMENT3D(#1,$,$);
#3=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#2,$);
#4=IFCDIRECTION((0.,0.,1.));
#5=IFCAXIS2PLACEMENT2D(#6,$);
#6=IFCCARTESIANPOINT((0.,0.));
#7=IFCRECTANGLEPROFILEDEF(.AREA.,$,#5,2.,3.);
#8=IFCEXTRUDEDAREASOLID(#7,#2,#4,1.);
#9=IFCSHAPEREPRESENTATION(#3,'Body','SweptSolid',(#8));
#10=IFCPRODUCTDEFINITIONSHAPE($,$,(#9));
#11=IFCWALL('{GUID}',$,'w',$,$,$,#10,$);
"""
  assert ifc_check.ifc_model_issues(_ifc(body, "IFC2X3")) == []
  assert ifc_check.ifc_model_issues(_ifc("#1=IFCWHATEVER(1);", "IFC9")) == []


@pytest.mark.parametrize("old,new,expected", [
    ("(#14)", "(14)", "write #14"),
    ("(#15)", "(15)", "write #15"),
    ("#9,#16", "9,#16", "write #9"),
    ("(#14)", "#14", "write (#14)"),
    ("(((0.,0.),(4.,0.),(4.,3.),(0.,3.),(0.,0.)))", "((((0.,0.),(4.,0.),(4.,3.))))", "extra level"),
    ("#12,#7,#13", "#7,#12,#13", "IfcProfileDef but #7 is IfcAxis2Placement3D"),
    ("IFCWALL(", "IFCWAL(", "IFCWAL"),
    ("#13,2.5)", "#13)", "has 3 attributes"),
    ("#13,2.5)", "#13,2.5,1.)", "has 5 attributes"),
    ("#13,2.5)", "#13,$)", "Depth is required"),
    ("#13,2.5)", "#13,None)", "unquoted value"),
    ("#13,2.5)", "#13,'2.5')", "expects a number"),
    ("IFCREAL(5)", "IFCNOTATYPE(5)", "unknown IFC type"),
    ("IFCREAL(5)", "IFCREAL()", "exactly one value"),
])
def test_schema_errors(old, new, expected):
  assert expected in _problems(old, new)


@pytest.mark.parametrize("old,new,expected", [
    ("#13,2.5)", "#13,0.)", "greater than 0"),
    ("#13=IFCDIRECTION((0.,0.,1.))", "#13=IFCDIRECTION((0.,0.,0.))", "zero-length"),
    ("#13=IFCDIRECTION((0.,0.,1.))", "#13=IFCDIRECTION((1.,0.,0.))", "profile plane"),
    ("(1,2,3,4,5)", "(1,2,3,4,9)", "point index 9"),
    ("((0.,0.),(4.,0.),(4.,3.),(0.,3.),(0.,0.))", "((0.,0.),(1.,0.),(2.,0.),(3.,0.),(0.,0.))", "no area"),
    ("(#14)", "()", "no geometry items"),
    ("IFCLOCALPLACEMENT($,", "IFCLOCALPLACEMENT(#9,", "placement cycle"),
])
def test_geometry_errors(old, new, expected):
  assert expected in _problems(old, new)


def test_missing_header_entry():
  issues = ifc_check.ifc_model_issues(_ifc().replace("FILE_DESCRIPTION((''),'2;1');", ""))
  assert "FILE_DESCRIPTION" in issues[0][0]


def test_repeated_errors_are_grouped():
  extra = "".join(f"#{100 + i}=IFCPRODUCTDEFINITIONSHAPE($,$,(15));\n" for i in range(5))
  issues = ifc_check.ifc_model_issues(_ifc(BODY + extra))
  assert len(issues) == 1 and "4 more like it" in issues[0][0]


def test_gate_and_container_script_agree(tmp_path: Path):
  good, bad = tmp_path / "good.ifc", tmp_path / "bad.ifc"
  good.write_text(_ifc(), encoding="utf-8")
  bad.write_text(_ifc(BODY.replace("(#14)", "(14)")), encoding="utf-8")
  assert check_one(str(good)) == []
  local = check_one(str(bad))
  assert local and "IfcShapeRepresentation.Items" in local[0]["problem"]

  script, manifest = tmp_path / "check.py", tmp_path / "m.json"
  script.write_text(CONTAINER_CHECK_SCRIPT, encoding="utf-8")
  manifest.write_text(json.dumps({"deliverables": [{"path": str(good)}, {"path": str(bad)}]}))
  proc = subprocess.run([sys.executable, str(script), str(manifest)], capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  assert json.loads(proc.stdout)["failures"] == local


def test_mesh_skipped_without_ifcopenshell(monkeypatch):
  monkeypatch.setattr(ifc_check, "ifc_has_mesher", lambda: False)
  assert ifc_check.ifc_mesh_issues("missing.ifc") == []


@pytest.mark.skipif(not ifc_check.ifc_has_mesher(), reason="ifcopenshell not installed")
def test_mesh_with_ifcopenshell(tmp_path: Path):
  path = tmp_path / "m.ifc"
  path.write_text(_ifc(), encoding="utf-8")
  assert ifc_check.ifc_mesh_issues(str(path)) == []
  path.write_text(_ifc(f"#1=IFCSITE('{GUID}',$,'s',$,$,$,$,$,$,$,$,$,$,$);\n"), encoding="utf-8")
  assert ifc_check.ifc_mesh_issues(str(path)) == []
  path.write_text(_ifc(BODY.replace("#13,2.5)", "#13,0.)")), encoding="utf-8")
  assert "#17 IfcWall" in ifc_check.ifc_mesh_issues(str(path))[0][0]


def test_harness_side_mesh_fails_gate(monkeypatch):
  class _Session:
    workdir = "/w"

    async def write_file(self, path, data):
      return len(data)

    async def read_file(self, path):
      return _ifc().encode()

    async def exec(self, command, timeout_sec=120):
      report = {"ok": True, "status": "pass", "checked": ["/w/m.ifc"], "failures": []}
      return {"exit_code": 0, "output": json.dumps(report)}

  monkeypatch.setattr(ifc_check, "ifc_has_mesher", lambda: True)
  monkeypatch.setattr(ifc_check, "ifc_mesh_issues", lambda path: [("bad shape", "fix it")])
  report = asyncio.run(solve._run_gate(_Session()))
  assert report["ok"] is False and report["status"] == "fail"
  assert report["failures"] == [{"path": "/w/m.ifc", "problem": "bad shape", "fix": "fix it"}]
