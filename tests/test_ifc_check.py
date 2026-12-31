# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for IFC structure and geometry validation."""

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
POINTS = "((0.,0.),(4.,0.),(4.,3.),(0.,3.),(0.,0.))"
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
#18=IFCCARTESIANPOINTLIST2D({POINTS});
#19=IFCINDEXEDPOLYCURVE(#18,(IFCLINEINDEX((1,2,3,4,5))),$);
#20=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#19);
#21=IFCDIRECTION((0.,0.,1.));
#22=IFCEXTRUDEDAREASOLID(#20,#7,#21,2.5);
#23=IFCSHAPEREPRESENTATION(#8,'Body','SweptSolid',(#22));
#24=IFCPRODUCTDEFINITIONSHAPE($,$,(#23));
#25=IFCWALL('{GUID}',$,'it''s; a wall',$,$,#9,#24,$,.NOTDEFINED.);
#26=IFCPROPERTYSINGLEVALUE('Load',$,IFCREAL(5),$);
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


def test_ifc2x3_model_passes_and_unknown_version_skips_geometry():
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
  assert ifc_check.ifc_model_issues(_ifc("#1=IFCPOLYLINE(1);", "IFC9")) == []


def test_bare_integer_reference():
  assert "write #22" in _problems("(#22)", "(22)")


def test_extra_nesting_in_point_list():
  found = _problems(f"IFCCARTESIANPOINTLIST2D({POINTS})", f"IFCCARTESIANPOINTLIST2D(({POINTS}))")
  assert "extra level of parentheses" in found


@pytest.mark.parametrize("old,new,expected", [
    ("(#23)", "(23)", "write #23"),
    ("#20,#7", "20,#7", "write #20"),
    ("(#22)", "#22", "write (#22)"),
    ("(#22)", "(#99)", "undefined #99"),
    ("IFCREAL(5)", "IFCREAL(5", "missing ')'"),
    ("IFCREAL(5)", "IFCREAL(5))", "extra ')'"),
    ("#21,2.5)", "#21)", "only 3 attributes"),
    ("#21,2.5)", "#21,$)", "required"),
    ("#21,2.5)", "#21,None)", "unquoted value"),
    ("#21,2.5)", "#21,'2.5')", "expects a number"),
])
def test_structure_errors(old, new, expected):
  assert expected in _problems(old, new)


@pytest.mark.parametrize("old,new,expected", [
    ("#21,2.5)", "#21,0.)", "greater than 0"),
    ("#21=IFCDIRECTION((0.,0.,1.))", "#21=IFCDIRECTION((0.,0.,0.))", "zero-length"),
    ("#21=IFCDIRECTION((0.,0.,1.))", "#21=IFCDIRECTION((1.,0.,0.))", "profile plane"),
    ("(1,2,3,4,5)", "(1,2,3,4,9)", "point index 9"),
    (POINTS, "((0.,0.),(1.,0.),(2.,0.),(3.,0.),(0.,0.))", "no area"),
    ("IFCINDEXEDPOLYCURVE(#18,(IFCLINEINDEX((1,2,3,4,5))),$)", "IFCPOLYLINE((#4))", "at least 2 points"),
    ("IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#19)", "IFCCIRCLEPROFILEDEF(.AREA.,$,$,-1.)", "greater than 0"),
    ("(#22)", "()", "empty list"),
    ("IFCLOCALPLACEMENT($,", "IFCLOCALPLACEMENT(#9,", "placement cycle"),
])
def test_geometry_errors(old, new, expected):
  assert expected in _problems(old, new)


def test_repeated_errors_are_grouped():
  extra = "".join(f"#{100 + i}=IFCPRODUCTDEFINITIONSHAPE($,$,(23));\n" for i in range(5))
  issues = ifc_check.ifc_model_issues(_ifc(BODY + extra))
  assert len(issues) == 1 and "4 more like it" in issues[0][0]


def test_gate_and_container_script_agree(tmp_path: Path):
  good, bad = tmp_path / "good.ifc", tmp_path / "bad.ifc"
  good.write_text(_ifc(), encoding="utf-8")
  bad.write_text(_ifc(BODY.replace("(#22)", "(22)")), encoding="utf-8")
  assert check_one(str(good)) == []
  local = check_one(str(bad))
  assert local and "IFCSHAPEREPRESENTATION attribute 4 (items)" in local[0]["problem"]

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
  path.write_text(_ifc(BODY.replace("#21,2.5)", "#21,0.)")), encoding="utf-8")
  assert "#25 IfcWall" in ifc_check.ifc_mesh_issues(str(path))[0][0]


def _building_ifc(declared: float) -> str:
  """One building: 75 x 55 footprint, two storeys, declared gross floor area."""
  body = f"""
#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#2=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);
#3=IFCUNITASSIGNMENT((#1,#2));
#4=IFCCARTESIANPOINT((0.,0.,0.));
#5=IFCDIRECTION((0.,0.,1.));
#6=IFCAXIS2PLACEMENT3D(#4,#5,$);
#7=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#6,$);
#8=IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#7,$,.MODEL_VIEW.,$);
#9=IFCCARTESIANPOINTLIST2D(((0.,0.),(75.,0.),(75.,55.),(0.,55.),(0.,0.)));
#10=IFCINDEXEDPOLYCURVE(#9,(IFCLINEINDEX((1,2,3,4,5))),$);
#11=IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#10);
#12=IFCDIRECTION((0.,0.,1.));
#13=IFCEXTRUDEDAREASOLID(#11,#6,#12,8.);
#14=IFCSHAPEREPRESENTATION(#8,'Body','SweptSolid',(#13));
#15=IFCPRODUCTDEFINITIONSHAPE($,$,(#14));
#16=IFCBUILDING('bld',$,'Hall',$,$,$,#15,$,$,$,$,$);
#17=IFCBUILDINGSTOREY('s1',$,'L1',$,$,$,$,$,$,0.);
#18=IFCBUILDINGSTOREY('s2',$,'L2',$,$,$,$,$,$,4.);
#19=IFCRELAGGREGATES('agg',$,$,$,#16,(#17,#18));
#20=IFCPROPERTYSINGLEVALUE('GrossFloorAreaM2',$,IFCREAL({declared}),$);
#21=IFCPROPERTYSET('pset',$,'Areas',$,(#20));
#22=IFCRELDEFINESBYPROPERTIES('rel',$,$,$,(#16),#21);
"""
  return _ifc(body)


def test_declared_floor_area_must_match_footprint_times_storeys():
  # 75 x 55 = 4125 m2 per storey, two storeys, measured GFA = 8250 m2.
  issues = ifc_check.ifc_model_issues(_building_ifc(9000.0))
  assert len(issues) == 1
  problem, fix = issues[0]
  assert "Hall" in problem and "9000" in problem and "8250" in problem
  assert "enlarge the footprint or the number of storeys" in fix
  assert "declare the measured value" in fix
  assert ifc_check.ifc_model_issues(_building_ifc(8250.0)) == []
  assert ifc_check.ifc_model_issues(_building_ifc(8250.0 * 1.005)) == []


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
