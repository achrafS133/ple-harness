# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checks for IFC structure and common geometry errors.

Parses the STEP statements, checks parentheses and references, then walks the
geometry of each product shape. Only the few geometry entities that walk needs
are known here; every other entity is checked for syntax and references only.
A declared building floor area is also compared with the extruded footprint
times the number of storeys. When ifcopenshell happens to be installed, it
also meshes a sample of products.

This module is embedded verbatim in the checker that runs inside the task
container, so it uses only the standard library and keeps its names prefixed.
"""

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time

_IFC_MAX_ISSUES = 6
_IFC_BUDGET_SEC = 30.0
_IFC_MESH_BUDGET_SEC = 20.0
_IFC_MESH_SAMPLE = 200
_IFC_GFA_TOL = 0.01
_IFC_SI_PREFIX = {
    "EXA": 1e18, "PETA": 1e15, "TERA": 1e12, "GIGA": 1e9, "MEGA": 1e6,
    "KILO": 1e3, "HECTO": 1e2, "DECA": 1e1, "DECI": 1e-1, "CENTI": 1e-2,
    "MILLI": 1e-3, "MICRO": 1e-6, "NANO": 1e-9, "PICO": 1e-12,
}


class _IfcRef(int):
  pass


class _IfcEnum(str):
  pass


class _IfcTyped(tuple):
  pass


class _IfcParseError(Exception):
  pass


_IFC_DERIVED = object()

_IFC_TOKEN = re.compile(
    r"""\s*(?:
      (?P<num>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?![\w.])
    | (?P<ref>\#\d+)
    | (?P<str>'(?:[^']|'')*')
    | (?P<enum>\.[A-Za-z0-9_]+\.)
    | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<bin>"[0-9A-Fa-f]*")
    | (?P<punct>[(),$*;=])
    | (?P<bad>[^\s,();]+|.)
    )""",
    re.X | re.S,
)
_IFC_NOISE = re.compile(r"'(?:[^']|'')*'|/\*.*?\*/", re.S)
_IFC_STMT_END = re.compile(r"'(?:[^']|'')*'|;")
_IFC_HEAD = re.compile(r"\s*#(\d+)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)?\s*\(", re.S)
_IFC_VERSION_RE = re.compile(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", re.I)
_IFC_DATA_RE = re.compile(r"\bDATA\s*(?:\([^;]*\))?\s*;", re.I)


def _ifc_parse_args(body):
  """Parse the text after an entity's opening parenthesis."""
  tokens = _IFC_TOKEN.findall(body)
  pos = 0
  count = len(tokens)

  def parse_list(depth):
    nonlocal pos
    if depth > 64:
      raise _IfcParseError("lists nested too deeply")
    items = []
    expect_value = True
    while pos < count:
      num, ref, text, enum, name, binary, punct, bad = tokens[pos]
      pos += 1
      if punct == ")":
        if expect_value and items:
          raise _IfcParseError("trailing comma")
        return items
      if not expect_value:
        if punct != ",":
          seen = num or ref or text or enum or name or binary or punct or bad
          raise _IfcParseError("missing comma before %r" % seen[:40])
        expect_value = True
        continue
      expect_value = False
      if num:
        items.append(float(num) if ("." in num or "e" in num or "E" in num) else int(num))
      elif ref:
        items.append(_IfcRef(ref[1:]))
      elif text:
        items.append(text[1:-1].replace("''", "'"))
      elif enum:
        items.append(_IfcEnum(enum[1:-1].upper()))
      elif punct == "(":
        items.append(parse_list(depth + 1))
      elif punct == "$":
        items.append(None)
      elif punct == "*":
        items.append(_IFC_DERIVED)
      elif name:
        if pos < count and tokens[pos][6] == "(":
          pos += 1
          items.append(_IfcTyped((name.upper(), parse_list(depth + 1))))
        else:
          raise _IfcParseError("unquoted value %r" % name[:40])
      elif binary:
        items.append(_IfcEnum(binary))
      elif punct == ",":
        raise _IfcParseError("empty value before a comma")
      else:
        raise _IfcParseError("invalid value %r" % (punct or bad)[:40])
    raise _IfcParseError("unbalanced parentheses (missing ')')")

  items = parse_list(0)
  if pos != count:
    if any(tok[6] == ")" for tok in tokens[pos:]):
      raise _IfcParseError("unbalanced parentheses (extra ')')")
    raise _IfcParseError("unexpected text after the closing parenthesis")
  return items


def _ifc_statements(text):
  start = 0
  for match in _IFC_STMT_END.finditer(text):
    if match.group() == ";":
      yield text[start:match.start()]
      start = match.end()
  tail = text[start:].strip()
  if tail:
    yield tail


def _ifc_show(value):
  if value is None:
    return "$"
  if value is _IFC_DERIVED:
    return "*"
  if isinstance(value, _IfcRef):
    return "#%d" % value
  if isinstance(value, _IfcEnum):
    return ".%s." % value
  if isinstance(value, _IfcTyped):
    return "%s(%s)" % (value[0], ",".join(_ifc_show(v) for v in value[1][:3]))
  if isinstance(value, list):
    inner = ",".join(_ifc_show(v) for v in value[:4])
    return "(%s%s)" % (inner, ",..." if len(value) > 4 else "")
  if isinstance(value, str):
    return "'%s'" % value[:40]
  return repr(value)


def _ifc_is_num(value):
  return type(value) is int or (type(value) is float and math.isfinite(value))


def _ifc_all_refs(value):
  if type(value) is _IfcRef:
    yield value
  elif type(value) is list:
    for item in value:
      if type(item) is _IfcRef:
        yield item
      elif type(item) in (list, _IfcTyped):
        yield from _ifc_all_refs(item)
  elif type(value) is _IfcTyped:
    yield from _ifc_all_refs(value[1])


class _IfcReport:
  def __init__(self):
    self.groups = {}

  def add(self, key, problem, fix):
    group = self.groups.get(key)
    if group is None:
      self.groups[key] = [problem, fix, 1]
    else:
      group[2] += 1

  def issues(self):
    out = []
    groups = list(self.groups.values())
    for problem, fix, count in groups[:_IFC_MAX_ISSUES]:
      if count > 1:
        problem += " (and %d more like it)" % (count - 1)
      out.append((problem, fix))
    if len(groups) > _IFC_MAX_ISSUES:
      out.append(("IFC has %d more kinds of problems" % (len(groups) - _IFC_MAX_ISSUES),
                  "fix the problems above everywhere they occur, then re-check"))
    return out


# Attribute positions (0-based) read by the geometry walk. Kinds:
# ref, refs (list of refs), size (positive number), vec (list of numbers),
# grid (list of coordinate lists), any. A trailing "?" allows $.
_IFC_LAYOUT = {
    "IFCPRODUCTDEFINITIONSHAPE": {2: ("representations", "refs")},
    "IFCSHAPEREPRESENTATION": {0: ("context", "ref"), 3: ("items", "refs")},
    "IFCMAPPEDITEM": {0: ("source", "ref"), 1: ("target", "ref")},
    "IFCREPRESENTATIONMAP": {0: ("origin", "ref"), 1: ("representation", "ref")},
    "IFCBOOLEANRESULT": {1: ("first operand", "ref"), 2: ("second operand", "ref")},
    "IFCBOOLEANCLIPPINGRESULT": {1: ("first operand", "ref"), 2: ("second operand", "ref")},
    "IFCEXTRUDEDAREASOLID": {0: ("profile", "ref"), 1: ("placement", "ref?"),
                             2: ("direction", "ref"), 3: ("depth", "size")},
    "IFCARBITRARYCLOSEDPROFILEDEF": {2: ("outer curve", "ref")},
    "IFCARBITRARYPROFILEDEFWITHVOIDS": {2: ("outer curve", "ref"), 3: ("inner curves", "refs")},
    "IFCRECTANGLEPROFILEDEF": {2: ("placement", "ref?"), 3: ("x size", "size"), 4: ("y size", "size")},
    "IFCCIRCLEPROFILEDEF": {2: ("placement", "ref?"), 3: ("radius", "size")},
    "IFCPOLYLINE": {0: ("points", "refs")},
    "IFCINDEXEDPOLYCURVE": {0: ("points", "ref"), 1: ("segments", "any?")},
    "IFCCARTESIANPOINTLIST2D": {0: ("coordinates", "grid")},
    "IFCCARTESIANPOINTLIST3D": {0: ("coordinates", "grid")},
    "IFCCARTESIANPOINT": {0: ("coordinates", "vec")},
    "IFCDIRECTION": {0: ("direction", "vec")},
    "IFCAXIS2PLACEMENT3D": {0: ("location", "ref"), 1: ("axis", "ref?"), 2: ("ref direction", "ref?")},
    "IFCAXIS2PLACEMENT2D": {0: ("location", "ref"), 1: ("ref direction", "ref?")},
    "IFCLOCALPLACEMENT": {0: ("parent placement", "ref?"), 1: ("placement", "ref")},
}
# Only the context reference is checked; the walk does not follow it.
_IFC_NO_FOLLOW = {("IFCSHAPEREPRESENTATION", 0)}


def _ifc_ref_problem(value):
  if type(value) is _IfcRef:
    return None
  if type(value) is int:
    return ("expects a #reference but got %d" % value, "write #%d (references need a leading #)" % value)
  return ("expects a #reference but got %s" % _ifc_show(value), "supply a #reference to the right entity")


def _ifc_slot_problem(kind, value):
  optional = kind.endswith("?")
  kind = kind.rstrip("?")
  if value is None:
    return None if optional else ("is required but is $", "supply a value for this attribute")
  if kind == "ref":
    return _ifc_ref_problem(value)
  if kind == "size":
    if not _ifc_is_num(value):
      return ("expects a number but got %s" % _ifc_show(value), "supply a number")
    if value <= 0:
      return ("must be greater than 0 but is %s" % _ifc_show(value), "use a positive value")
    return None
  if kind == "any":
    return None
  if type(value) is not list:
    fix = "write (#%d)" % value if type(value) is _IfcRef else "wrap the values in parentheses"
    return ("expects a list but got %s" % _ifc_show(value), fix)
  if not value:
    return ("is an empty list", "add the missing values")
  if kind == "refs":
    for item in value:
      found = _ifc_ref_problem(item)
      if found:
        return found
  elif kind == "vec":
    if any(type(v) is list for v in value):
      return ("expects a flat list of numbers but got %s" % _ifc_show(value),
              "remove the extra level of parentheses")
    if not all(_ifc_is_num(v) for v in value):
      return ("expects numbers but got %s" % _ifc_show(value), "supply numbers")
  elif kind == "grid":
    for row in value:
      if type(row) is not list:
        return ("expects a list of coordinate lists but got %s" % _ifc_show(value),
                "write each point as its own list, like ((x1,y1),(x2,y2))")
      if any(type(v) is list for v in row):
        return ("expects a list of coordinate lists but got %s" % _ifc_show(value),
                "remove the extra level of parentheses")
      if not all(_ifc_is_num(v) for v in row):
        return ("expects numbers but got %s" % _ifc_show(row), "supply numbers")
  return None


def _ifc_area(points):
  """Area of a planar polygon given 2D or 3D points (Newell's method)."""
  nx = ny = nz = 0.0
  pts = [(p[0], p[1], p[2] if len(p) > 2 else 0.0) for p in points]
  for i, (x1, y1, z1) in enumerate(pts):
    x2, y2, z2 = pts[(i + 1) % len(pts)]
    nx += (y1 - y2) * (z1 + z2)
    ny += (z1 - z2) * (x1 + x2)
    nz += (x1 - x2) * (y1 + y2)
  return math.sqrt(nx * nx + ny * ny + nz * nz) / 2.0


def _ifc_known(ents, ident, *names):
  """Arguments of a referenced entity when it has one of `names`."""
  ent = ents.get(ident) if type(ident) is _IfcRef else None
  if ent is None or ent[0] not in names:
    return None
  return ent[1]


_IFC_POINT_LISTS = ("IFCCARTESIANPOINTLIST2D", "IFCCARTESIANPOINTLIST3D")


def _ifc_segments(args):
  """(kind, indices) pairs of an indexed polycurve."""
  segs = args[1] if type(args[1]) is list else []
  return [(s[0], s[1][0]) for s in segs
          if type(s) is _IfcTyped and len(s[1]) == 1 and type(s[1][0]) is list]


def _ifc_outline(ents, curve):
  """Points of a straight-edged curve, or None for any other curve."""
  line = _ifc_known(ents, curve, "IFCPOLYLINE")
  if line is not None:
    pts = [_ifc_known(ents, p, "IFCCARTESIANPOINT") for p in line[0]]
    return [p[0] for p in pts] if all(p and len(p[0]) >= 2 for p in pts) else None
  indexed = _ifc_known(ents, curve, "IFCINDEXEDPOLYCURVE")
  if indexed is None:
    return None
  grid = _ifc_known(ents, indexed[0], *_IFC_POINT_LISTS)
  if grid is None or any(len(p) < 2 for p in grid[0]):
    return None
  pts = grid[0]
  if not indexed[1]:
    return pts
  out = []
  for kind, indices in _ifc_segments(indexed):
    if kind != "IFCLINEINDEX":
      return None
    for i in indices:
      if type(i) is not int or not 1 <= i <= len(pts):
        return None
      out.append(pts[i - 1])
  return out or None


def _ifc_geometry_problem(ents, ident):
  """Return (problem, fix) when one geometry entity cannot be built."""
  name, args = ents[ident]
  if name == "IFCCARTESIANPOINT":
    if len(args[0]) < 2:
      return ("needs 2 or 3 coordinates", "write ((x,y)) or ((x,y,z))")
  elif name == "IFCDIRECTION":
    if len(args[0]) < 2:
      return ("needs 2 or 3 direction values", "write ((x,y)) or ((x,y,z))")
    if not any(args[0]):
      return ("is a zero-length direction", "use a non-zero direction vector")
  elif name in _IFC_POINT_LISTS:
    dim = 2 if name.endswith("2D") else 3
    if any(len(p) < dim for p in args[0]):
      return ("needs %d numbers per point" % dim, "write each point with %d coordinates" % dim)
  elif name == "IFCPOLYLINE":
    if len(args[0]) < 2:
      return ("needs at least 2 points", "add the missing points")
  elif name == "IFCINDEXEDPOLYCURVE":
    grid = _ifc_known(ents, args[0], *_IFC_POINT_LISTS)
    if grid is not None:
      limit = len(grid[0])
      for kind, indices in _ifc_segments(args):
        for i in indices:
          if _ifc_is_num(i) and not 1 <= i <= limit:
            return ("uses point index %s but has %d points" % (i, limit),
                    "use 1-based indices between 1 and %d" % limit)
        if kind == "IFCARCINDEX" and len(indices) != 3:
          return ("has an arc without exactly 3 indices", "give start, middle and end indices")
  elif name in ("IFCARBITRARYCLOSEDPROFILEDEF", "IFCARBITRARYPROFILEDEFWITHVOIDS"):
    outline = _ifc_outline(ents, args[2])
    if outline is not None:
      if len({tuple(p) for p in outline}) < 3 or _ifc_area(outline) <= 0.0:
        return ("outer curve encloses no area", "give the profile at least 3 distinct, non-collinear points")
  elif name == "IFCEXTRUDEDAREASOLID":
    direction = _ifc_known(ents, args[2], "IFCDIRECTION")
    vec = direction[0] if direction else None
    if vec and len(vec) == 3 and any(vec) and abs(vec[2]) <= 1e-9 * math.sqrt(sum(v * v for v in vec)):
      return ("extrusion direction lies in the profile plane",
              "extrude out of the profile plane, usually (0.,0.,1.), and orient the solid with its placement")
  elif name == "IFCLOCALPLACEMENT":
    chain = {ident}
    parent = args[0]
    while True:
      up = _ifc_known(ents, parent, "IFCLOCALPLACEMENT")
      if up is None:
        break
      if parent in chain:
        return ("has a placement cycle", "break the loop in the parent placements")
      chain.add(parent)
      parent = up[0]
  return None


def _ifc_walk(ents, report, deadline):
  # Products keep their placement and shape in slots 5 and 6.
  roots = []
  owned = set()
  for ident, (name, args) in ents.items():
    if len(args) > 6 and type(args[0]) is str and _ifc_known(ents, args[6], "IFCPRODUCTDEFINITIONSHAPE"):
      roots.append(("#%d %s" % (ident, name), [r for r in (args[6], args[5]) if type(r) is _IfcRef]))
      owned.add(args[6])
  for ident, (name, _) in ents.items():
    if name == "IFCPRODUCTDEFINITIONSHAPE" and ident not in owned:
      roots.append(("#%d %s" % (ident, name), [ident]))
  seen = set()
  for owner, stack in roots:
    if time.monotonic() > deadline:
      return
    while stack:
      cur = stack.pop()
      if cur in seen or cur not in ents:
        continue
      seen.add(cur)
      name, args = ents[cur]
      layout = _IFC_LAYOUT.get(name)
      if layout is None:
        continue
      found = _ifc_geometry_problem(ents, cur)
      if found:
        report.add(("geom", name, found[0].split()[0]),
                   "IFC geometry: #%d %s (used by %s) %s" % (cur, name, owner, found[0]), found[1])
      for slot in layout:
        if (name, slot) not in _IFC_NO_FOLLOW:
          stack.extend(_ifc_all_refs(args[slot]))


def _ifc_number(value):
  """Numeric value of a bare number or a typed measure such as IFCREAL."""
  if _ifc_is_num(value):
    return float(value)
  if type(value) is _IfcTyped and value[1]:
    return _ifc_number(value[1][0])
  return None


def _ifc_fmt(value):
  if abs(value - round(value)) < 1e-6:
    return str(int(round(value)))
  return "%.6g" % value


def _ifc_length_scale(ents):
  """Metres per model length unit, or None when no length unit is declared."""
  for name, args in ents.values():
    if name != "IFCSIUNIT" or len(args) < 4:
      continue
    if args[1] != "LENGTHUNIT" or args[3] != "METRE":
      continue
    prefix = args[2]
    if prefix is None:
      return 1.0
    if type(prefix) is _IfcEnum and prefix in _IFC_SI_PREFIX:
      return _IFC_SI_PREFIX[prefix]
  return None


def _ifc_declares_square_metres(ents, prop_name):
  compact = prop_name.upper().replace("²", "2")
  if "M2" in compact:
    return True
  for name, args in ents.values():
    if name == "IFCSIUNIT" and len(args) >= 4 and args[1] == "AREAUNIT" and args[3] == "SQUARE_METRE":
      return True
  return False


def _ifc_is_floor_area_name(label):
  if type(label) is not str:
    return False
  upper = label.upper()
  return "GROSSFLOORAREA" in upper or "GFA" in upper


def _ifc_profile_area(ents, profile):
  """Area of an extruded profile in model units, or None when it cannot be measured."""
  rect = _ifc_known(ents, profile, "IFCRECTANGLEPROFILEDEF")
  if rect is not None and len(rect) > 4 and _ifc_is_num(rect[3]) and _ifc_is_num(rect[4]):
    area = float(rect[3]) * float(rect[4])
    return area if area > 0.0 else None
  circle = _ifc_known(ents, profile, "IFCCIRCLEPROFILEDEF")
  if circle is not None and len(circle) > 3 and _ifc_is_num(circle[3]) and circle[3] > 0:
    return math.pi * float(circle[3]) ** 2
  arbitrary = _ifc_known(ents, profile, "IFCARBITRARYCLOSEDPROFILEDEF", "IFCARBITRARYPROFILEDEFWITHVOIDS")
  if arbitrary is None or len(arbitrary) < 3:
    return None
  outer = _ifc_outline(ents, arbitrary[2])
  if not outer:
    return None
  area = _ifc_area(outer)
  kind = ents[profile][0] if profile in ents else ""
  if kind == "IFCARBITRARYPROFILEDEFWITHVOIDS" and len(arbitrary) > 3 and type(arbitrary[3]) is list:
    for curve in arbitrary[3]:
      inner = _ifc_outline(ents, curve)
      if inner:
        area -= _ifc_area(inner)
  return area if area > 0.0 else None


def _ifc_footprint_area(ents, representation):
  """Largest extruded profile area on a product representation."""
  found = []
  stack = [representation] if type(representation) is _IfcRef else []
  seen = set()
  while stack:
    cur = stack.pop()
    if cur in seen or cur not in ents:
      continue
    seen.add(cur)
    name, args = ents[cur]
    if name == "IFCEXTRUDEDAREASOLID" and args:
      area = _ifc_profile_area(ents, args[0])
      if area is not None:
        found.append(area)
      continue
    stack.extend(_ifc_all_refs(args))
  return max(found) if found else None


def _ifc_storey_count(ents, building):
  count = 0
  for name, args in ents.values():
    if name != "IFCRELAGGREGATES" or len(args) < 6 or args[4] != building:
      continue
    related = args[5] if type(args[5]) is list else []
    count += sum(1 for ref in related if _ifc_known(ents, ref, "IFCBUILDINGSTOREY") is not None)
  return count


def _ifc_floor_area_props(ents, building):
  """Declared floor-area properties attached to one building."""
  found = []
  for name, args in ents.values():
    if name != "IFCRELDEFINESBYPROPERTIES" or len(args) < 6:
      continue
    related = args[4] if type(args[4]) is list else []
    if building not in related:
      continue
    definition = args[5]
    items = definition if type(definition) is list else [definition]
    for item in items:
      pset = _ifc_known(ents, item, "IFCPROPERTYSET")
      props = pset[4] if pset is not None and len(pset) > 4 and type(pset[4]) is list else []
      for pref in props:
        prop = _ifc_known(ents, pref, "IFCPROPERTYSINGLEVALUE")
        if prop is None or not prop or not _ifc_is_floor_area_name(prop[0]):
          continue
        value = _ifc_number(prop[2]) if len(prop) > 2 else None
        if value is not None:
          found.append((prop[0], value))
      quantities = _ifc_known(ents, item, "IFCELEMENTQUANTITY")
      qlist = quantities[5] if quantities is not None and len(quantities) > 5 and type(quantities[5]) is list else []
      for qref in qlist:
        qty = _ifc_known(ents, qref, "IFCQUANTITYAREA")
        if qty is None or not qty or not _ifc_is_floor_area_name(qty[0]):
          continue
        value = _ifc_number(qty[3]) if len(qty) > 3 else None
        if value is not None:
          found.append((qty[0], value))
  return found


def _ifc_gfa_issues(ents, report):
  """Fail when a declared building floor area disagrees with the geometry."""
  scale = _ifc_length_scale(ents)
  for ident, (name, args) in ents.items():
    if name != "IFCBUILDING" or len(args) < 7:
      continue
    props = _ifc_floor_area_props(ents, ident)
    if not props:
      continue
    footprint = _ifc_footprint_area(ents, args[6])
    storeys = _ifc_storey_count(ents, ident)
    if footprint is None or storeys < 1:
      continue
    measured = footprint * storeys
    label = args[2] if len(args) > 2 and type(args[2]) is str and args[2] else "#%d" % ident
    for prop_name, declared in props:
      value = measured
      if scale is not None and _ifc_declares_square_metres(ents, prop_name):
        value = measured * scale * scale
      basis = max(abs(declared), abs(value))
      if basis <= 0.0 or abs(declared - value) <= _IFC_GFA_TOL * basis:
        continue
      report.add(
          ("gfa", ident, prop_name),
          "IFC building %s declares %s %s but the extruded footprint times %d storey(s) measures %s"
          % (label, prop_name, _ifc_fmt(declared), storeys, _ifc_fmt(value)),
          "enlarge the footprint or the number of storeys to meet the declared area, or declare the measured value",
      )


def ifc_model_issues(text, budget=_IFC_BUDGET_SEC):
  """Return [(problem, fix), ...] for structural and geometric IFC errors."""
  deadline = time.monotonic() + budget
  text = _IFC_NOISE.sub(lambda m: " " if m.group()[0] == "/" else m.group(), text)
  data = _IFC_DATA_RE.search(text)
  if not data:
    return []
  # STEP page escapes such as \S\' can hide a quote inside a string.
  escaped = "\\S\\" in text
  version = _IFC_VERSION_RE.search(text, 0, data.start())
  version = version.group(1).strip().upper() if version else ""
  known_layout = version.startswith(("IFC2X3", "IFC4"))

  report = _IfcReport()
  ents = {}
  defined = set()
  partial = False
  for n, stmt in enumerate(_ifc_statements(text[data.end():])):
    if n % 2000 == 0 and time.monotonic() > deadline:
      partial = True
      break
    head = _IFC_HEAD.match(stmt)
    if not head:
      word = stmt.strip()
      upper = word.upper()
      if not word or upper.startswith("DATA") or upper == "ENDSEC":
        continue
      if upper.startswith("END-ISO"):
        break
      if escaped:
        return []
      report.add("stmt", "IFC statement cannot be parsed: %s" % word[:80], "write each entity as #id=IFCNAME(...);")
      continue
    ident = int(head.group(1))
    defined.add(ident)
    if not head.group(2):
      return []  # complex instances are outside this checker's scope
    name = head.group(2).upper()
    try:
      ents[ident] = (name, _ifc_parse_args(stmt[head.end():]))
    except (_IfcParseError, ValueError, OverflowError) as exc:
      if escaped:
        return []
      report.add(("parse", name), "IFC #%d=%s cannot be parsed: %s" % (ident, name, exc),
                 "fix the STEP syntax of this entity")

  for n, (ident, (name, args)) in enumerate(ents.items()):
    if n % 2000 == 0 and time.monotonic() > deadline:
      partial = True
      break
    if not partial:
      for ref in _ifc_all_refs(args):
        if ref not in defined:
          report.add("missing", "IFC #%d %s refers to undefined #%d" % (ident, name, ref),
                     "define every referenced #id in the DATA section")
          break
    layout = _IFC_LAYOUT.get(name) if known_layout else None
    if not layout:
      continue
    if len(args) <= max(layout):
      report.add(("count", name), "IFC #%d %s has only %d attributes" % (ident, name, len(args)),
                 "write all attributes of %s in order" % name)
      continue
    for slot, (label, kind) in layout.items():
      found = _ifc_slot_problem(kind, args[slot])
      if found:
        report.add(("slot", name, slot), "IFC #%d %s attribute %d (%s) %s" % (ident, name, slot + 1, label, found[0]),
                   found[1])

  if known_layout and not partial:
    if not report.groups:
      _ifc_walk(ents, report, deadline)
    _ifc_gfa_issues(ents, report)
  return report.issues()


_IFC_MESH_SCRIPT = r'''
import json, sys, time
import ifcopenshell, ifcopenshell.geom
path, budget, sample = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
start = time.monotonic()
try:
    model = ifcopenshell.open(path)
except Exception as exc:
    print(json.dumps({"open": str(exc)[:200]}), flush=True)
    sys.exit(0)
settings = ifcopenshell.geom.settings()
todo = []
for product in model.by_type("IfcProduct"):
    shape = getattr(product, "Representation", None)
    if not shape or product.is_a("IfcAnnotation"):
        continue
    if any((rep.RepresentationIdentifier or "").lower() == "body" for rep in shape.Representations or ()):
        todo.append(product)
if len(todo) > sample:
    step = len(todo) / float(sample)
    todo = [todo[int(i * step)] for i in range(sample)]
failed = 0
for product in todo:
    if time.monotonic() - start > budget or failed >= 3:
        break
    try:
        ifcopenshell.geom.create_shape(settings, product)
    except Exception as exc:
        failed += 1
        print(json.dumps({"id": product.id(), "type": product.is_a(), "error": str(exc)[:160]}), flush=True)
'''


def ifc_has_mesher():
  try:
    return importlib.util.find_spec("ifcopenshell") is not None
  except (ImportError, ValueError):
    return False


def ifc_mesh_issues(path, budget=_IFC_MESH_BUDGET_SEC):
  """Mesh a sample of products with ifcopenshell in a bounded subprocess."""
  if not ifc_has_mesher():
    return []
  cmd = [sys.executable, "-c", _IFC_MESH_SCRIPT, os.path.abspath(path), str(budget), str(_IFC_MESH_SAMPLE)]
  try:
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         timeout=budget + 10, universal_newlines=True).stdout
  except subprocess.TimeoutExpired as exc:
    out = exc.stdout or ""
    if isinstance(out, bytes):
      out = out.decode("utf-8", "replace")
  except OSError:
    return []
  issues = []
  for line in out.splitlines():
    if not line.startswith("{"):
      continue
    try:
      row = json.loads(line)
    except ValueError:
      continue
    if "open" in row:
      issues.append(("IFC cannot be opened by ifcopenshell (%s)" % row["open"],
                     "rewrite a valid IFC file"))
    else:
      issues.append(("IFC geometry of #%s %s cannot be built (%s)" % (row["id"], row["type"], row["error"]),
                     "rebuild this product's Body representation with valid geometry"))
  return issues


def ifc_issues(path, text):
  """Structure and geometry problems for one IFC file; never raises."""
  try:
    found = ifc_model_issues(text)
  except Exception:
    found = []
  return found or ifc_mesh_issues(path)
