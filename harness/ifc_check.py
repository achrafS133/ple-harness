# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free IFC validation against the standard IFC schemas.

Checks every entity against `ifc_schema.txt` (attribute count, value kinds,
reference targets) and then walks the geometry each product references.
When ifcopenshell happens to be installed, it also meshes a sample of products.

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

_IFC_SCHEMA_TEXT = None
_IFC_SCHEMAS = {}
_IFC_MAX_ISSUES = 6
_IFC_BUDGET_SEC = 30.0
_IFC_MESH_BUDGET_SEC = 20.0
_IFC_MESH_SAMPLE = 200


class _IfcRef(int):
  pass


class _IfcEnum(str):
  pass


class _IfcTyped(tuple):
  pass


class _IfcBinary(str):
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
_IFC_SCHEMA_RE = re.compile(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", re.I)
_IFC_DATA_RE = re.compile(r"\bDATA\s*(?:\([^;]*\))?\s*;", re.I)


def _ifc_schema_text():
  global _IFC_SCHEMA_TEXT
  if _IFC_SCHEMA_TEXT is None:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ifc_schema.txt")
    with open(here, "r", encoding="utf-8") as handle:
      _IFC_SCHEMA_TEXT = handle.read()
  return _IFC_SCHEMA_TEXT


def _ifc_schema_key(declared):
  name = declared.strip().upper().replace(".", "X").replace(" ", "")
  if name.startswith("IFC2X3"):
    return "IFC2X3"
  for key in ("IFC4X1", "IFC4X2"):
    if name.startswith(key):
      return key
  if name.startswith("IFC4X3"):
    return "IFC4X3_ADD2"
  if name == "IFC4" or name.startswith("IFC4_") or name.startswith("IFC4X0"):
    return "IFC4"
  return None


class _IfcSchema:
  def __init__(self, key):
    self.key = key
    self.names = {}
    self.parent = {}
    self.own = {}
    self.derived = {}
    self.types = {}
    self.selects = {}
    self._attrs = {}
    self._lineage = {}
    active = False
    for line in _ifc_schema_text().splitlines():
      if line.startswith("S "):
        if active:
          break
        active = line[2:] == key
        continue
      if not active:
        continue
      parts = line.split()
      kind, name = parts[0], parts[1]
      upper = name.upper()
      if kind == "E":
        self.names[upper] = name
        self.parent[upper] = None if parts[2] == "-" else parts[2].upper()
        attrs = []
        for raw in parts[3:]:
          attr, code = raw.split(":")
          flag = code[-1] if code[-1] in "?*" else ""
          attrs.append((attr, code.rstrip("?*"), flag))
        self.own[upper] = attrs
      elif kind == "D":
        self.derived[upper] = [int(i) for i in parts[2:]]
      elif kind == "T":
        self.types[upper] = parts[2]
      elif kind == "C":
        kinds = "" if parts[2] == "-" else parts[2]
        self.selects[upper] = (name, kinds, frozenset(e.upper() for e in parts[3:]))

  def lineage(self, upper):
    found = self._lineage.get(upper)
    if found is None:
      chain = []
      cur = upper
      while cur:
        chain.append(cur)
        cur = self.parent.get(cur)
      found = self._lineage[upper] = tuple(chain)
    return found

  def is_a(self, upper, base):
    return base in self.lineage(upper)

  def attrs(self, upper):
    found = self._attrs.get(upper)
    if found is None:
      found = []
      for cur in reversed(self.lineage(upper)):
        for i in self.derived.get(cur, ()):
          found[i] = (found[i][0], found[i][1], "*")
        found.extend(self.own[cur])
      self._attrs[upper] = found
    return found


def _ifc_load_schema(key):
  if key not in _IFC_SCHEMAS:
    _IFC_SCHEMAS[key] = _IfcSchema(key)
  return _IFC_SCHEMAS[key]


def _ifc_parse_args(body):
  """Parse the text between an entity's outer parentheses."""
  tokens = _IFC_TOKEN.findall(body)
  pos = 0
  count = len(tokens)

  def parse_list(depth):
    nonlocal pos
    if depth > 32:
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
          raise _IfcParseError("missing comma before %r" % (num or ref or text or enum or name or binary or punct or bad)[:40])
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
        items.append(_IfcBinary(binary))
      elif punct == ",":
        raise _IfcParseError("empty value before a comma")
      else:
        raise _IfcParseError("invalid value %r" % (punct or bad)[:40])
    raise _IfcParseError("unclosed parenthesis")

  items = parse_list(0)
  if pos != count:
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


_IFC_KIND_TEXT = {
    "n": "a number", "p": "a number", "s": "a quoted string",
    "b": "a boolean (.T. or .F.)", "e": "an enumeration like .VALUE.",
    "x": "a binary literal", "l": "a list",
}


def _ifc_expect(schema, code):
  depth = len(code) - len(code.lstrip("["))
  base = code[depth:]
  if base[0] == "@":
    text = "a #reference to %s" % base[1:]
  elif base[0] == "%":
    _, kinds, ents = schema.selects[base[1:].upper()]
    if ents and not kinds:
      text = "a #reference to %s" % base[1:]
    elif ents:
      text = "a #reference or typed value for %s" % base[1:]
    else:
      text = "a typed value like IFCLABEL('x') for %s" % base[1:]
  else:
    text = _IFC_KIND_TEXT[base]
  return "a list of " * depth + text


def _ifc_kind(value):
  cls = type(value)
  if cls is float or cls is int:
    return "n"
  if cls is str:
    return "s"
  if cls is list:
    return "l"
  if cls is _IfcRef:
    return "@"
  if cls is _IfcEnum:
    return "e"
  if cls is _IfcTyped:
    return "t"
  if cls is _IfcBinary:
    return "x"
  return "?"


def _ifc_check_value(schema, ents, code, value, strict, top=None):
  """Return (problem, fix) for one attribute value, or None."""
  kind = _ifc_kind(value)
  if code[0] == "[":
    top = top or (code, value)
    if kind != "l":
      fix = "wrap the value in parentheses"
      if kind == "@":
        fix = "write (#%d)" % value
      return ("expects %s but got %s" % (_ifc_expect(schema, top[0]), _ifc_show(top[1])), fix)
    inner = code[1:]
    for item in value:
      if item is None:
        continue
      if inner == "n":
        cls = type(item)
        if cls is int or (cls is float and item - item == 0):
          continue
      found = _ifc_check_value(schema, ents, inner, item, strict, top)
      if found:
        return found
    return None

  def mismatch():
    if top and kind == "l" and code[0] != "%":
      return ("expects %s but got %s" % (_ifc_expect(schema, top[0]), _ifc_show(top[1])),
              "remove the extra level of parentheses")
    return ("expects %s but got %s" % (_ifc_expect(schema, code), _ifc_show(value)),
            "supply %s" % _ifc_expect(schema, code))

  head = code[0]
  if head == "@":
    if kind != "@":
      if type(value) is int:
        return ("expects %s but got %d" % (_ifc_expect(schema, code), value),
                "write #%d (references need a leading #)" % value)
      return mismatch()
    target = ents.get(value)
    if target is not None and target[0] in schema.names and not schema.is_a(target[0], code[1:].upper()):
      return ("expects a #reference to %s but #%d is %s" % (code[1:], value, schema.names[target[0]]),
              "point it at an %s entity and check the attribute order" % code[1:])
    return None
  if head == "%":
    _, kinds, allowed = schema.selects[code[1:].upper()]
    if kind == "@":
      if not allowed:
        return mismatch()
      target = ents.get(value)
      if target is not None and target[0] in schema.names and allowed.isdisjoint(schema.lineage(target[0])):
        return ("expects a #reference to %s but #%d is %s" % (code[1:], value, schema.names[target[0]]),
                "point it at one of: %s" % ", ".join(sorted(schema.names[a] for a in allowed)[:6]))
      return None
    if not kinds:
      if type(value) is int:
        return ("expects %s but got %d" % (_ifc_expect(schema, code), value),
                "write #%d (references need a leading #)" % value)
      return mismatch()
    if kind == "t":
      name, args = value
      inner = schema.types.get(name)
      if inner is None:
        return ("uses unknown IFC type %s" % name, "use a type defined in the %s schema" % schema.key)
      if len(args) != 1 or args[0] is None:
        return ("has %s without exactly one value" % name, "write %s(value)" % name)
      return _ifc_check_value(schema, ents, inner, args[0], False)
    if kind == "e" and ("b" in kinds or "e" in kinds):
      return None
    if kind in kinds:
      return None
    return mismatch()
  if head in "np":
    if kind != "n":
      if kind == "t" and len(value[1]) == 1 and _ifc_kind(value[1][0]) == "n":
        return None
      return mismatch()
    if type(value) is float and not math.isfinite(value):
      return ("has a non-finite number", "use a finite number")
    if head == "p" and strict and value <= 0:
      return ("must be greater than 0 but is %s" % _ifc_show(value), "use a positive value")
    return None
  if head == "s":
    return None if kind in ("s", "t") else mismatch()
  if head == "b":
    if kind == "e" and value in ("T", "F", "U"):
      return None
    return mismatch()
  if head == "e":
    return None if kind == "e" else mismatch()
  if head == "x":
    return None if kind == "x" else mismatch()
  return None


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


class _IfcModel:
  def __init__(self, schema, ents):
    self.schema = schema
    self.ents = ents
    self._index = {}

  def get(self, ident, attr):
    upper, args = self.ents[ident]
    index = self._index.get(upper)
    if index is None:
      index = self._index[upper] = {a[0]: i for i, a in enumerate(self.schema.attrs(upper))}
    i = index.get(attr)
    return args[i] if i is not None and i < len(args) else None

  def ref(self, ident, attr):
    value = self.get(ident, attr)
    return value if type(value) is _IfcRef and value in self.ents else None

  def refs(self, ident, attr):
    value = self.get(ident, attr)
    if type(value) is not list:
      return []
    return [v for v in value if type(v) is _IfcRef and v in self.ents]

  def is_a(self, ident, base):
    return self.schema.is_a(self.ents[ident][0], base)

  def label(self, ident):
    return "#%d %s" % (ident, self.schema.names[self.ents[ident][0]])

  def coords(self, ident, attr="Coordinates"):
    value = self.get(ident, attr)
    if type(value) is list and value and all(type(v) in (int, float) for v in value):
      return value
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


def _ifc_point_list(model, ident):
  if ident is None:
    return None
  value = model.get(ident, "CoordList")
  if type(value) is list and all(type(p) is list and len(p) >= 2 for p in value):
    return value
  return None


def _ifc_bad_index(indices, limit):
  for i in indices:
    if type(i) in (int, float) and (i < 1 or i > limit):
      return i
  return None


def _ifc_curve_outline(model, curve):
  """Return the points of a straight-edged curve, or None for other curves."""
  upper = model.ents[curve][0]
  if upper == "IFCPOLYLINE":
    pts = [model.coords(p) for p in model.refs(curve, "Points")]
    return pts if pts and all(p and len(p) >= 2 for p in pts) else None
  if upper == "IFCINDEXEDPOLYCURVE":
    pts = _ifc_point_list(model, model.ref(curve, "Points"))
    if pts is None:
      return None
    segments = model.get(curve, "Segments")
    if not segments:
      return pts
    out = []
    for seg in segments:
      if type(seg) is not _IfcTyped or seg[0] != "IFCLINEINDEX" or len(seg[1]) != 1:
        return None
      for i in seg[1][0]:
        if type(i) is not int or not 1 <= i <= len(pts):
          return None
        out.append(pts[i - 1])
    return out
  return None


def _ifc_geometry_problem(model, ident):
  """Return (problem, fix) when one geometry entity cannot be built."""
  upper = model.ents[ident][0]
  if upper == "IFCCARTESIANPOINT":
    pts = model.coords(ident)
    if pts is None or len(pts) < 2:
      return ("needs 2 or 3 coordinates", "write ((x,y)) or ((x,y,z))")
  elif upper == "IFCDIRECTION":
    vec = model.coords(ident, "DirectionRatios")
    if vec is None or len(vec) < 2:
      return ("needs 2 or 3 direction ratios", "write ((x,y)) or ((x,y,z))")
    if not any(vec):
      return ("is a zero-length direction", "use a non-zero direction vector")
  elif upper in ("IFCCARTESIANPOINTLIST2D", "IFCCARTESIANPOINTLIST3D"):
    dim = 2 if upper.endswith("2D") else 3
    pts = model.get(ident, "CoordList") or []
    if not pts:
      return ("has no coordinates", "add the coordinate pairs")
    if any(len(p) < dim for p in pts):
      return ("needs %d numbers per point" % dim, "write each point with %d coordinates" % dim)
  elif upper == "IFCPOLYLINE":
    if len(model.refs(ident, "Points")) < 2:
      return ("needs at least 2 points", "add the missing points")
  elif upper == "IFCPOLYLOOP":
    if len(model.refs(ident, "Polygon")) < 3:
      return ("needs at least 3 points", "add the missing corner points")
  elif upper == "IFCINDEXEDPOLYCURVE":
    pts = _ifc_point_list(model, model.ref(ident, "Points"))
    if pts is not None:
      for seg in model.get(ident, "Segments") or []:
        if type(seg) is _IfcTyped and seg[1] and type(seg[1][0]) is list:
          bad = _ifc_bad_index(seg[1][0], len(pts))
          if bad is not None:
            return ("uses point index %s but has %d points" % (bad, len(pts)),
                    "use 1-based indices between 1 and %d" % len(pts))
          if seg[0] == "IFCARCINDEX" and len(seg[1][0]) != 3:
            return ("has an IFCARCINDEX without exactly 3 indices", "give start, middle and end indices")
  elif model.is_a(ident, "IFCTESSELLATEDFACESET"):
    pts = _ifc_point_list(model, model.ref(ident, "Coordinates"))
    if pts is not None:
      limit = len(pts)
      remap = model.get(ident, "PnIndex")
      if remap:
        bad = _ifc_bad_index(remap, limit)
        if bad is not None:
          return ("PnIndex %s is outside its %d points" % (bad, limit), "use 1-based indices within range")
        limit = len(remap)
      if model.is_a(ident, "IFCTRIANGULATEDFACESET"):
        faces = model.get(ident, "CoordIndex") or []
        if any(len(f) != 3 for f in faces):
          return ("has a triangle without exactly 3 indices", "give each triangle 3 indices")
      else:
        faces = [model.get(f, "CoordIndex") or [] for f in model.refs(ident, "Faces")]
        if any(len(f) < 3 for f in faces):
          return ("has a face with fewer than 3 indices", "give each face at least 3 indices")
      for face in faces:
        bad = _ifc_bad_index(face, limit)
        if bad is not None:
          return ("uses point index %s but has %d points" % (bad, limit),
                  "use 1-based indices between 1 and %d" % limit)
  elif model.is_a(ident, "IFCARBITRARYCLOSEDPROFILEDEF"):
    curve = model.ref(ident, "OuterCurve")
    outline = _ifc_curve_outline(model, curve) if curve is not None else None
    if outline is not None:
      distinct = {tuple(p) for p in outline}
      if len(distinct) < 3 or _ifc_area(outline) <= 0.0:
        return ("outer curve encloses no area", "give the profile at least 3 distinct, non-collinear points")
  elif model.is_a(ident, "IFCEXTRUDEDAREASOLID"):
    direction = model.ref(ident, "ExtrudedDirection")
    vec = model.coords(direction, "DirectionRatios") if direction is not None else None
    if vec is not None and len(vec) == 3 and any(vec):
      if abs(vec[2]) <= 1e-9 * math.sqrt(sum(v * v for v in vec)):
        return ("ExtrudedDirection lies in the profile plane",
                "extrude out of the profile plane, usually (0.,0.,1.), and orient the solid with Position")
  elif model.is_a(ident, "IFCREVOLVEDAREASOLID"):
    angle = model.get(ident, "Angle")
    if type(angle) in (int, float) and angle == 0:
      return ("Angle is 0", "use a non-zero revolution angle")
  elif model.is_a(ident, "IFCREPRESENTATION"):
    if not model.refs(ident, "Items"):
      return ("has no geometry items", "add at least one representation item")
  elif model.is_a(ident, "IFCPRODUCTREPRESENTATION"):
    if not model.refs(ident, "Representations"):
      return ("has no representations", "add a representation or set the product's Representation to $")
  elif model.is_a(ident, "IFCCONNECTEDFACESET"):
    if not model.refs(ident, "CfsFaces"):
      return ("has no faces", "add the faces of the shell")
  return None


def _ifc_children(value):
  if type(value) is _IfcRef:
    yield value
  elif type(value) is list:
    for item in value:
      if type(item) is _IfcRef:
        yield item
      elif type(item) is list:
        yield from _ifc_children(item)


def _ifc_walk_geometry(model, report, deadline):
  seen = set()
  for ident in model.ents:
    if not model.is_a(ident, "IFCPRODUCT"):
      continue
    if time.monotonic() > deadline:
      return
    chain = set()
    place = model.ref(ident, "ObjectPlacement")
    while place is not None:
      if place in chain:
        report.add("cycle", "IFC geometry: %s has a placement cycle through %s" % (model.label(ident), model.label(place)),
                   "break the loop in PlacementRelTo")
        break
      chain.add(place)
      place = model.ref(place, "PlacementRelTo")
    stack = [r for r in (model.ref(ident, "Representation"), model.ref(ident, "ObjectPlacement")) if r is not None]
    while stack:
      cur = stack.pop()
      if cur in seen:
        continue
      seen.add(cur)
      found = _ifc_geometry_problem(model, cur)
      if found:
        report.add(("geom", model.ents[cur][0], found[0].split()[0]),
                   "IFC geometry: %s (used by %s) %s" % (model.label(cur), model.label(ident), found[0]), found[1])
      for arg in model.ents[cur][1]:
        for child in _ifc_children(arg):
          if (child in model.ents and child not in seen
              and not _IFC_GEOMETRY_BASES.isdisjoint(model.schema.lineage(model.ents[child][0]))):
            stack.append(child)


_IFC_GEOMETRY_BASES = frozenset((
    "IFCREPRESENTATIONITEM", "IFCREPRESENTATION", "IFCPRODUCTREPRESENTATION",
    "IFCPROFILEDEF", "IFCOBJECTPLACEMENT", "IFCREPRESENTATIONMAP",
))
# Entities whose required attributes and positive sizes decide whether a shape builds.
_IFC_CORE_BASES = frozenset((
    "IFCSOLIDMODEL", "IFCCSGPRIMITIVE3D", "IFCBOOLEANRESULT", "IFCTESSELLATEDFACESET",
    "IFCINDEXEDPOLYGONALFACE", "IFCMAPPEDITEM", "IFCREPRESENTATIONMAP", "IFCPOINT",
    "IFCDIRECTION", "IFCPLACEMENT", "IFCPOLYLINE", "IFCINDEXEDPOLYCURVE", "IFCPOLYLOOP",
    "IFCFACE", "IFCFACEBOUND", "IFCCONNECTEDFACESET", "IFCRECTANGLEPROFILEDEF",
    "IFCCIRCLEPROFILEDEF", "IFCARBITRARYCLOSEDPROFILEDEF", "IFCREPRESENTATION",
    "IFCPRODUCTREPRESENTATION", "IFCLOCALPLACEMENT",
))
_IFC_SIZE_ATTRS = frozenset(("Depth", "XDim", "YDim", "Radius", "XLength", "YLength", "ZLength", "Height"))


def ifc_model_issues(text, budget=_IFC_BUDGET_SEC):
  """Return [(problem, fix), ...] for structural and geometric IFC errors."""
  deadline = time.monotonic() + budget
  text = _IFC_NOISE.sub(lambda m: " " if m.group()[0] == "/" else m.group(), text)
  data = _IFC_DATA_RE.search(text)
  if not data:
    return []
  declared = _IFC_SCHEMA_RE.search(text, 0, data.start())
  key = _ifc_schema_key(declared.group(1)) if declared else None
  if key is None:
    return []
  # Older IFC4X3 drafts differ slightly from the bundled schema.
  draft = key == "IFC4X3_ADD2" and declared.group(1).strip().upper() not in ("IFC4X3", "IFC4X3_ADD2")
  # STEP page escapes such as \S\' can hide a quote inside a string.
  escaped = "\\S\\" in text
  schema = _ifc_load_schema(key)
  report = _IfcReport()
  for entry in ("FILE_DESCRIPTION", "FILE_NAME"):
    if not re.search(entry + r"\s*\(", text[:data.start()], re.I):
      report.add(entry, "IFC header is missing %s" % entry,
                 "write FILE_DESCRIPTION, FILE_NAME and FILE_SCHEMA in the HEADER section")
  ents = {}
  partial = False
  for n, stmt in enumerate(_ifc_statements(text[data.end():])):
    if n % 2000 == 0 and time.monotonic() > deadline:
      partial = True
      break
    head = _IFC_HEAD.match(stmt)
    if not head:
      word = stmt.strip()
      if not word or word.upper().startswith("DATA") or word.upper() == "ENDSEC":
        continue
      if word.upper().startswith("END-ISO"):
        break
      if escaped:
        return []
      report.add("stmt", "IFC statement cannot be parsed: %s" % word[:80], "write each entity as #id=IFCNAME(...);")
      continue
    ident = int(head.group(1))
    if not head.group(2):
      return []  # complex instances are outside this checker's scope
    upper = head.group(2).upper()
    try:
      args = _ifc_parse_args(stmt[head.end():])
    except (_IfcParseError, ValueError, OverflowError) as exc:
      if escaped:
        return []
      report.add(("parse", upper), "IFC #%d=%s cannot be parsed: %s" % (ident, upper, exc),
                 "fix the STEP syntax of this entity")
      continue
    ents[ident] = (upper, args)

  for n, (ident, (upper, args)) in enumerate(ents.items()):
    if n % 2000 == 0 and time.monotonic() > deadline:
      partial = True
      break
    if upper not in schema.names:
      if draft:
        continue
      report.add(("unknown", upper), "IFC #%d uses %s, which is not an entity in %s" % (ident, upper, key),
                 "use an entity name defined in the %s schema" % key)
      continue
    name = schema.names[upper]
    attrs = schema.attrs(upper)
    core = not _IFC_CORE_BASES.isdisjoint(schema.lineage(upper))
    if draft and len(args) != len(attrs):
      continue
    if len(args) > len(attrs):
      order = ", ".join(a[0] for a in attrs)
      report.add(("count", upper), "IFC #%d %s has %d attributes but %s defines %d" % (ident, name, len(args), key, len(attrs)),
                 "write exactly these attributes in order: %s" % order)
      continue
    if len(args) < len(attrs) and any(a[2] == "" for a in attrs[len(args):]):
      order = ", ".join(a[0] for a in attrs)
      report.add(("count", upper), "IFC #%d %s has %d attributes but %s defines %d" % (ident, name, len(args), key, len(attrs)),
                 "write exactly these attributes in order: %s" % order)
    for (attr, code, flag), value in zip(attrs, args):
      if flag == "*" or value is _IFC_DERIVED:
        continue
      if value is None:
        if flag == "" and core:
          report.add(("null", upper, attr), "IFC #%d %s.%s is required but is $" % (ident, name, attr),
                     "supply %s" % _ifc_expect(schema, code))
        continue
      found = _ifc_check_value(schema, ents, code, value, core and attr in _IFC_SIZE_ATTRS)
      if found:
        report.add(("value", upper, attr), "IFC #%d %s.%s %s" % (ident, name, attr, found[0]), found[1])
  
  if not partial and not report.groups:
    _ifc_walk_geometry(_IfcModel(schema, ents), report, deadline)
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
solid_types = ("sweptsolid", "advancedsweptsolid", "brep", "advancedbrep", "csg", "clipping",
               "tessellation", "solidmodel", "surfacemodel", "mappedrepresentation")
skip = ("IfcAnnotation", "IfcGrid", "IfcVirtualElement", "IfcStructuralItem", "IfcAlignment")
def is_a(product, name):
    try:
        return product.is_a(name)
    except Exception:
        return False
todo = []
for product in model.by_type("IfcProduct"):
    shape = getattr(product, "Representation", None)
    if not shape or any(is_a(product, s) for s in skip):
        continue
    for rep in shape.Representations or ():
        ident = (rep.RepresentationIdentifier or "").lower()
        kind = (rep.RepresentationType or "").lower()
        if ident in ("body", "body-fallback") or (not ident and kind in solid_types):
            todo.append(product)
            break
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
  """Schema and geometry problems for one IFC file; never raises."""
  try:
    found = ifc_model_issues(text)
  except Exception:
    found = []
  return found or ifc_mesh_issues(path)
