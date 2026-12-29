# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline pre-submission validator for a PLE harness repository.

Usage:
  python scripts/verify_submission.py
  python scripts/verify_submission.py --root . --final
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

APPROVED_MODELS = frozenset({
    "google-cloud/gemini-4-argon",
    "google-cloud/gemini-4-carbon",
    "google-cloud/gemini-4-neon",
    "google-cloud/gemini-4-hydrogen",
    "google-cloud/gemini-3.8-flash",
    "google-cloud/gemini-3.1-pro-preview",
    "google-cloud/claude-opus-5-5",
    "google-cloud/gpt-oss-120b",
    "google-cloud/glm-5.2",
    "google-cloud/gemma-4-26b",
    "google-cloud/llama-4-maverick",
})
NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]{1,38}")
KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:sk-(?:ant-|proj-)?|AIza|gh[pousr]_|hf_|xox[baprs]-)"
    r"[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]{0,64}PRIVATE KEY-----)"
)
LFS_PREFIX = "version https://git-lfs.github.com/spec/v1"
ARTIFACT_MAX_BYTES = 512 * 1024 * 1024
ARTIFACT_MAX_FILES = 10_000
REPO_MAX_BYTES = 1 * 1024 * 1024 * 1024
WRITEUP_FIGURES = (
    "writeup_figures/score_vs_cost.png",
    "writeup_figures/failure_breakdown.png",
)
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache"}


class Report:
  def __init__(self) -> None:
    self.errors: list[str] = []
    self.warnings: list[str] = []
    self.notes: list[str] = []

  def error(self, message: str) -> None:
    self.errors.append(message)

  def warn(self, message: str) -> None:
    self.warnings.append(message)

  def note(self, message: str) -> None:
    self.notes.append(message)


def parse_submission_yaml(text: str) -> dict[str, Any]:
  """Parse the small submission.yaml subset used by PLE entries."""
  data: dict[str, Any] = {}
  env: dict[str, str] = {}
  lines = text.splitlines()
  idx = 0
  while idx < len(lines):
    raw = lines[idx]
    idx += 1
    if not raw.strip() or raw.lstrip().startswith("#"):
      continue
    if raw.startswith(" ") or raw.startswith("\t"):
      continue
    if ":" not in raw:
      raise ValueError(f"invalid YAML line: {raw}")
    key, rest = raw.split(":", 1)
    key = key.strip()
    rest = rest.strip()
    if key == "env":
      while idx < len(lines) and (
          lines[idx].startswith(" ") or lines[idx].startswith("\t") or not lines[idx].strip()
      ):
        item = lines[idx]
        idx += 1
        if not item.strip() or item.lstrip().startswith("#"):
          continue
        if ":" not in item:
          raise ValueError(f"invalid env line: {item}")
        env_key, env_val = item.split(":", 1)
        env[env_key.strip()] = env_val.strip().strip("\"'")
      data["env"] = env
      continue
    if rest in (">", ">-", "|", "|-"):
      block: list[str] = []
      while idx < len(lines) and (
          lines[idx].startswith(" ") or lines[idx].startswith("\t")
      ):
        block.append(lines[idx].strip())
        idx += 1
      data[key] = " ".join(block)
      continue
    data[key] = rest.strip("\"'")
  if env and "env" not in data:
    data["env"] = env
  return data


def _iter_files(root: Path) -> list[Path]:
  found: list[Path] = []
  for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
    dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
    base = Path(dirpath)
    for name in filenames:
      found.append(base / name)
  return found


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
  return subprocess.run(
      ["git", "-C", str(root), *args],
      check=False,
      capture_output=True,
      text=True,
  )


def _looks_like_secret_value(value: str) -> bool:
  if KEY_RE.search(value):
    return True
  lowered = value.lower()
  return any(token in lowered for token in ("api_key", "secret", "password", "token="))


def check_license(root: Path, report: Report) -> None:
  path = root / "LICENSE"
  if not path.is_file():
    report.error("LICENSE is missing; Apache-2.0 is required")
    return
  text = path.read_text(encoding="utf-8", errors="replace")
  if "Apache License" not in text or "Version 2.0" not in text:
    report.error("LICENSE is present but is not Apache License Version 2.0")


def check_submission_yaml(root: Path, report: Report, final: bool) -> None:
  path = root / "submission.yaml"
  if not path.is_file():
    report.error("submission.yaml is missing")
    return
  try:
    data = parse_submission_yaml(path.read_text(encoding="utf-8"))
  except ValueError as exc:
    report.error(f"submission.yaml is invalid: {exc}")
    return
  name = str(data.get("name") or "")
  if not NAME_RE.fullmatch(name) or not (2 <= len(name) <= 39):
    report.error(
        "submission.yaml name must be 2-39 characters of a-z, 0-9, and '-'"
    )
  model_api = str(data.get("model_api") or "")
  if not model_api:
    report.error("submission.yaml model_api is missing")
  elif final:
    if model_api not in APPROVED_MODELS:
      report.error(
          "submission.yaml model_api must be an approved google-cloud/* model"
          f" when --final is set (got {model_api!r})"
      )
  elif not model_api.startswith("google-cloud/"):
    report.warn(
        f"model_api {model_api!r} is local-only; --final requires google-cloud/*"
    )
  env = data.get("env") or {}
  if env and not isinstance(env, dict):
    report.error("submission.yaml env must be a mapping")
    return
  for key, value in env.items():
    if _looks_like_secret_value(str(value)) or _looks_like_secret_value(str(key)):
      report.error(f"submission.yaml env.{key} looks like a secret")


def check_required_files(root: Path, report: Report) -> None:
  for name in ("serve.py", "taskbridge.py"):
    if not (root / name).is_file():
      report.error(f"{name} is missing from the repository root")


def check_secrets_symlinks_lfs(root: Path, report: Report) -> None:
  tracked = _git(root, "ls-files", "-z")
  tracked_names = (
      [name for name in tracked.stdout.split("\0") if name]
      if tracked.returncode == 0
      else []
  )
  for name in tracked_names:
    lowered = name.lower()
    if lowered.endswith(".env") or Path(name).name in {".env", "local.env"}:
      report.error(f"committed environment file is not allowed: {name}")
  for path in _iter_files(root):
    rel = path.relative_to(root).as_posix()
    if path.is_symlink() or (root / rel).is_symlink():
      report.error(f"symlink is not allowed: {rel}")
      continue
    if path.name in {".env", "local.env"} or path.name.endswith(".env"):
      report.error(f"environment file present: {rel}")
    try:
      head = path.read_bytes()[:240]
    except OSError as exc:
      report.warn(f"could not read {rel}: {exc}")
      continue
    if head.startswith(LFS_PREFIX.encode("ascii")):
      report.error(f"Git LFS pointer is not allowed: {rel}")
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".zip", ".ifc"}:
      continue
    try:
      text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
      continue
    if KEY_RE.search(text):
      report.error(f"possible API key or private key in {rel}")


def check_repo_size(root: Path, report: Report) -> None:
  total = 0
  git_dir = root / ".git"
  for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
    if Path(dirpath) == root:
      dirnames[:] = [name for name in dirnames if name not in {".venv", "__pycache__"}]
    for name in filenames:
      path = Path(dirpath) / name
      try:
        total += path.stat().st_size
      except OSError:
        continue
  if git_dir.exists() and not git_dir.is_dir():
    try:
      total += git_dir.stat().st_size
    except OSError:
      pass
  report.note(f"repository size including .git: {total} bytes")
  if total >= REPO_MAX_BYTES:
    report.error(
        f"repository size {total} bytes is not safely below the 1 GiB limit"
    )
  elif total >= int(REPO_MAX_BYTES * 0.9):
    report.warn(
        f"repository size {total} bytes is close to the 1 GiB limit"
    )


def check_writeup_assets(root: Path, report: Report) -> None:
  if not (root / "thumbnail.png").is_file():
    report.warn("thumbnail.png is missing")
  for rel in WRITEUP_FIGURES:
    if not (root / rel).is_file():
      report.warn(f"required writeup figure is missing: {rel}")


def _manifest_schema_errors(manifest: dict[str, Any], final: bool) -> list[str]:
  errors: list[str] = []
  if manifest.get("format") != 1:
    errors.append("manifest.json format must be 1")
  harness = manifest.get("harness")
  if not isinstance(harness, dict):
    errors.append("manifest.json harness object is missing")
    return errors
  tree = harness.get("tree")
  if not isinstance(tree, str) or len(tree) < 32:
    errors.append("manifest.json harness.tree must be a digest string")
  if final and harness.get("dirty") is not False:
    errors.append("manifest.json harness.dirty must be false when --final is set")
  tasks = manifest.get("tasks")
  if not isinstance(tasks, dict):
    errors.append("manifest.json tasks object is missing")
  return errors


def check_artifacts(root: Path, report: Report, final: bool) -> None:
  artifacts = root / "artifacts"
  if not artifacts.exists():
    report.note("artifacts/ is not present; skipped artifact checks")
    return
  if not artifacts.is_dir() or artifacts.is_symlink():
    report.error("artifacts/ must be an unpacked directory")
    return
  total = 0
  files = 0
  for dirpath, dirnames, filenames in os.walk(artifacts, followlinks=False):
    for name in list(dirnames) + list(filenames):
      path = Path(dirpath) / name
      if path.is_symlink():
        report.error(f"symlink inside artifacts/: {path.relative_to(root)}")
    for name in filenames:
      path = Path(dirpath) / name
      files += 1
      try:
        total += path.stat().st_size
      except OSError:
        continue
  report.note(f"artifacts/: {files} files, {total} bytes")
  if total > ARTIFACT_MAX_BYTES:
    report.error(f"artifacts/ unpacked size {total} exceeds 512 MiB")
  if files > ARTIFACT_MAX_FILES:
    report.error(f"artifacts/ file count {files} exceeds 10,000")
  manifest_path = artifacts / "manifest.json"
  if not manifest_path.is_file():
    report.error("artifacts/manifest.json is missing")
    return
  try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as exc:
    report.error(f"artifacts/manifest.json is not valid JSON: {exc}")
    return
  if not isinstance(manifest, dict):
    report.error("artifacts/manifest.json must be a JSON object")
    return
  for message in _manifest_schema_errors(manifest, final):
    report.error(message)
  tasks = manifest.get("tasks") if isinstance(manifest.get("tasks"), dict) else {}
  for task_id, record in tasks.items():
    if not isinstance(record, dict):
      report.error(f"manifest task {task_id} is not an object")
      continue
    reward = record.get("reward")
    files_map = record.get("files")
    if reward == 0 or reward == 0.0:
      report.warn(f"task {task_id} has reward == 0.0; review before submit")
    if files_map == {}:
      report.warn(f"task {task_id} has empty files: {{}}; review before submit")


def verify(root: Path, final: bool = False) -> Report:
  report = Report()
  check_license(root, report)
  check_submission_yaml(root, report, final)
  check_required_files(root, report)
  check_secrets_symlinks_lfs(root, report)
  check_repo_size(root, report)
  check_writeup_assets(root, report)
  check_artifacts(root, report, final)
  return report


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=Path("."))
  parser.add_argument(
      "--final",
      action="store_true",
      help="Require google-cloud model_api and harness.dirty == false",
  )
  args = parser.parse_args(argv)
  root = args.root.resolve()
  report = verify(root, final=args.final)
  for message in report.notes:
    print(f"NOTE: {message}")
  for message in report.warnings:
    print(f"WARN: {message}")
  for message in report.errors:
    print(f"ERROR: {message}")
  if report.errors:
    print(f"FAILED: {len(report.errors)} error(s), {len(report.warnings)} warning(s)")
    return 1
  print(f"OK: {len(report.warnings)} warning(s)")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
