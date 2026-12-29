# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the pre-submission integrity validator."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.verify_submission import verify

LICENSE = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/
"""

VALID_YAML = """name: my-ple-harness
model_api: google-cloud/claude-opus-5-5
serve: python serve.py
env:
  MAX_OUTPUT_TOKENS: "32000"
"""


def _write_repo(root: Path, yaml_text: str = VALID_YAML) -> None:
  (root / "LICENSE").write_text(LICENSE, encoding="utf-8")
  (root / "submission.yaml").write_text(yaml_text, encoding="utf-8")
  (root / "serve.py").write_text("print('serve')\n", encoding="utf-8")
  (root / "taskbridge.py").write_text("print('bridge')\n", encoding="utf-8")
  (root / "thumbnail.png").write_bytes(b"png")
  figures = root / "writeup_figures"
  figures.mkdir()
  (figures / "score_vs_cost.png").write_bytes(b"png")
  (figures / "failure_breakdown.png").write_bytes(b"png")


def test_valid_repo_passes(tmp_path):
  _write_repo(tmp_path)
  report = verify(tmp_path, final=True)
  assert report.errors == []


def test_missing_license_and_bad_name_fail(tmp_path):
  _write_repo(tmp_path, yaml_text='name: X\nmodel_api: google-cloud/claude-opus-5-5\nserve: python serve.py\n')
  (tmp_path / "LICENSE").unlink()
  report = verify(tmp_path, final=True)
  assert any("LICENSE" in item for item in report.errors)
  assert any("name" in item for item in report.errors)


def test_final_rejects_local_model_and_env_secret(tmp_path):
  _write_repo(
      tmp_path,
      yaml_text=(
          "name: my-ple-harness\n"
          "model_api: gemini/gemini-3.5-flash-lite\n"
          "serve: python serve.py\n"
          "env:\n"
          f"  OPENAI_API_KEY: \"{'sk-' + 'A' * 12 + 'b' * 12 + '9' * 8}\"\n"
      ),
  )
  report = verify(tmp_path, final=True)
  assert any("google-cloud" in item for item in report.errors)
  assert any("secret" in item for item in report.errors)


def test_symlink_and_lfs_and_dotenv_fail(tmp_path):
  _write_repo(tmp_path)
  (tmp_path / ".env").write_text("OPENAI_API_KEY=secret\n", encoding="utf-8")
  target = tmp_path / "serve.py"
  link = tmp_path / "serve-link.py"
  link.symlink_to(target)
  (tmp_path / "big.bin").write_text(
      "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n",
      encoding="utf-8",
  )
  report = verify(tmp_path, final=False)
  joined = "\n".join(report.errors)
  assert "environment file" in joined
  assert "symlink" in joined
  assert "Git LFS" in joined


def test_manifest_flags_zero_reward_empty_files_and_dirty_final(tmp_path):
  _write_repo(tmp_path)
  artifacts = tmp_path / "artifacts"
  artifacts.mkdir()
  manifest = {
      "format": 1,
      "harness": {
          "name": "my-ple-harness",
          "tree": "a" * 64,
          "dirty": True,
      },
      "tasks": {
          "data-center-site-model": {
              "reward": 0.0,
              "files": {},
          }
      },
  }
  (artifacts / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  report = verify(tmp_path, final=True)
  assert any("dirty" in item for item in report.errors)
  assert any("reward == 0.0" in item for item in report.warnings)
  assert any("empty files" in item for item in report.warnings)


def test_valid_manifest_without_final_allows_dirty(tmp_path):
  _write_repo(tmp_path)
  artifacts = tmp_path / "artifacts"
  artifacts.mkdir()
  manifest = {
      "format": 1,
      "harness": {"tree": "b" * 64, "dirty": True},
      "tasks": {
          "wind-diaphragm-shear": {
              "reward": 0.07,
              "files": {"filesystem/out.zip": "abc"},
          }
      },
  }
  (artifacts / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  report = verify(tmp_path, final=False)
  assert report.errors == []
