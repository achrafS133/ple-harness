# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Cross-model comparison table and writeup figures for Stage 1 Criterion 3.

Usage:
  python scripts/compare_models.py \\
      --run "gemini-3.5-flash-lite=runs/lite/results.json" \\
      --run "gemini-3.8-flash=runs/flash/artifacts" \\
      --out writeup_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for path in (ROOT, SCRIPTS):
  if str(path) not in sys.path:
    sys.path.insert(0, str(path))

from plot_results import (  # noqa: E402
    FAILING_OUTCOMES,
    load_run_tasks,
    parse_run_arg,
    plot_failure_breakdown,
    plot_score_vs_cost,
    summarize_run,
)


def _fmt_score(value: float | None) -> str:
  return "n/a" if value is None else f"{value:.3f}"


def _fmt_num(value: float | None, digits: int = 1) -> str:
  return "n/a" if value is None else f"{value:.{digits}f}"


def failure_modes(
    loaded: list[tuple[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
  """Split shared vs model-specific failing tasks across runs."""
  by_label = {
      label: {task["task_id"]: task for task in tasks} for label, tasks in loaded
  }
  all_ids = sorted({task_id for mapping in by_label.values() for task_id in mapping})
  shared: list[str] = []
  specific: dict[str, list[str]] = {label: [] for label, _ in loaded}
  for task_id in all_ids:
    failing = []
    passing = []
    for label, mapping in by_label.items():
      task = mapping.get(task_id)
      if task is None:
        continue
      failed = task["outcome"] in FAILING_OUTCOMES or (
          task["score"] is not None and task["score"] < 0.8
      )
      (failing if failed else passing).append(label)
    if failing and not passing and len(failing) == len(by_label):
      modes = {
          by_label[label][task_id]["outcome"]
          for label in failing
          if task_id in by_label[label]
      }
      shared.append(f"{task_id} ({', '.join(sorted(modes))})")
    elif failing and passing:
      for label in failing:
        outcome = by_label[label][task_id]["outcome"]
        specific[label].append(f"{task_id} ({outcome})")
    elif failing and len(failing) < len(by_label):
      for label in failing:
        outcome = by_label[label][task_id]["outcome"]
        specific[label].append(f"{task_id} ({outcome})")
  return {"shared": shared, "model_specific": specific}


def comparison_markdown(
    summaries: list[dict[str, Any]],
    modes: dict[str, Any],
) -> str:
  disciplines = sorted({
      disc
      for summary in summaries
      for disc in (summary.get("mean_score_by_discipline") or {})
  })
  header = [
      "Model / run",
      "Mean score",
      "Mean tokens/task",
      "Mean runtime (s)",
      *[f"{disc} mean" for disc in disciplines],
  ]
  lines = [
      "# Cross-model comparison",
      "",
      "| " + " | ".join(header) + " |",
      "| " + " | ".join("---" for _ in header) + " |",
  ]
  for summary in summaries:
    row = [
        summary["label"],
        _fmt_score(summary.get("mean_score")),
        _fmt_num(summary.get("mean_tokens"), 0),
        _fmt_num(summary.get("mean_runtime_sec"), 0),
    ]
    by_disc = summary.get("mean_score_by_discipline") or {}
    row.extend(_fmt_score(by_disc.get(disc)) for disc in disciplines)
    lines.append("| " + " | ".join(row) + " |")

  lines.extend(["", "## Failure modes", ""])
  shared = modes.get("shared") or []
  lines.append(
      "- Shared failures: " + (", ".join(shared) if shared else "none")
  )
  specific = modes.get("model_specific") or {}
  for label, items in specific.items():
    lines.append(
        f"- {label}-specific failures: "
        + (", ".join(items) if items else "none")
    )
  lines.append("")
  return "\n".join(lines)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--run",
      action="append",
      required=True,
      help='LABEL=PATH_TO_ARTIFACTS_OR_RESULTS (repeatable)',
  )
  parser.add_argument(
      "--out",
      type=Path,
      default=Path("writeup_figures"),
      help="Output directory for the Markdown table and figures",
  )
  args = parser.parse_args()

  loaded: list[tuple[str, list[dict[str, Any]]]] = []
  for spec in args.run:
    label, path = parse_run_arg(spec)
    tasks = load_run_tasks(path)
    if not tasks:
      raise SystemExit(f"No task result JSON files found under: {path}")
    loaded.append((label, tasks))

  args.out.mkdir(parents=True, exist_ok=True)
  summaries = [summarize_run(label, tasks) for label, tasks in loaded]
  modes = failure_modes(loaded)
  markdown = comparison_markdown(summaries, modes)
  table_path = args.out / "cross_model_comparison.md"
  table_path.write_text(markdown, encoding="utf-8")
  print(markdown)
  print(f"Wrote {table_path}")

  metrics_path = args.out / "writeup_metrics.json"
  metrics_path.write_text(
      json.dumps({"runs": summaries, "failure_modes": modes}, indent=2) + "\n",
      encoding="utf-8",
  )
  print(f"Wrote {metrics_path}")
  plot_score_vs_cost(summaries, args.out / "score_vs_cost.png")
  plot_failure_breakdown(loaded, args.out / "failure_breakdown.png")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
