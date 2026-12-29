# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Generate Stage 1 writeup figures from PLE artifacts or results.json.

Outputs:
  - score_vs_cost.png
  - failure_breakdown.png
  - writeup_metrics.json

Usage (from repo root):
  python scripts/plot_results.py --run "gemini-3.5-flash-lite=path/to/artifacts"
  python scripts/plot_results.py \\
      --run "flash-lite=runs/lite/results.json" \\
      --run "flash=runs/flash/artifacts" \\
      --out writeup_figures
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any

DISCIPLINE_PATTERNS = [
    (re.compile(r"struct|seismic|diaphragm|shear|wind|beam|column|truss|footing|slab", re.I), "structural"),
    (re.compile(r"civil|site|grad|drain|storm|soil|geotech|found|earth|excavat|shor|spill|estimate", re.I), "civil"),
    (re.compile(r"elec|volt|amp|cable|feeder|solar|pv|power|switch|substat|duct|energiz|grid|circuit", re.I), "electrical"),
    (re.compile(r"mech|hvac|mep|cool|chill|pipe|pump|cfd|fire|ifc|clash|thermal|ductwork|busway", re.I), "mechanical"),
]

OUTCOME_COLORS = {
    "pass (>=0.8)": "#2E7D32",
    "partial (0.3-0.8)": "#F9A825",
    "constraint/numerical": "#D84315",
    "missing deliverable": "#8E24AA",
    "timeout": "#546E7A",
    "runtime error": "#C62828",
}

FAILING_OUTCOMES = frozenset({
    "constraint/numerical",
    "missing deliverable",
    "timeout",
    "runtime error",
    "partial (0.3-0.8)",
})


def infer_discipline(task_id: str, record: dict[str, Any]) -> str:
  explicit = str(record.get("discipline") or record.get("domain") or "").lower()
  if explicit in ("structural", "civil", "electrical", "mechanical"):
    return explicit
  for pattern, label in DISCIPLINE_PATTERNS:
    if pattern.search(task_id):
      return label
  return "other"


def _first_float(d: dict[str, Any], *keys: str) -> float | None:
  for key in keys:
    val = d.get(key)
    if isinstance(val, (int, float)):
      return float(val)
  return None


def _extract_reward(record: dict[str, Any]) -> float | None:
  score = _first_float(record, "score", "reward", "mean_reward", "mean_score")
  if score is not None:
    return score
  verifier = record.get("verifier_result")
  if isinstance(verifier, dict):
    rewards = verifier.get("rewards")
    if isinstance(rewards, dict):
      return _first_float(rewards, "reward", "score")
    return _first_float(verifier, "reward", "score")
  return None


def _extract_cost(record: dict[str, Any]) -> float | None:
  cost = _first_float(record, "cost_usd", "cost", "total_cost_usd", "api_cost_usd")
  if cost is not None:
    return cost
  usage = record.get("usage")
  if isinstance(usage, dict):
    return _first_float(usage, "cost_usd", "cost", "total_cost_usd")
  return None


def _extract_tokens(record: dict[str, Any]) -> int:
  tok = _first_float(record, "total_tokens", "tokens")
  if tok is not None:
    return int(tok)
  nested = record.get("tokens")
  if isinstance(nested, dict):
    inp = _first_float(nested, "input", "prompt_tokens", "input_tokens") or 0
    out = _first_float(nested, "output", "completion_tokens", "output_tokens") or 0
    cache = _first_float(nested, "cache", "cache_read", "cached_tokens") or 0
    # Cached reads count toward the Stage 2 cap; include them when reported
    # separately from uncached input.
    if cache and inp and cache > inp:
      return int(inp + cache + out)
    return int(inp + out)
  inp = _first_float(record, "prompt_tokens", "input_tokens") or 0
  out = _first_float(record, "completion_tokens", "output_tokens") or 0
  if inp or out:
    return int(inp + out)
  usage = record.get("usage")
  if isinstance(usage, dict):
    total = _first_float(usage, "total_tokens", "tokens")
    if total is not None:
      return int(total)
    return int(
        (_first_float(usage, "prompt_tokens", "input_tokens") or 0)
        + (_first_float(usage, "completion_tokens", "output_tokens") or 0)
    )
  return 0


def classify_outcome(record: dict[str, Any], score: float | None) -> str:
  text = json.dumps(record, default=str).lower()
  status = str(record.get("status") or record.get("ended") or "").lower()
  if record.get("timed_out") or "timeout" in status:
    return "timeout"
  if record.get("exception_info") or status in ("error", "failed"):
    if score is None or score == 0:
      return "runtime error"
  if score is not None and score >= 0.8:
    return "pass (>=0.8)"
  if score is not None and score >= 0.3:
    return "partial (0.3-0.8)"
  if "missing" in text and ("deliverable" in text or "file" in text):
    return "missing deliverable"
  if any(key in text for key in ("constraint", "numerical", "unit", "safety", "code")):
    return "constraint/numerical"
  if score == 0:
    return "constraint/numerical"
  return "constraint/numerical"


def _normalize_record(task_id: str, raw: dict[str, Any]) -> dict[str, Any]:
  score = _extract_reward(raw)
  duration = _first_float(raw, "duration_sec", "runtime_sec", "elapsed_sec", "seconds")
  return {
      "task_id": task_id,
      "discipline": infer_discipline(task_id, raw),
      "score": score,
      "cost_usd": _extract_cost(raw),
      "tokens": _extract_tokens(raw),
      "duration_sec": duration,
      "outcome": classify_outcome(raw, score),
  }


def _items_from_payload(data: Any) -> list[dict[str, Any]]:
  if isinstance(data, list):
    return [item for item in data if isinstance(item, dict)]
  if not isinstance(data, dict):
    return []
  for key in ("tasks", "results", "trials"):
    items = data.get(key)
    if isinstance(items, list):
      return [item for item in items if isinstance(item, dict)]
    if isinstance(items, dict):
      rows = []
      for task_id, item in items.items():
        if isinstance(item, dict):
          rows.append({"task_id": task_id, **item})
      return rows
  return []


def load_run_tasks(path: Path) -> list[dict[str, Any]]:
  """Load per-task records from artifacts/, results.json, or a run directory."""
  if not path.exists():
    raise FileNotFoundError(f"Run path not found: {path}")

  tasks: list[dict[str, Any]] = []
  seen: set[str] = set()

  def add_item(item: dict[str, Any], fallback: str = "") -> None:
    tid = str(
        item.get("task_id")
        or item.get("task_name")
        or item.get("id")
        or item.get("task")
        or item.get("name")
        or fallback
    )
    if not tid or tid in seen:
      return
    seen.add(tid)
    tasks.append(_normalize_record(tid, item))

  files: list[Path] = []
  if path.is_file():
    files.append(path)
    search_root = path.parent
  else:
    search_root = path
    for name in ("results.json", "summary.json", "manifest.json"):
      candidate = path / name
      if candidate.is_file():
        files.append(candidate)
    nested_results = path / "artifacts" / "manifest.json"
    if nested_results.is_file():
      files.append(nested_results)

  for candidate in files:
    try:
      data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
      continue
    for item in _items_from_payload(data):
      add_item(item)

  if path.is_dir():
    for result_file in sorted(search_root.rglob("result.json")):
      try:
        data = json.loads(result_file.read_text(encoding="utf-8"))
      except (OSError, json.JSONDecodeError):
        continue
      if isinstance(data, dict):
        add_item(data, fallback=result_file.parent.name)

  return tasks


def summarize_run(label: str, tasks: list[dict[str, Any]]) -> dict[str, Any]:
  scores = [task["score"] for task in tasks if task["score"] is not None]
  costs = [task["cost_usd"] for task in tasks if task["cost_usd"] is not None]
  tokens = [task["tokens"] for task in tasks if task["tokens"] > 0]
  durations = [
      task["duration_sec"] for task in tasks if task["duration_sec"] is not None
  ]
  outcomes = Counter(task["outcome"] for task in tasks)
  by_disc: dict[str, list[float]] = defaultdict(list)
  for task in tasks:
    if task["score"] is not None:
      by_disc[task["discipline"]].append(task["score"])
  failures = [
      task for task in tasks if task["outcome"] in FAILING_OUTCOMES or (
          task["score"] is not None and task["score"] < 0.8
      )
  ]
  return {
      "label": label,
      "n_tasks": len(tasks),
      "mean_score": (sum(scores) / len(scores)) if scores else None,
      "mean_cost_usd": (sum(costs) / len(costs)) if costs else None,
      "mean_tokens": (sum(tokens) / len(tokens)) if tokens else None,
      "mean_tokens_m": (sum(tokens) / len(tokens) / 1e6) if tokens else None,
      "mean_runtime_sec": (sum(durations) / len(durations)) if durations else None,
      "mean_runtime_min": (sum(durations) / len(durations) / 60.0) if durations else None,
      "outcomes": dict(outcomes),
      "mean_score_by_discipline": {
          disc: round(sum(vals) / len(vals), 4) for disc, vals in sorted(by_disc.items())
      },
      "failed_tasks": sorted(task["task_id"] for task in failures),
  }


def plot_score_vs_cost(summaries: list[dict[str, Any]], out_path: Path) -> bool:
  try:
    import matplotlib.pyplot as plt
  except ImportError:
    print(f"Skipping {out_path.name}: matplotlib is not installed.")
    return False

  use_cost = any(summary["mean_cost_usd"] is not None for summary in summaries)
  x_key = "mean_cost_usd" if use_cost else "mean_tokens_m"
  x_label = (
      "Mean Cost per Task (USD)" if use_cost else "Mean Tokens per Task (Millions)"
  )
  points = [
      summary
      for summary in summaries
      if summary["mean_score"] is not None and summary[x_key] is not None
  ]
  if not points:
    print(f"Skipping {out_path.name}: no runs contain both score and {x_key}.")
    return False

  fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
  for idx, summary in enumerate(points):
    x_val = summary[x_key]
    y_val = summary["mean_score"] * 100.0
    ax.scatter(x_val, y_val, s=110, zorder=4)
    ax.annotate(
        f"{summary['label']}\n({y_val:.1f}%, n={summary['n_tasks']})",
        (x_val, y_val),
        textcoords="offset points",
        xytext=(8, 6 if idx % 2 == 0 else -18),
        fontsize=8.5,
    )
  ax.set_xlabel(x_label)
  ax.set_ylabel("Mean Dev Score (%)")
  ax.set_title("PLE Dev Set: Score vs. Compute Cost")
  ax.set_ylim(0, 100)
  ax.grid(True, linestyle="--", alpha=0.45)
  fig.tight_layout()
  fig.savefig(out_path)
  plt.close(fig)
  print(f"Wrote {out_path}")
  return True


def plot_failure_breakdown(
    runs: list[tuple[str, list[dict[str, Any]]]], out_path: Path
) -> bool:
  try:
    import matplotlib.pyplot as plt
  except ImportError:
    print(f"Skipping {out_path.name}: matplotlib is not installed.")
    return False

  if not runs or not any(tasks for _, tasks in runs):
    print(f"Skipping {out_path.name}: no tasks loaded.")
    return False

  labels = [label for label, _ in runs]
  categories = [
      cat
      for cat in OUTCOME_COLORS
      if any(task["outcome"] == cat for _, tasks in runs for task in tasks)
  ]
  fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=160)
  bottoms = [0] * len(labels)
  for cat in categories:
    vals = [
        sum(1 for task in tasks if task["outcome"] == cat) for _, tasks in runs
    ]
    ax.bar(
        labels,
        vals,
        bottom=bottoms,
        label=cat,
        color=OUTCOME_COLORS[cat],
        edgecolor="white",
        linewidth=0.6,
    )
    bottoms = [base + val for base, val in zip(bottoms, vals)]

  ax.set_ylabel("Number of Tasks")
  ax.set_title("Failure Breakdown by Model / Run")
  ax.legend(loc="upper right", fontsize=8, frameon=True)
  ax.grid(axis="y", linestyle="--", alpha=0.4)
  fig.tight_layout()
  fig.savefig(out_path)
  plt.close(fig)
  print(f"Wrote {out_path}")
  return True


def parse_run_arg(spec: str) -> tuple[str, Path]:
  if "=" not in spec:
    path = Path(spec)
    return path.name or "run", path
  label, raw_path = spec.split("=", 1)
  return label.strip(), Path(raw_path.strip())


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
      help="Output directory for figures and summary JSON",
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
  metrics_path = args.out / "writeup_metrics.json"
  metrics_path.write_text(
      json.dumps({"runs": summaries}, indent=2) + "\n", encoding="utf-8"
  )
  print(f"Wrote {metrics_path}")
  plot_score_vs_cost(summaries, args.out / "score_vs_cost.png")
  plot_failure_breakdown(loaded, args.out / "failure_breakdown.png")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
