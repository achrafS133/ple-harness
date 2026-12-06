# my-ple-harness

Multi-role agent harness for the [PLE competition](https://ple-bench.com), built from the official `plan-verify` sample with MCP support and a grader-focused summarizer.

## Roles

| Role | Tools | Purpose |
|------|-------|---------|
| **Planner** | `bash`, `read_file`, MCP (inspect only) | Deliverable paths, methods, verification steps |
| **Worker** | `bash`, `read_file`, `write_file`, `edit_file`, MCP | Execute the plan and produce files |
| **Verifier** | `bash`, `read_file` | `PASS` or numbered gaps; up to `MAX_FIX_ROUNDS` fix loops |
| **Summarizer** | `bash`, `read_file` | `final_message` for the LLM rubric judge |

Model: **`google-cloud/claude-opus-5-5`** (`submission.yaml`).

## Layout

```
serve.py              WebSocket entry (taskbridge)
taskbridge.py         PLE serve protocol
harness/
  config.py           Time budgets, retries, env overrides
  prompts.py          Role system prompts
  agent.py            Tool-calling loop
  tools.py            Container tools + `edit_file`
  mcp.py              Task MCP (`mcp_find` / `mcp_call` or direct tools)
  solve.py            Stage orchestration
```

## Environment

| Variable | Default | Meaning |
|----------|---------|---------|
| `MAX_OUTPUT_TOKENS` | `32000` | Max completion tokens per model call |
| `MAX_FIX_ROUNDS` | `2` | Verifier-driven fix rounds |
| `REASONING_EFFORT` | `max` (Claude) | Override reasoning level |

Competition injects `MODEL_NAME`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, etc. ([docs/models.md](https://github.com/google/physical-engineerings-last-exam/blob/main/docs/models.md) in `ple-main`).

## Local check and dev tasks

From the **`ple-main`** clone (not this repo), with Docker and [model proxy](https://github.com/google/physical-engineerings-last-exam/blob/main/docs/models.md#running-google-cloud-models-on-your-machine) running:

```bash
# Full harness check (smoke + MCP)
uv run python -m kit check ../my-ple-harness --env-file local.env

# Faster (skip smoke/MCP)
uv run python -m kit check ../my-ple-harness --env-file local.env --no-smoke

# A few dev tasks
uv run python eval/run.py ../my-ple-harness --env-file local.env \
  --tasks data-center-site-model,wind-diaphragm-shear,engineers-estimate-check
```

On Windows, run these inside **WSL2** with repos on the Linux filesystem (`~/...`), not `/mnt/c`.

## Submit

Commit everything (including `artifacts/` after a full dev run). From `ple-main`:

```bash
uv run python -m kit check ../my-ple-harness --env-file local.env
```

The last line should read **`ready to submit`** when artifacts and git state are valid.