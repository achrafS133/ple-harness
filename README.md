# my-ple-harness

**Multi-role agent harness for [Physical-Engineering’s Last Exam (PLE)](https://ple-bench.com)** — planner, worker, tiered verifier, and rubric-oriented summarizer on **`google-cloud/claude-opus-5-5`**, with reproducible calc scripts and task MCP support.

`Python` · `WebSocket` · `Docker` · `uv` · `Claude Opus 5.5` · `MCP` · `OpenAI-compatible API`

---

## Overview

This repository is a **competition entry harness**: a WebSocket server that receives each PLE task, drives a model through isolated container tools (`bash`, file I/O, optional MCP), and returns deliverables plus a **`final_message`** for automated graders and LLM rubrics.

It extends the official [`plan-verify`](https://github.com/google/physical-engineerings-last-exam/tree/main/sample_submissions/plan-verify) pattern with:

- **Tier-1-first verification** (safety, codes, feasibility) before completeness or polish  
- **Numerical consistency pass** (units, script → deliverable traceability)  
- **`_work/calcs/`** Python scripts and **`log.md`** calculation audit trail  
- **Discipline-aware prompts** (structural, civil, electrical, mechanical)  
- **Structured verifier output** (`fix=` fields) for targeted repair loops  

---

## Architecture

The harness runs in the **serve container**; the evaluator bridges tool calls into the **task container** (no internet). Model calls egress only to the declared Google Cloud model API.

```mermaid
flowchart TB
  subgraph eval [Evaluator]
    WS[WebSocket client]
  end

  subgraph serve [Serve container]
    SRV[serve.py + taskbridge]
    SOLVE[harness.solve pipeline]
    SRV --> SOLVE
    SOLVE --> P[Planner]
    SOLVE --> W[Worker]
    SOLVE --> SC[Self-check]
    SOLVE --> V[Verifier]
    SOLVE --> NV[Numerical verifier]
    SOLVE --> SU[Summarizer]
    W --> AG[agent.py tool loop]
    P --> AG
    V --> AG
    NV --> AG
    SU --> AG
    AG --> API[Claude Opus 5.5 via egress proxy]
  end

  subgraph task [Task container]
    BASH[bash / files]
    MCP[MCP app servers]
  end

  WS <-->|protocol v1| SRV
  AG <-->|exec read write http| WS
  WS --> BASH
  WS --> MCP
  API -.->|HTTPS only| EGRESS[Egress proxy]
```

**Fix loops:** if the verifier reports `CONSTRAINT` or `NUMERICAL` gaps, the worker repairs before any completeness-only fixes (`MAX_FIX_ROUNDS` / `MAX_CONSTRAINT_FIX_ROUNDS`).

---

## Tools & technologies

| Area | Stack |
|------|--------|
| Language | **Python 3.12** (serve entrypoint, harness package) |
| Protocol | **WebSocket** JSON frames — [PLE serve protocol v1](https://github.com/google/physical-engineerings-last-exam/blob/main/docs/protocol.md) |
| Model | **`google-cloud/claude-opus-5-5`** (OpenAI Chat Completions + reasoning) |
| Client SDK | **OpenAI Python SDK** (`AsyncOpenAI`) |
| Task tools | **bash**, **read_file**, **write_file**, **edit_file** in the task container |
| Task apps | **MCP** (Streamable HTTP) — direct tools or `mcp_find` / `mcp_call` |
| Build / run | **Docker** (linux/amd64 serve image), **`uv`** venv in `submission.yaml` |
| Local validation | **[PLE kit](https://github.com/google/physical-engineerings-last-exam/tree/main/kit)** — `python -m kit check` |
| Dev grading | **Harbor** + `eval/run.py` (from `ple-main` clone) |

---

## How it works

Each task connection runs the same pipeline in `harness/solve.py`:

| Step | Stage | What happens |
|------|--------|----------------|
| 1 | **Setup** | Connect task MCP servers; create `_work/calcs/` and seed `log.md`. |
| 2 | **Planner** | Read-only exploration; plan deliverables, Tier-1 checks, and calc scripts. Parsed output paths are stored in `_work/deliverables.json`. |
| 3 | **Worker** | Write a complete first version of every required deliverable early, then improve it in place (nudged once if none exists after 40% of `WORKER_TURN_BUDGET`); run `python3`; append rows to `log.md`. |
| 4 | **Self-check** | Re-read deliverables and log; align numbers with scripts and plan. |
| 5 | **Deliverable gate** | Deterministic path/format checks (zip, xlsx/csv, ifc, docx/pdf, py). IFC files are checked for balanced parentheses and valid `#` references, and common geometry (extrusions, profiles, point lists, polylines, directions) is walked for unbuildable shapes. A building that declares a gross floor area must match its extruded footprint times its storey count within 1%; if `ifcopenshell` is installed (optional), a sample of products is also meshed. Missing or broken files trigger up to 2 completion-repair rounds. |
| 6 | **Blind auditor** | Fresh-context Tier-1 audit of sources + deliverables only; up to 2 targeted repair rounds. |
| 7 | **Verifier** | Tiered review (constraints → completeness → quality); structured gap lines. |
| 8 | **Numerical pass** | Units, rounding, and script vs deliverable consistency (`NUMERICAL GAPS`). |
| 9 | **Fix loops** | Worker applies `fix=` actions; Tier-1/numerical gaps block lower-tier polish. |
| 10 | **Summarizer** | Grader-facing `final_message`: constraints table, key calculations, checklist. A hard `STOP_BEFORE_SEC = 90` cutoff returns `done` instead of timing out. |

Time is budgeted per stage (`PLAN_SHARE`, `CHECK_SHARE`, wrap-up windows). The shared **`agent.py`** loop handles retries, context trimming, tool errors, and low-clock nudges.

### Roles at a glance

| Role | Tools | Output |
|------|-------|--------|
| **Planner** | `bash`, `read_file`, MCP (inspect) | Written plan (no file changes) |
| **Worker** | Full tools + MCP | Deliverables, `log.md`, summary |
| **Verifier** | `bash`, `read_file` | `PASS` or structured `*_GAPS` sections |
| **Summarizer** | `bash`, `read_file` | `final_message` for the judge |

---

## Repository layout

```
submission.yaml       Entry name, model, Docker install/serve commands
serve.py                WebSocket entry → taskbridge.run(solve)
taskbridge.py           PLE protocol + Session helpers (from official samples)
requirements.txt        openai, websockets
harness/
  solve.py              Pipeline orchestration
  agent.py              Model tool-calling loop
  prompts.py            Role prompts + discipline / verifier formats
  tools.py              Tool dispatch (container + MCP)
  mcp.py                MCP catalog / direct exposure
  config.py             Time budgets, retries, env tunables
  ifc_check.py          Dependency-free IFC structure and geometry checks
```

---

## Configuration

Set in `submission.yaml` under `env:` (optional overrides):

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_OUTPUT_TOKENS` | `32000` | Max completion tokens per model call |
| `MAX_FIX_ROUNDS` | `2` | Completeness/quality fix rounds after Tier-1 clears |
| `OVERLOAD_RETRY_SEC` | `1800` | Seconds of backoff allowed while the model keeps returning 5xx |
| `WORKER_TURN_BUDGET` | `50` | Reference worker length. After 40% of it, the worker is nudged once if no deliverable exists yet. It does not stop the worker; `0` disables the nudge |
| `REASONING_EFFORT` | `max` (Claude) | Reasoning level override |

At runtime the competition injects `MODEL_NAME`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and related variables — see [models.md](https://github.com/google/physical-engineerings-last-exam/blob/main/docs/models.md) in the official repo.

Additional tunables in code (`harness/config.py`): `MAX_CONSTRAINT_FIX_ROUNDS`, time-urgent thresholds, etc.

---

## Quick start

**Prerequisites:** [Docker](https://docs.docker.com/engine/install/), [uv](https://docs.astral.sh/uv/), a clone of the official **[ple-main](https://github.com/google/physical-engineerings-last-exam)** repo (for `kit` and `eval`), and a local **model proxy** for `google-cloud/*` models.

1. **Place this repo** next to `ple-main` (standalone git root):

   ```bash
   git clone <your-remote>/my-ple-harness.git
   cd my-ple-harness
   ```

2. **Model proxy** (example — bills to your GCP project):

   ```bash
   gcloud auth application-default login
   export VERTEXAI_PROJECT=<gcp-project> MODEL_PROXY_KEY=$(openssl rand -hex 24)
   /path/to/ple-main/kit/model_proxy/start.sh &
   export MODEL_PROXY_URL=http://localhost:4000
   ```

3. **Validate the harness** from `ple-main`:

   ```bash
   cd /path/to/ple-main
   uv run python -m kit check ../my-ple-harness --env-file local.env
   ```

   `local.env` should include `MODEL_PROXY_URL` and `MODEL_PROXY_KEY` (keep secrets out of this repo).

4. **Smoke dev tasks** (optional):

   ```bash
   uv run python eval/run.py ../my-ple-harness --env-file local.env \
     --tasks data-center-site-model,wind-diaphragm-shear,engineers-estimate-check
   ```

**Windows:** use **WSL2** and keep both repos on the Linux filesystem (`~/...`), not `/mnt/c`, to avoid line-ending and symlink issues during `kit check`.

---

## Local development

| Command | Purpose |
|---------|---------|
| `uv run python -m kit validate ../my-ple-harness` | Validate `submission.yaml` only (no Docker) |
| `uv run python -m kit check ../my-ple-harness --no-smoke` | Faster iterate: skip smoke/MCP tasks |
| `uv run python -m kit up ../my-ple-harness` | Run serve container; print `ws://` URL |

Full checklist stages and limits: [kit/README.md](https://github.com/google/physical-engineerings-last-exam/blob/main/kit/README.md).

---

## Submit

1. Run the full dev set if you need **`artifacts/`** for the public dev benchmark.  
2. Commit harness + artifacts; from `ple-main`:

   ```bash
   uv run python -m kit check ../my-ple-harness --env-file local.env
   ```

3. Confirm the final line reads **`ready to submit`**, then push to GitHub per [competition instructions](https://ple-bench.com).

---

## References

- [PLE competition & leaderboard](https://ple-bench.com)  
- [Official benchmark repo (`ple-main`)](https://github.com/google/physical-engineerings-last-exam)  
- [Serve protocol](https://github.com/google/physical-engineerings-last-exam/blob/main/docs/protocol.md) · [Models](https://github.com/google/physical-engineerings-last-exam/blob/main/docs/models.md) · [Artifacts](https://github.com/google/physical-engineerings-last-exam/blob/main/docs/artifacts.md)

---

## License

Apache 2.0 (Google LLC copyright headers in source files; aligned with official PLE sample submissions).