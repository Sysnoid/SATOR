---
title: Quickstart
sidebar_position: 2
slug: /quickstart
---

# 2. Quickstart

Start a local server, submit an optimization request, and retrieve the proposed
settings. For GPU and Docker instructions, see [§3 Installation](03-installation.md).

## 2.1 Prerequisites

- **Python** 3.10 or newer
- **pip** and **venv** (shipped with Python)
- Roughly 2 GB free disk space for PyTorch wheels

## 2.2 Install

From a clean checkout of the repository:

Create an environment with `python -m venv .venv`. Activate it in PowerShell
with `.\.venv\Scripts\Activate.ps1`, or in bash with `source .venv/bin/activate`.
Install SATOR with `python -m pip install -e .`.

## 2.3 Configure an API key

Copy `.env.example` to `.env` in the repository root and set `SATOR_API_KEY` to
your own value. The curl commands below use the `SATOR_API_KEY` environment
variable. Set it to the same value in the terminal running curl.

The full environment-variable reference lives in
[§4 Configuration](04-configuration.md).

## 2.4 Start the server

Any of the following work:

- **In an IDE** — press `F5` in VS Code or Cursor and pick *“SATOR: Run Server”*
  (a `.vscode/launch.json` is shipped with the repo).
- **From a terminal:**
  ```bash
  sator-server
  ```
- **As a module:**
  ```bash
  python -m sator_os_engine.server.main
  ```

The server starts on the host/port configured by `SATOR_HTTP_HOST` /
`SATOR_HTTP_PORT` (default `0.0.0.0:8080`, plain HTTP). For HTTPS locally,
see [§11 Local HTTPS setup](11-local-https-setup.md).

Sanity check:

```bash
curl http://localhost:8080/livez
# → {"status":"ok"}
```

## 2.5 Run your first optimization

This request uses two artificial observations to ask for two new candidates
in a one-dimensional minimization problem.

```bash
curl -s \
  -H "x-api-key: ${SATOR_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": { "X": [[0.1],[0.9]], "Y": [[0.5],[0.2]] },
    "search_space": { "parameters": [ { "name": "x1", "type": "float", "min": 0, "max": 1 } ] },
    "objectives": { "o1": { "goal": "min" } },
    "optimization_config": { "acquisition": "qei", "batch_size": 2, "max_evaluations": 10 }
  }' \
  http://localhost:8080/v1/optimize
```

Copy the returned `job_id` into `JOB_ID` in your shell. Poll for the result:

```bash
curl -s -H "x-api-key: ${SATOR_API_KEY}" \
  "http://localhost:8080/v1/jobs/${JOB_ID}/result"
```

When the job is `COMPLETED`, the response contains a list of **predictions**
(next candidate points) plus their expected objective values and variances.

## 2.6 Run a worked example

The tablet and emulsion examples generate their own inputs, display plots and
save their request and result JSON in `examples/responses/`. With the server
running and `SATOR_API_KEY` set in your shell:

```bash
python -m pip install matplotlib
python examples/demo_09_pharma_tablet_pca.py
python examples/demo_10_cosmetic_emulsion.py
```

- `demo_09` drives the full PCA pipeline — `ScaledPCA` encoding, GP in
  PCA space, `qei` acquisition, and SLSQP reconstruction back to the
  ingredient + process space under sum-to-one, bounds, and a
  `MCC/lactose` ratio window.
- `demo_10` drives the non-PCA path on a 10-ingredient cosmetic O/W
  emulsion with sum-to-one, per-variable bounds, and a
  `cetearyl / PEG` ratio window.

See [§13 Examples](13-examples.md) for the full catalogue, the
embedded figures, and an explanation of every stage of the audit
output.

## 2.7 Next steps

- [§5 API reference](05-api-reference.md) — full request and response schemas.
- [§6 Objectives & constraints](06-objectives-and-constraints.md) — goal types beyond `min`/`max`.
- [§13 Examples](13-examples.md) — audit-style walkthroughs with real figures.
- [§3 Installation](03-installation.md) — GPU installs and Docker.
