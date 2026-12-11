---
title: Overview
sidebar_position: 1
slug: /overview
---

# 1. Overview

## 1.1 What is SATOR?

**SATOR** (*Statistical Adaptive Tuning and Optimization Runtime*) is an
open-source engine for designing experiments and optimizing **black-box,
multi-objective problems**. It was built for chemical formulation and material
composition work where each physical experiment costs time and material.

An AI agent can operate SATOR through a host that makes HTTP calls or runs the
Python client. For example, a researcher can ask which coating panels to make
with the available oven time. The agent translates the question into factors,
constraints and a run budget. SATOR computes the run sheet. When the lab
returns measurements, the agent can submit the settings and outcomes and ask
SATOR for the next candidates.

The host chooses the language model and manages its credentials. The caller
can send one design or optimization at a time, or save the study on the
deployment and reopen it after a restart. Design and validation return
immediately over HTTP. Optimization returns a job ID that the client polls
for results. A saved study proposes the next settings, books one candidate
as a pending run, and keeps that booking acknowledgement when a later read
shows the run has been measured. [API and Python client](05-api-reference.md)

## 1.2 Capabilities

### 1.2.1 Optimization
- **Multi-objective Bayesian optimization** via [BoTorch](https://botorch.org/)
  with Gaussian-process surrogates.
- Acquisition functions selectable per request:
  - `qnehvi` — noisy expected hypervolume improvement *(default, multi-objective)*
  - `qehvi` — expected hypervolume improvement
  - `parego` — Chebyshev-scalarized qLogEI *(good for quick compromises)*
  - `qei`, `qpi`, `qucb` — single-objective variants
- Advanced goal types (`target`, `within_range`, thresholds, `explore`, `improve`)
  fall back to a **Sobol-grid + posterior-scoring** path that shapes the score
  according to the goal semantics.

### 1.2.2 Inputs and constraints

- Continuous and integer parameters with bounds, and categorical parameters
  with declared choices. The two-level factorial screen takes two or three
  independent continuous factors. [Design inputs](05-api-reference.md#56-post-v1design)
- **Mixture / ingredient** parameters that must sum to a target
  (e.g. sum-to-one for formulations).
- **Ratio constraints** between any two parameters.
- Optional **PCA** encoding for high-dimensional inputs, with automatic
  reverse-mapping back to the original variables.

### 1.2.3 Diagnostics and visualization
- GP posterior **means** and **variances** returned per candidate.
- Optional **GP maps**: 1-D curves, 2-D surfaces, 3-D volumes, either in
  original input space or in PCA-normalized space.
- Pareto-front indices and points in the response.

### 1.2.4 Operational
- Single-API-key authentication, per-key and per-IP rate limiting, IP
  allow/deny lists, and idempotency keys.
- Async job model with `/v1/jobs/{id}` and `/v1/jobs/{id}/result`.
- Health (`/livez`, `/readyz`) and Prometheus (`/metrics`) endpoints.
- Runs on CPU or NVIDIA GPU, directly or in Docker.

## 1.3 Typical use cases

- **Chemical formulations** — ingredient fractions that must sum to one, with
  physical targets such as viscosity, pH, cost.
- **Materials science** — compositional mixtures plus process parameters.
- **Process tuning** — industrial recipes combining continuous knobs.
- **Hyperparameter search** — any continuous-parameter black-box objective
  with an expensive evaluation cost, including algorithmic-trading strategies.

## 1.4 Architecture at a glance

```
+-------------------+        HTTP/JSON         +----------------------------+
|    Client / SDK   | -----------------------> |  SATOR server              |
|                   | <-----------------------  |  (FastAPI + Uvicorn)      |
+-------------------+      job_id / result      +--------------+-------------+
                                                               |
                                                               v
                                                   +-----------+-----------+
                                                   |   Optimization core   |
                                                   |  (NumPy / PyTorch /   |
                                                   |   BoTorch / GPyTorch) |
                                                   +-----------+-----------+
                                                               |
                                     (optional) GP maps, PCA, SLSQP reconstruction
```

- **Transport:** HTTP only.
- **State:** in-process; job results expire after `SATOR_RESULT_TTL_SEC`.
- **Concurrency:** bounded by `SATOR_CONCURRENCY`; each job has a hard
  timeout (`SATOR_JOB_TIMEOUT_SEC`).
- **Scaling:** horizontally by putting a reverse proxy in front of multiple
  instances. See [§10 Operations](10-operations.md).

## 1.5 Request lifecycle

1. `POST /v1/optimize` → server validates, returns `202 Accepted` with a `job_id`.
2. Job runs asynchronously on a worker coroutine.
3. Poll `GET /v1/jobs/{job_id}`. The job progresses from `QUEUED` to `RUNNING` and ends as `COMPLETED`, `FAILED`, or `CANCELLED`.
4. Retrieve the full result of a completed job at `GET /v1/jobs/{job_id}/result`.

Reconstruction uses the same job flow by default. To receive a reconstructed
candidate directly, call `POST /v1/reconstruct?sync=true`.

## 1.6 Where to go next

- You want to save a study and book a candidate: [§5.9 Saved studies](05-api-reference.md#59-saved-studies).
- You want to see it run: [§2 Quickstart](02-quickstart.md).
- You want to design a real request: [§5 API reference](05-api-reference.md).
- You want to understand the math: [§7 Optimization pipeline](07-optimization-pipeline.md).
