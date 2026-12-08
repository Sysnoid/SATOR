---
title: SATOR Documentation
sidebar_position: 0
slug: /
---

# SATOR OS Engine — Documentation

SATOR designs experiments and proposes new settings from measured outcomes.
An AI host can call the HTTP API directly or use the Python client. Start with
the quickstart to run a local server, then use the API reference to build a
first design or submit an optimization job.

> **Version:** `0.2.1` &nbsp;·&nbsp; **API:** HTTP/JSON &nbsp;·&nbsp; **License:** Apache-2.0

---

## Table of contents

### Getting started

1. [Overview](01-overview.md) — what SATOR is, core concepts, and architecture at a glance
2. [Quickstart](02-quickstart.md) — install, run, and issue your first request
3. [Installation](03-installation.md) — local and Docker installs, CPU and NVIDIA GPU

### Configuration & API

4. [Configuration](04-configuration.md) — the complete environment-variable reference
5. [API reference](05-api-reference.md) — endpoints, payload shapes, responses
   - [OpenAPI description](openapi.yaml) for client integration. A running server also serves its schema at `GET /openapi.json`.

### Concepts

6. [Objectives & constraints](06-objectives-and-constraints.md) — goal types, thresholds, ranges, sum and ratio constraints
7. [Optimization pipeline](07-optimization-pipeline.md) — end-to-end flow: preprocessing → GP → acquisition → feasibility → maps → reconstruction
8. [Advanced tuning](08-advanced-tuning.md) — GP kernels, noise, acquisition tuning, Monte-Carlo sampling
9. [Reconstruction](09-reconstruction.md) — SLSQP inverse mapping from PCA to the original variables

### Running in production

10. [Operations](10-operations.md) — TLS, reverse proxy, health endpoints, metrics, job runtime
11. [Local HTTPS setup](11-local-https-setup.md) — generating trusted dev certificates with `mkcert`
12. [Troubleshooting](12-troubleshooting.md) — known limitations and common errors

### Examples
13. [Examples](13-examples.md) — illustrated formulation demos, first-batch designs, and materials workflows with locally supplied inputs

---

## Reading paths

| If you want to… | Start at |
|---|---|
| Understand what SATOR does | [01 Overview](01-overview.md) |
| Try it as fast as possible | [02 Quickstart](02-quickstart.md) |
| See runnable end-to-end demos | [13 Examples](13-examples.md) |
| Install with GPU support | [03 Installation](03-installation.md) § GPU |
| Design an optimization request | [05 API reference](05-api-reference.md) + [06 Objectives & constraints](06-objectives-and-constraints.md) |
| Tune solver performance | [08 Advanced tuning](08-advanced-tuning.md) |
| Deploy behind a reverse proxy | [10 Operations](10-operations.md) |
| Diagnose an error | [12 Troubleshooting](12-troubleshooting.md) |

## Conventions used in these docs

- `code` is a literal (filename, environment variable, CLI token, JSON key).
- **Bold** marks an important term the first time it appears.
- JSON examples use the same field names as the API; unspecified fields fall back to defaults.
- All HTTP examples assume a base URL of `http://localhost:8080` (or `https://localhost:8443` when TLS is enabled) and an API key passed via the `x-api-key` header.

## Support

- Release notes live in [`CHANGELOG.md`](../CHANGELOG.md).
- Contribution guidelines live in [`CONTRIBUTING.md`](../CONTRIBUTING.md).
- Security reporting instructions are in [`SECURITY.md`](../SECURITY.md).
