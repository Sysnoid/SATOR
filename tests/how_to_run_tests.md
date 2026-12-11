# How to run tests

## Prerequisites

Create and activate the environment in the [installation guide](../docs/03-installation.md).
Install the contributor dependencies, including the MCP client used by the adapter tests, with `python -m pip install -e ".[dev,mcp]"`.
This includes Matplotlib for the examples exercised by the tests.

## Run the default suite
- No server required. Unit and integration tests in this repo use an in-process TestClient.
- Terminal:
  - `pytest -q`
- The default run excludes tests marked `slow`. Use `pytest -q -m slow` for
  those tests alone or `pytest -q -o addopts=""` to include them in the full run.
- VS Code / Cursor:
  - Run Task → "SATOR: Run Tests"

## Run a subset
- Unit tests only (fast, no external services required):
  - `pytest -q tests/unit`
- Single file:
  - `pytest tests/integration/test_health_and_auth.py -q`
- Single test node:
  - `pytest tests/unit/test_constraints_enforcement.py::test_sum_constraint_enforced_in_candidates -q`

## Useful options
- `-q` quieter output
- `-k expr` filter by test name substring, e.g. `-k optimize`
- `-x` stop after first failure

## Environment
- None required for this test suite. Unit and integration tests run in-process; no server, ports, or TLS setup needed.
