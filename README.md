<h1 align="center">SATOR Engine</h1>
<p align="center">
  Statistical Adaptive Tuning and Optimization Runtime
</p>
<p align="center">
  <a href="https://github.com/Sysnoid/SATOR/actions/workflows/ci.yml">
    <img src="https://github.com/Sysnoid/SATOR/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0.txt">
    <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0">
  </a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

SATOR is an open-source engine for **experimental design and multi-objective
Bayesian optimization**. An AI agent can use SATOR to plan a first batch of
experiments and propose the next settings once measurements arrive.

Connect an AI client through MCP to plan experiments, record observations and
book follow-up runs. A configured SATOR workspace keeps the study between
sessions, so another client can reopen it and see which runs are still pending.
The host can discover the study guide over MCP or at `GET /v1/guide`.
[Connect an AI client](docs/14-mcp-quickstart.md)

For a one-shot design or optimization, supply the factors, bounds, objectives
and available measurements through HTTP or Python. The engine runs locally or
in Docker on CPU or NVIDIA GPU. [API and Python client](docs/05-api-reference.md)

Originally built for **chemical formulations and material compositions**, SATOR
can combine mixture ingredients that must sum to a target with independently
bounded process settings. The same engine supports process tuning and
hyperparameter studies where each evaluation is expensive.

## The SATOR loop

**Planning your first batch?** Send your search space to `POST /v1/design`.
With no observations yet, you can request a space-filling design or screen two
or three independent continuous factors with a two-level factorial. The
[coating-panel example](examples/screening_coating_panels.py) shows a run
sheet with centre replicates and slots reserved for follow-up.

When panels share an oven, use the split-plot design to vary temperature by
oven cycle and compare panel settings within each cycle. The example shows
the booked runs, their order, and a reserved day for follow-up.
[Shared-oven study](examples/split_plot_shared_oven.py)

**Once you have measurements**, send the observed settings and outcomes, search
space and objectives to `POST /v1/optimize`. SATOR fits surrogate models and
proposes the next candidates. The diagram’s dashed **evaluate** step is where
you run the experiments, simulations or backtests. Add the results to your
dataset and submit it again. [API reference](docs/05-api-reference.md)

<p align="center">
  <img src="sator_loop.png" alt="SATOR loop: Model, Acquisition, Evaluate, and Optimal candidates" width="90%">
  <br>
  <em>Each request uses the observations you supply. Evaluate the proposed settings before the next request.</em>
</p>

## What you get

- Multi-objective Bayesian optimization via [BoTorch](https://botorch.org/)
  (`qnehvi`, `qehvi`, `qnoisyehvi`, `parego`) and matching single-objective
  variants (`qei`, `qpi`, `qucb`).
- Advanced **soft** goal types: `target`, `within_range`, `minimize_below`,
  `maximize_above`, `maximize_below`, `minimize_above`, `explore`, `improve`.
- **Hard** threshold goals on the GP posterior: `enforce_above`,
  `enforce_below`, `enforce_within_range` (optional confidence margin);
  see [§6 Objectives](docs/06-objectives-and-constraints.md).
- Sum-to-one and ratio constraints as first-class inputs.
- Optional PCA encoding with automatic SLSQP reconstruction back to
  original variables.
- GP posterior maps (1-D / 2-D / 3-D) for visualization.
- Production essentials: API-key auth, rate limiting, IP allow/deny lists,
  idempotency, health, and Prometheus metrics.

## Run it

From a checkout with a Python virtual environment active, install the package:

```shell
python -m pip install -e .
```

Set `SATOR_API_KEY` in the environment or in a local `.env` file, then run
`sator-server` from the same directory. The default service address is
`http://localhost:8080`. Use `GET /readyz` to check readiness and
`GET /openapi.json` to discover the running server's operations.

Full installation options (CPU, GPU, Docker) are covered in
[§3 Installation](docs/03-installation.md).

## Plan a first experiment

Suppose a lab has seven panel slots and wants to screen coating thickness and
oven temperature. In a second terminal, set `SATOR_API_KEY` to the server's
key for the Python client. An agent can send the same request over HTTP.

```python
import os
from sator_os_engine.client import SatorClient

with SatorClient("http://localhost:8080", os.environ["SATOR_API_KEY"]) as sator:
    sheet = sator.design({
        "intent": "screening",
        "search_space": {"parameters": [
            {"name": "thickness", "type": "float", "min": 40, "max": 120, "unit": "µm"},
            {"name": "temperature", "type": "float", "min": 40, "max": 80, "unit": "°C"},
        ]},
        "n": 7, "centre_replicates": 2, "reserve": 1,
        "measure": "time to touch-dry", "outcome_unit": "min",
    })

print(sheet["status"], len(sheet["run_sheet"]), sheet["manager"]["reserved"])
```

The example prints `ready 6 1`. The plan has four corner runs, two centre panels, and one slot
held for follow-up. For a simulation that fills the sheet and estimates the
effects, run `python examples/screening_coating_panels.py`. For an optimization
request using observations, see the [quickstart](docs/02-quickstart.md).

## Documentation

The [documentation index](docs/README.md) includes reading paths by task.

| § | Topic |
|---|---|
| 1 | [Overview](docs/01-overview.md) |
| 2 | [Quickstart](docs/02-quickstart.md) |
| 3 | [Installation](docs/03-installation.md) *(local + Docker, CPU + GPU)* |
| 4 | [Configuration](docs/04-configuration.md) *(environment-variable reference)* |
| 5 | [API Reference](docs/05-api-reference.md) — also [`openapi.yaml`](docs/openapi.yaml) |
| 6 | [Objectives & Constraints](docs/06-objectives-and-constraints.md) |
| 7 | [Optimization Pipeline](docs/07-optimization-pipeline.md) |
| 8 | [Advanced Tuning](docs/08-advanced-tuning.md) |
| 9 | [Reconstruction](docs/09-reconstruction.md) |
| 10 | [Operations](docs/10-operations.md) |
| 11 | [Local HTTPS Setup](docs/11-local-https-setup.md) |
| 12 | [Troubleshooting](docs/12-troubleshooting.md) |
| 13 | [Examples](docs/13-examples.md) *(audit-style demos with embedded figures)* |

Release notes live in [`CHANGELOG.md`](CHANGELOG.md).

## Stewardship & governance

This project is created and maintained by **Sysnoid Technologies Oy**. We
welcome community pull requests. By contributing, you agree that your
changes are licensed under Apache-2.0, the same license as this repository.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for guidelines and
[`SECURITY.md`](SECURITY.md) for vulnerability reporting. Contributors are
credited in the git history and release notes.

## License

SATOR is licensed under the [Apache License 2.0](LICENSE).
