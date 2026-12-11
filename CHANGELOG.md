# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

- Mixed objective and feasibility GPs honor `parameter_scaling` for numeric settings such as residence time. Categorical settings keep their level codes. A positive numeric span below `1e-6` keeps that span, on mixed and continuous models, so a change of unit does not change the scaled inputs.
- Standardization maps a constant numeric input to zero even when averaging identical decimal values introduces roundoff.
- Saved observations retain the supplied ISO-8601 timestamp and sort by UTC instant, including submicrosecond differences, on Python 3.10 and later.
- On a finite grid, the optimizer ranks unused settings with the supported single-objective acquisition and accounts for earlier picks in the batch. Equal scores retain grid order.
- Throughput auto-selection uses a noisy acquisition for pooled repeat measurements, supplied observation variance or failed rows. The grid scorer and occupancy diagnostics use the same acquisition name.
- A deployment can save a screening study, record observations, and book one stored proposal candidate as a pending run. After that run is measured, a current proposal read says the candidate is not pending, while retrying the original booking key still returns the acknowledgement that said it was pending. The stored schema version is 8, and an older supported bundle still imports.
- A follow-up that is physically infeasible reports that reason and its violations, including when the same point is already occupied. A legal occupied setting still reports that it is occupied. Neither refusal writes a proposal or changes the pending queue.
- Space-filling designs report an unreachable mixture total before sampling. Invalid sum indices and numeric overflow return HTTP 422 with a readable reason.
- A local MCP client can read the same study guide over stdio and at `GET /v1/guide`. The guide and the tool list show a measured-outcome objective with `maximize` or `minimize`, an offset timestamp, `unspecified` for an unnamed unit, and a receipt time when the lab supplied no clock. Before a reading is written, the same text tells the host to reconcile the study, plan, run identity and actual settings. A reading whose settings match no pending row is not assigned to the first pending run, and the host does not create another study to make the sheet match. It asks which run was executed. An identified run may keep a different actual dose, and the planned settings stay the plan.

- Partitioned hypervolume scores improvement against observations that satisfy the requested outcome limits. An observation on the threshold remains eligible.

- A returned recipe has to meet the declared active-ingredient count and minimum dose, and a fully listed grid uses the same rule. When both legal one-ingredient settings are already measured, the result is exhaustion and no new recipe. A search that never lists the grid stays inconclusive.
- Cardinality and minimum dose apply only inside the declared ingredient group. A legal process setting outside that group keeps its value. An explained row reports the same violation and is not rewritten.
- When a PCA projection crosses a continuous factor bound and the training center is inside the search box, SATOR now moves the candidate toward that center to recover a bounded recipe within the trust distance.
- Set `dataset.fresh_setting` to `true` to exclude measured recipes from new recommendations. On small discrete grids the optimizer can suggest an unused feasible setting with its model prediction, or report that all settings have been tried.
- Numeric resolution is measured from each factor’s minimum. Acquisition search enforces mixture totals as equalities alongside ratio limits.
- The coating-line example evaluates a proposed web speed against a dry-loading band. The cascaded-tanks example can compare pump schedules from matched starting conditions and report which constraint determined the decision.
- Mixture proposals using ILR coordinates now restore each group's requested total before projecting the ingredients onto their physical bounds.
- The OpenAPI description covers experimental design, dataset validation, and explanation. The getting-started guides show a complete first screening request and how to retrieve a finished job.
- The installed Python package can forecast concrete strength and cement heat from a caller's local records. The forecast keeps its original value and training identity when a later measurement is attached for scoring.
- **Schedule decision:** `python -m examples.process_cascaded_tanks.decide` ranks a saved simulated pump campaign by the sensor ceiling, then tracking RMSE, then mean voltage inside a 0.01 V tie. The command does not call SATOR.
- **Materials decisions:** five examples score a held-out drying stop, a xanthan flow curve, an epoxy time to 50% conversion, seven-day cement heat, and 28-day concrete strength. Commands are in `examples/how_to_run_examples.md`. Downloaded measurements and generated plots stay in the ignored `data/` and `outputs/` directories.
- **Decision time:** cement heat uses the last calorimetry sample at or before 8 h, and concrete strength reports a day-7 forecast separately from a retrospective reconstruction that may use later breaks.
- **Cascaded tanks:** `python -m examples.process_cascaded_tanks.replay` free-runs a linear baseline and a two-tank balance on the authors' withheld pump input and scores them in sensor volts. Simulated pump schedules, robustness scenarios, and the level-limit sensitivity stay in that example and are not the measured test record.
- **Shared oven:** `POST /v1/design` accepts `intent: "split_plot"` and returns a seeded day, cycle, and panel sheet for one hard-to-change factor. Run `python examples/split_plot_shared_oven.py` for the simulated study, or `python examples/split_plot_oats_check.py path/to/oats.csv` to check the arithmetic on a local export. A screening treatment list with no cycles no longer supports an actionable contrast, and the curvature standard error uses the physical centre.
- **Screening checks:** a forbidden or out-of-ratio setting is judged on the final physical row, including held factors, and is not returned as an executable run. Curvature follow-ups use the same checks. A snapped centre is scored at its physical coded position, so a linear response does not pick up curvature from rounding. `practical_margin` applies to the low-to-high effect, twice the ±1 coefficient.
- **Screening design:** `POST /v1/design` accepts `intent: "screening"` and returns a two-level factorial run sheet for two or three independent continuous factors, including centre repeats, a seeded run order, and any slots left open. The default request is unchanged and still returns a Sobol design. A sum, cardinality, collapsed resolution, or infeasible corner is reported instead of being projected into the factorial. Factor ranges, forbidden corners, reference formulations, hard-to-change factors, and the endpoint are echoed with source, unit, and equipment scope. `practical_margin` is stored with the plan and is required before a contrast is called actionable.
- **Lab checks:** `n_replicates` repeats each new recipe in the batch, and `repeat_best` adds one well that remakes the best recipe so far. `POST /v1/validate` reports duplicates, out-of-bounds rows, sums off target, missing values, and collinear columns. `sator_os_engine.client.SatorClient` submits a job and polls for the result, with optional pandas helpers.
- **Lab sheet:** `route: "auto"` chooses a standard GP, MAP-SAAS, or a trust region from the number of rows and inputs and returns the reason. `batch_mass` adds a gram sheet for the batch. A parameter `resolution` rounds that ingredient to a weighable step, and the largest ingredient in each sum group absorbs the remainder so the sum stays exact.
- **Surrogates:** `model: "saas_map"` fits a MAP sparse GP and `model: "saas"` fits the fully Bayesian SAAS prior with NUTS. `model: "kpls"` uses a Matern kernel on partial-least-squares scores while the search stays in the original variables. `route: "trust_region"` replays a TuRBO box from the ordered dataset and searches inside it. `model: "gp"` and `route: "direct"` stay the defaults.
- **Explainability:** each prediction includes `explanation` with the predicted mean ± standard deviation, the distance to the nearest tested recipe, and a short reason for the proposal. `diagnostics.sensitivities` ranks inputs by inverse GP lengthscale. `POST /v1/explain` scores recipes the caller already has, without proposing a new batch.
- **Verification follow-up (v4):** explanations omit non-finite training rows and job results replace NaN with null, so a missing measurement no longer makes the result unreadable. PCA no longer rewrites every candidate onto the subspace; the score box is a soft acquisition constraint and only a recipe past `pca_trust` is pulled toward its own PCA projection. Two-objective batches default to sequential selection. Constrained three-objective batches use cached qLogNEHVI and the smaller restart budget. `POST /v1/explain` is a worker job and returns the supplied recipe with `supplied_feasible` and `violations`.
- **Verification follow-up (v3):** multi-objective PCA no longer crashes when BoTorch asks for a subset of outputs. Constrained batches are optimized one point at a time, and a candidate whose posterior mean violates a threshold is replaced. PCA search keeps normalized scores inside the training box (widened by `pca_margin`) and reports `off_subspace_residual`, shrinking any candidate that leaves the subspace farther than the training data. A declared ratio keeps its denominator at least 1e-4 unless `min_denominator` is set. `/v1/reconstruct` accepts `x_reference` and otherwise returns a feasible recipe near the scaled-PCA inverse, which need not be the optimizer's candidate.
- **Verification follow-up:** PCA acquisition searches in the original variables and evaluates the GP on the encoding of that point, so `encoded` matches `encoded_actual`. `pca_margin` now defaults to 0. `/v1/reconstruct` uses the scaled-PCA inverse when scaler fields are present, and its default tolerance is 1e-3. GP min-max normalization uses the data envelope widened by 10% of the search box. Three-objective batches use qLogNEHVI with caching instead of forced sequential EHVI. Identical PCA rows are a 422. Ratio constraints accept an optional `min_denominator`. Validation errors no longer echo the request body.
- **Lab mode:** `acquisition: "auto"` selects qLogNEI / qLogNEHVI when `mode` is `lab`, and qLogEI / qLogEHVI in `throughput` unless the data carries known noise. `dataset.Yvar` and replicate rows train a fixed-noise GP. `dataset.failed` trains a feasibility model used as an acquisition constraint. Objectives accept `outcome_constraint: {lower, upper}`. `POST /v1/design` returns a Sobol design projected onto sums, ratios, and an optional cardinality limit. `ingredient_rules` applies that cardinality during optimization. `mixture_transform: "ilr"` fits sum groups in isometric log-ratio coordinates. Small categorical spaces use a mixed GP.
- **Correctness:** one sign convention for `max` / `maximize` / `min` / `minimize`
  and the threshold spellings. Threshold goals (`minimize_below`,
  `maximize_above`, `maximize_below`, `minimize_above`) are BoTorch outcome
  constraints, so a threshold weight can no longer flip the feasible side.
  Unknown goals and acquisitions return 422.
- **Requests:** `X`/`Y` shape, bounds, non-finite columns, `batch_size` ≤ 16,
  and `pca_dimension` are validated. `num_restarts`, `raw_samples`, `ref_point`,
  and `sequential` are read from `advanced` / `acquisition_params`. The
  hypervolume reference point scales with each objective. Omitted seeds are
  random and echoed in `diagnostics.seed`.
- **Search space:** `int` values are rounded and `categorical` values snap to a
  declared level. `dataset.pending_X` is passed through as pending experiments.
- **PCA:** reconstruction uses the original column order and every sum group,
  projects onto the feasible set, and reports `success` only when the recipe
  is feasible and on the latent target. Degenerate components are dropped
  (`k_effective`). `pca_dimension: "auto"` selects the latent size. Predictions are scored at the encoding of the returned recipe.
- **Runtime:** optimize and reconstruct jobs run in a child process. A timeout
  terminates that process, and the result queue is drained while the child
  is alive so large results cannot deadlock the worker.
- **Fix:** soft advanced-goal scoring (`target`, `within_range`, thresholds,
  `improve`) now converts GP posterior means from the engine's signed training
  frame back to original `Y` units before comparing to user `target_value` /
  ranges. Previously `run_optimization` fit on `Y * sign` but scored against
  unsigned targets, so `goal=target` collapsed toward minimizing `|Y|` instead
  of approaching `T`. Hard `enforce_*` masking was already correct. Regression
  tests in `tests/unit/test_target_goal_engine_signs.py`.
- **Objectives:** per-objective `target_tolerance`, `target_variance_penalty`,
  and `weight` on `goal: target` (fallback to the global optimization_config
  knobs). Multi-target soft scores are a weighted sum — document that color
  matching often prefers a single `min` on ΔE instead.

## [0.2.1] - 2026-04-23

- **Objectives:** hard-constraint goal family `enforce_above`, `enforce_below`,
  and `enforce_within_range` — GP-posterior feasibility mask during candidate
  selection, per-prediction `enforced_goals_satisfied` / `enforced_violations`,
  and `diagnostics.enforcement`; optional `enforcement_uncertainty_margin` in
  `OptimizationConfig` for LCB/UCB-style enforcement.
- **Docs:** `docs/06-objectives-and-constraints.md` and `docs/13-examples.md`
  updated; demo figures refreshed for Himmelblau, ZDT1, and EV electrolyte
  (`enforce_above` + PCA).
- **Examples:** `demo_03` z-axis / contour fix; `demo_04` denser training;
  `demo_08` uses `enforce_above` for the stability floor and the PCA path.
- **Tests:** `tests/unit/test_enforced_goals.py`.

## [0.2.0] - 2026-04-22
- **Transport:** removed the NATS transport and `nats-py` dependency — SATOR
  now exposes the HTTP API exclusively. Related settings (`SATOR_ENABLE_NATS`,
  `SATOR_NATS_URL`), the `sator-nats` console script, and the corresponding
  VS Code launch configuration have been dropped.
- **Packaging:** full `pyproject.toml` dependencies and `pip install -e ".[dev]"`; `requirements*.txt` kept in sync.
- **Docker:** `Dockerfile` (CPU), `Dockerfile.cuda` (NVIDIA), `docker-compose.yml` (CPU default, GPU via `--profile gpu`); see `docs/03-installation.md`.
- **Server:** single API key (`SATOR_API_KEY`); health endpoints `/livez`, `/readyz`; Prometheus `/metrics`.
- **Acquisition dispatch:** per-name dispatch to BoTorch classes
  (`qnehvi`, `qehvi`, `qnoisyehvi`, `parego`, `qei`, `qpi`, `qucb`) for
  multi-objective `min`/`max`; Sobol + posterior scoring for advanced goals.
- **Refactor:** modular optimizer (`preprocess.py`, `gp.py`, `acquisition.py`, `maps.py`, `utils.py`).
- **Failure semantics:** fallbacks removed — failures are explicit and surfaced via job errors.
- **PCA workflow:** automatic encoded dataset return; predictions include encoded and reconstructed values (with optional `by_name` map when ingredient and parameter names are supplied).
- **GP maps:** correct PCA-space surface generation for PCA(2); plotted via examples.
- **Constraints:** sum-to-one (ingredients) and ratio constraints enforced in acquisition and reconstruction.
- **Objectives:** threshold/range goals (`minimize_below`, `maximize_above`, `maximize_below`, `minimize_above`, `within_range`), plus `target`, `explore`/`probe`, `improve`.
- **Examples:** a curated demo set under `examples/` — single-objective (Rosenbrock), advanced goals (`target` on Ackley, `within_range` on Himmelblau), multi-objective Pareto (ZDT1), and realistic chemical formulations (3-ingredient mixture, ratio constraints, paint blend, EV electrolyte). Plus the original HTTP Branin and Chemical PCA demos. Outputs saved under `examples/responses/`.
- **Docs:** YAML frontmatter (`title`, `sidebar_position`, `slug`) added to every docset file for static-site ingestion.
- **Docs:** complete restructure into a numbered, indexed docset under `docs/` — overview, quickstart, installation, configuration, API reference, objectives, pipeline, advanced tuning, reconstruction, operations, local HTTPS, troubleshooting.

## [0.1.0]
- Initial open-source codebase scaffolding
- HTTP server with health endpoints
- Single API key auth (`SATOR_API_KEY`)
- Basic optimization and reconstruction scaffolding

