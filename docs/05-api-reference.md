---
title: API Reference
sidebar_position: 5
slug: /api-reference
---

# 5. API Reference

The [OpenAPI 3.1 specification](openapi.yaml) describes SATOR's HTTP operations,
request fields and response shapes. A running server also exposes its registered
routes and request models at `GET /openapi.json`.

---

## 5.1 Base URL and headers

| | |
|---|---|
| **Base URL (HTTP)**  | `http://localhost:8080` |
| **Base URL (HTTPS)** | `https://localhost:8443` |
| **Auth header**      | `x-api-key: <SATOR_API_KEY>` |
| **Content type**     | `application/json` |
| **Job submission retries** | Optional `Idempotency-Key` on optimize, explain and reconstruct. Use a distinct key for each new submission. |

Every `/v1` operation requires the configured API key. Send it in `x-api-key`
or use `Authorization: Bearer <SATOR_API_KEY>`. Health probes and metrics are public.

## 5.2 Endpoint map

| Method | Path | Purpose |
|---|---|---|
| `GET`  | `/livez`                         | Liveness probe, always returns `{"status":"ok"}` |
| `GET`  | `/readyz`                        | Readiness probe |
| `GET`  | `/metrics`                       | Prometheus metrics *(if `SATOR_ENABLE_METRICS=true`)* |
| `POST` | `/v1/design`                     | Plan a first batch with a space-filling, screening or split-plot design *(sync)* |
| `POST` | `/v1/optimize`                   | Submit an optimization job *(async)* |
| `POST` | `/v1/explain`                    | Score supplied recipes and explain them *(async)* |
| `POST` | `/v1/validate`                   | Check a dataset for duplicates, bounds, sums, missing values, and collinear columns |
| `POST` | `/v1/reconstruct`                | Submit a reconstruction job, or return the result directly with `?sync=true` |
| `GET`  | `/v1/jobs/{job_id}`              | Job status |
| `GET`  | `/v1/jobs/{job_id}/result`       | Final job result when `COMPLETED`, otherwise the current status and error |
| `POST`/`GET` | `/v1/projects/...`         | Save a study, propose a follow-up, book a candidate, measure it, export and import. [§5.9](#59-saved-studies) |

Optimization, explanation and asynchronous reconstruction return `202 Accepted`
with a `job_id`. Poll that job for its result. Reusing an existing submission
key for the same API key returns the original job ID, even across job types.

---

## 5.3 `POST /v1/optimize`

Submit an optimization request.

### 5.3.1 Request body

```jsonc
{
  "dataset":          { /* see 5.3.2 */ },
  "search_space":     { /* see 5.3.3 */ },
  "objectives":       { /* see 5.3.4 */ },
  "optimization_config": { /* see 5.3.5 */ }
}
```

#### 5.3.2 `dataset`

| Field | Type | Description |
|---|---|---|
| `X` | `number[][]` | Prior input points, one row per observation. Categorical columns may be choice labels. |
| `Y` | `number[][]` | Prior objective values. Column order must match `objectives`. Non-finite entries are dropped per objective. |
| `pending_X` | `number[][]` | Recipes already running but not yet measured. Also accepted as `X_pending`. They condition the acquisition, and a snapped recommendation that lands on one of them is not returned as a new setting. |
| `planned_X` | `number[][]` | Occupied recipes the study asked to run again. A row that breaks a bound, sum, or ratio is omitted. `n_replicates` and `repeat_best` do not name this replicate. |
| `fresh_setting` | `boolean` | Set to `true` to request an untried recipe even when there are no pending runs. A fully enumerated grid with no remaining recipes reports `exhausted`. |
| `Yvar` | `number[][]` | Known outcome variance, same shape as `Y`. Selects a fixed-noise GP. |
| `failed` | `bool[]` | One flag per row. Failures train a feasibility model and down-weight infeasible proposals. |

`X` and `Y` are required, must have the same number of rows (at least one), and
`Y` must have one column per objective. A column that is entirely NaN or inf is
rejected. `batch_size` above 16, an unknown goal or acquisition, or a
`pca_dimension` outside `1 .. min(n-1, d)` returns 422. Unknown
`optimization_config` keys are rejected.

#### 5.3.3 `search_space`

```jsonc
{
  "parameters": [
    { "name": "x1", "type": "float", "min": 0.0, "max": 1.0 },
    { "name": "x2", "type": "int",   "min": 1,   "max": 10  },
    { "name": "x3", "type": "categorical", "choices": ["A", "B"] }
  ]
}
```

| `type`         | Required fields         |
|---------------|--------------------------|
| `float`       | `min`, `max`             |
| `int`         | `min`, `max`             |
| `categorical` | `choices` *(strings or numbers)* |

#### 5.3.4 `objectives`

A map of objective name → configuration. Order of iteration is preserved and
must match the column order of `dataset.Y`.

```jsonc
{
  "viscosity": { "goal": "target", "target_value": 1200.0 },
  "cost":      { "goal": "min" }
}
```

Supported `goal` values and their extra fields are detailed in
[§6 Objectives & constraints](06-objectives-and-constraints.md).

#### 5.3.5 `optimization_config`

| Field | Type | Default | Notes |
|---|---|---|---|
| `acquisition` | string | `qnehvi` | `qnehvi`, `qehvi`, `qnoisyehvi`, `qlognei`, `parego`, `qei`, `qpi`, `qucb`, `sobol`, or `auto`. `auto` with `mode: lab` uses qLogNEI / qLogNEHVI. |
| `mode` | `lab` \| `throughput` | `lab` | `lab` treats `acquisition: auto` as noisy. `throughput` keeps qLogEI / qLogEHVI unless `Yvar`, a collapsed measured repeat, or failures are present. Pending and planned copies are not measured repeats. A listed grid scores with that same acquisition. |
| `model` | `gp` \| `saas_map` \| `saas` \| `kpls` | `gp` | Surrogate on the original inputs. `saas_map` is MAP-SAAS. `saas` is fully Bayesian SAAS (NUTS; `gp_config.warmup_steps` 256, `num_samples` 128, `thinning` 16). `kpls` is a Matern kernel on PLS scores, rank `gp_config.kpls_rank` (default 4). |
| `route` | `direct` \| `trust_region` \| `auto` | `direct` | `trust_region` searches a TuRBO box replayed from the ordered dataset. `auto` chooses the model and the route from the number of rows and inputs and returns the reason in `diagnostics.advisor`. |
| `batch_mass` | float | — | When set, the response includes `batch_sheet` with grams per well for this total mass. |
| `batch_unit` | string | `g` | Unit label on the batch sheet. |
| `n_replicates` | int 1–8 | `1` | List each new recipe this many times. The control well is not repeated. |
| `repeat_best` | bool | `false` | Add one well that repeats the best recipe observed so far, for a drift check. |
| `batch_size` | int 1–16 | `4` | Number of new recipes per request. Replicates and the control well are extra. |
| `max_evaluations` | int ≥ 1 | `100` | Accepted for compatibility. The acquisition loop uses `advanced.acq_maxiter` (default 200). |
| `seed` | int | — | RNG seed. Omitted seeds are drawn at random and returned in `diagnostics.seed`. |
| `use_pca` | bool | `false` | Fit PCA on `X` for modeling and/or visualization. |
| `pca_dimension` | int or `"auto"` | — | Required when `use_pca=true`. `1 <= k <= min(n-1, d)`, or `"auto"` for 95% variance capped at 10. |
| `pca_margin` | float | `0` | Kept for compatibility. PCA acquisition searches in the original variables, so the latent margin is not the search box. |
| `parameter_scaling` | `none` \| `standardize` \| `minmax` | `minmax` | GP input scaling. Default min–max pads the observed range by 10% of the search span at each end and clips it to the search bounds. Mixed objective and feasibility models scale numeric parameters and retain categorical level codes. |
| `value_normalization` | `none` \| `standardize` \| `minmax` | `standardize` | Outcome transform inside the GP. |
| `target_tolerance` | float | — | Tolerance band around target-attainment goals. |
| `target_variance_penalty` | float | — | Variance weighting for `goal="target"`. |
| `sum_constraints` | array | — | `[{"indices":[0,1],"target_sum":1.0}, ...]` |
| `ratio_constraints` | array | — | `[{"i":0,"j":1,"min_ratio":0.5,"max_ratio":2.0}, ...]`. A declared ratio keeps the denominator at least `1e-4` unless `min_denominator` is set. |
| `ingredient_rules` | object | — | `{"max_nonzero": 4, "min_dose": 0.02}` inside each declared ingredient group. A factor outside the group keeps its own bounds. The returned recipe, a fully listed grid, and an explained row use the same count and dose. A listed grid with nothing free is exhausted and contains no new recipe. An explained row that breaks the rule is returned with the violation and is not rewritten. |
| `mixture_transform` | `none` \| `ilr` | `none` | ILR coordinates for sum groups. The inverse is scaled onto the declared sum before projection. Not combined with PCA or categoricals. |
| `return_maps` | bool | `false` | Return GP posterior maps in the response. |
| `map_space` | `input` \| `pca` | `input` | Coordinate system for returned maps. |
| `map_resolution` | array of integers | — | Grid resolution for each map axis, e.g. `[50]`, `[50, 50]`, or `[32, 32, 32]`. |
| `gp_config` | object | — | GP hyperparameter hints, see [§8.1](08-advanced-tuning.md#81-gaussian-process). |
| `acquisition_params` | object | — | Acquisition knobs, see [§8.2](08-advanced-tuning.md#82-acquisition). |
| `advanced` | object | — | Escape hatch for experimental settings, see [§8](08-advanced-tuning.md). |

#### 5.3.6 Acquisition functions

| Name            | Family                   | Best for |
|-----------------|--------------------------|----------|
| `qnehvi`        | qLogExpectedHypervolumeImprovement | **Default** for multi-objective; tolerant of noise |
| `qehvi`         | qExpectedHypervolumeImprovement    | Faster multi-objective when noise is low |
| `qnoisyehvi`    | qNoisyExpectedHypervolumeImprovement | Multi-objective with explicit noise modeling |
| `parego`        | qLogEI on a Chebyshev-scalarized objective | Quick multi-objective compromises |
| `qei`           | qLogExpectedImprovement   | Single-objective, well-behaved noise |
| `qpi`           | qProbabilityOfImprovement | Single-objective, risk-averse |
| `qucb`          | qUpperConfidenceBound     | Single-objective, exploration-heavy |
| `sobol`         | Sobol grid + posterior scoring | Score a space-filling grid using the fitted model |

See the [objectives and constraints guide](06-objectives-and-constraints.md) for target, range, and threshold goals. An `outcome_constraint` on a `min` or `max` objective also filters the historical front used by partitioned hypervolume. A job result still returns `predictions` for the new candidate; the stored observations are not rewritten.

#### 5.3.7 Example request

```json
{
  "dataset": {
    "X": [[0.1, 0.2], [0.7, -0.1]],
    "Y": [[1.2, 0.5], [0.7, 0.9]]
  },
  "search_space": {
    "parameters": [
      { "name": "x1", "type": "float", "min": 0.0, "max": 1.0  },
      { "name": "x2", "type": "float", "min": -1.0, "max": 1.0 }
    ]
  },
  "objectives": {
    "o1": { "goal": "min" },
    "o2": { "goal": "target", "target_value": 0.8 }
  },
  "optimization_config": {
    "acquisition": "qnehvi",
    "batch_size": 4,
    "max_evaluations": 50,
    "seed": 42,
    "parameter_scaling": "standardize",
    "value_normalization": "standardize",
    "return_maps": true,
    "map_space": "input",
    "map_resolution": [60, 60]
  }
}
```

### 5.3.8 Responses

#### 202 Accepted

```json
{ "job_id": "job_abc123456789", "status": "QUEUED" }
```

#### 200 OK — job result

```jsonc
{
  "predictions": [
    {
      "candidate":     { "x1": 0.33, "x2": -0.1 },
      "objectives":    [0.91, 0.42],
      "variances":     [0.12, 0.05],
      "explanation": {
        "objectives": [{"name": "o1", "mean": 0.91, "sd": 0.35, "best_tested": 0.40, "better_than_best": false}],
        "nearest_tested": {"index": 2, "distance": 0.18, "objectives": [0.40, 0.50]},
        "role": "explore",
        "sensitive_parameters": ["x1", "x2"],
        "summary": "Predicted o1 0.91 ± 0.3466, short of the best tested 0.4. The nearest tested recipe is 0.18 search-box lengths away."
      },
      "encoded":       [0.47, 0.62],            // only when use_pca=true
      "reconstructed": {                        // only when PCA + reconstruction applies
        "ingredients": [0.6, 0.4],
        "parameters":  [0.2],
        "combined":    [0.6, 0.4, 0.2],
        "by_name":     { "water": 0.6, "oil": 0.4, "temp": 0.2 }
      }
    }
  ],
  "pareto": { "indices": [0], "points": [[0.91, 0.42]] },
  "encoding_info": null,
  "diagnostics":   { "device": "cpu" },
  "gp_maps": {
    "space": "input",
    "dimension": 2,
    "grid": { "axes": [[0.0, 0.02, /* … */ 1.0], [-1.0, /* … */ 1.0]], "resolution": [60, 60] },
    "maps": {
      "means":     { "o1": [[/* … */]], "o2": [[/* … */]] },
      "variances": { "o1": [[/* … */]], "o2": [[/* … */]] }
    }
  }
}
```

Each prediction has `replicate` (starting at 1). `control: true` marks the well that repeats the best tested recipe when `repeat_best` is set. `pareto.indices` point at replicate 1, so copies of the same recipe are not listed again. `explanation` is attached to every prediction. `mean` and `sd` are in the units of `Y`. `nearest_tested.distance` is the Euclidean distance in the unit search box, with a categorical mismatch counting as 1. `index` points at the rows the GP was fit on, after replicate rows have been averaged. `role` is `exploit` when one objective improves on the best tested value and the recipe is close to existing data, `tradeoff` for a multi-objective recipe near that data, and `explore` otherwise. `diagnostics.sensitivities` ranks parameters by inverse lengthscale, mapped back to the original columns when the GP was trained in PCA or ILR coordinates.

---

## 5.4 `POST /v1/reconstruct`

Given a point in PCA-encoded space (plus enough PCA metadata), return a
feasible point in the original variable space that satisfies sum and ratio
constraints. Powered by SLSQP.

### 5.4.1 Request body

```jsonc
{
  "coordinates":       [0.5, 0.7],
  "pca_info": {
    "pc_mins":    [0.0, 0.0],
    "pc_maxs":    [1.0, 1.0],
    "components": [[1, 0, 0], [0, 1, 0]],
    "mean":       [0, 0, 0]
  },
  "bounds": {
    "ingredients": [[0, 1], [0, 1]],
    "parameters":  [[0, 1]]
  },
  "n_ingredients":      2,
  "sum_target":         1.0,
  "ratio_constraints":  [{ "i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0 }],
  "target_precision":   1e-7,
  "ingredient_names":   ["water", "oil"],
  "parameter_names":    ["temperature"]
}
```

| Field | Description |
|---|---|
| `coordinates` | Point in PCA space, either normalized `[0,1]^D` or raw (controlled by `pca_info`). |
| `pca_info` | PCA components, mean, and per-component min/max for denormalization. |
| `bounds.ingredients` | Per-ingredient `[min, max]` pairs. |
| `bounds.parameters` | Per-parameter `[min, max]` pairs for the non-ingredient variables. |
| `n_ingredients` | Number of ingredient columns at the front of the combined vector. |
| `sum_target` | Target sum for the ingredient columns (default `1.0`). |
| `ratio_constraints` | Pairwise ratio bounds on `x_i / x_j`. |
| `target_precision` | SLSQP convergence tolerance. Default `1e-3`. |
| `x_reference` | Optional recipe, in original column order, used as the point the reconstruction stays close to. When it is omitted, that point is the scaled-PCA inverse. The endpoint returns a feasible recipe near that point, which is one of many recipes with the same latent coordinate. Pass the inline candidate here to reproduce it. |
| `ingredient_names` / `parameter_names` | Optional; when supplied, the response includes `reconstructed_formulation.by_name`. |

### 5.4.2 Responses

#### 202 Accepted

```json
{ "job_id": "job_abc123", "status": "QUEUED" }
```

#### 200 OK — reconstruction result

The asynchronous job returns this payload from its result endpoint.
To receive it directly, send the same body to `POST /v1/reconstruct?sync=true`.

```json
{
  "success": true,
  "reconstructed_formulation": {
    "ingredients": [0.6, 0.4],
    "parameters":  [0.2],
    "combined":    [0.6, 0.4, 0.2],
    "by_name":     { "water": 0.6, "oil": 0.4, "temperature": 0.2 }
  },
  "reconstruction_metrics": {
    "final_error": 1e-7,
    "iterations":  6,
    "method":      "SLSQP_Constrained"
  }
}
```

`by_name` is included only when `ingredient_names` and `parameter_names` are
supplied in the request.

---

## 5.5 Job polling

### 5.5.1 `GET /v1/jobs/{job_id}`

```json
{ "job_id": "job_abc123", "status": "RUNNING" }
```

`status` is one of `QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, or `CANCELLED`.

### 5.5.2 `GET /v1/jobs/{job_id}/result`

Returns the result payload once the job completes. For queued, running, failed
or cancelled jobs, it returns the status and an `error` field that can be null.
For example:

```json
{ "status": "FAILED", "error": "human-readable reason" }
```

Results are retained for `SATOR_RESULT_TTL_SEC` seconds after completion.

### 5.5.3 `POST /v1/validate`

Synchronous check before a job. The body is `dataset`, `search_space`, and optional `sum_constraints`. The response is `{ "ok": true, "issues": [] }` or `ok: false` with issues coded `nan`, `duplicate`, `out_of_bounds`, `sum`, `constant`, `collinear`, or `shape`.

```python
from sator_os_engine.client import SatorClient, dataset_from_frame, predictions_frame

with SatorClient("http://localhost:8080", api_key) as sator:
    check = sator.validate({"dataset": dataset, "search_space": space})
    result = sator.suggest(payload)
frame = predictions_frame(result)
```

`suggest` posts `/v1/optimize` and polls `/v1/jobs/{id}` until the job completes. `dataset_from_frame` and `predictions_frame` need pandas.

---

## 5.6 `POST /v1/design`

Synchronous design before any observations exist. Choose the intent that matches
the way experiments can be run.

`intent` defaults to `space_filling`. That request is the existing Sobol plan: `search_space`, `n`, an optional `seed`, and optional `sum_constraints`, `ratio_constraints`, `max_nonzero`, and `min_dose`. The response is `candidates`, `X`, and `diagnostics`.

For a sum over numeric factors, supply integer factor indices and a finite numeric target in the same units as the factors. If the target exceeds the attainable range, the server returns HTTP 422 before sampling. The response includes the target, minimum and maximum totals, and the bound it crossed. A malformed index or an unrepresentable target also returns HTTP 422 with a reason the caller can use to correct the request.

`intent: "screening"` builds a full two-level factorial for two or three independent continuous factors. `n` is the slot budget and counts every physical repeat plus every slot left open. `centre_replicates` defaults to 3. `reserve` is the number of slots held out of the plan. `measure` and `outcome_unit` are copied onto the run sheet. `hold_fixed` keeps named factors at their snapped centres so the engineer can narrow the question. `forbidden` lists physical corners that must not be run.

The run sheet has one row per committed panel: run id, settings, units, run order, replicate identity, what to measure, and a blank `outcome`. Centre repeats are spread through that order. The `manager` object reports runs committed and reserved, the contrasts the corners can estimate, pure-error degrees of freedom, and the rank of the declared model. The model is the intercept, the main effects and interactions, and one centre-to-corner curvature contrast. That contrast does not say which factor is curved.

When the budget is short, the response has status `insufficient_budget`, the minimum number of runs, the shortfall, and narrower questions, including which factor can be held fixed. A sum, cardinality, or minimum dose, a categorical factor, a level that collapses after `resolution`, or a corner that is forbidden or outside a ratio returns an empty sheet. Those corners are not moved onto a nearby legal point. A factor marked `hard_to_change: true` still lists the treatment combinations and flags that a shared cycle needs a split-plot or blocked design before any contrast is treated as estimable.

Each factor range, forbidden corner, reference formulation, hard-to-change factor, and the endpoint is echoed under `rules` with `source`, `unit`, and `scope`. A rule that omits one of those is listed in `unattributed` and the sheet is still returned. Forbidden settings and ratios are checked on the final physical row, including factors held at their centres. A blocked row is listed in `blocked_runs` and is not executable. The curvature follow-up uses those same checks. `practical_margin` is a low-to-high change in the outcome unit, stored on the plan before any result is read. In ±1 coding that change is twice the fitted coefficient, and the reported effect standard error uses the same scale. Clearing one standard error is a screening heuristic. With no margin, an effect can be detectable and none are called actionable. Curvature is the centre residual after the factorial prediction at the physical centre, so a snapped centre that is not the geometric midpoint does not invent curvature for a linear response.

`SatorClient.design` posts this body to `/v1/design`. The twelve-slot coating example is `python examples/screening_coating_panels.py`. It does not need a server. After the sheet is filled, `observations_from_sheet` builds `dataset.X` and `dataset.Y` for the existing optimize request. A factor marked hard to change still returns a treatment list with `effects_estimable` false, and `contrast_report` on that list makes no actionable claim: the list has no record of independent cycles.

`intent: "split_plot"` plans one two-level cycle factor and one two-level panel factor inside a named block such as a day. `days`, `cycles_per_day`, and `reserve_days` count oven cycles separately from panels. `n` is the panel count and must equal `days * cycles_per_day * 2`. `improvement` and `practical_margin` are stored before any outcome is read. Run the constructed example with `python examples/split_plot_shared_oven.py`. An optional arithmetic check reads a locally supplied table with `Block`, `Variety`, `nitro` and `yield` columns: `python examples/split_plot_oats_check.py path/to/oats.csv`.

## 5.7 Error format

HTTP errors such as a missing job ID return a detail string:

```json
{ "detail": "message describing what went wrong" }
```

| Status | Meaning |
|---|---|
| `401` | Missing or invalid `x-api-key`. |
| `403` | Source IP not on the whitelist or explicitly blacklisted. |
| `404` | Unknown `job_id`. |
| `422` | The request could not be validated. `detail` is an array of errors with their locations and messages. |
| `429` | Rate limit exceeded. |
| `500` | An unhandled exception returns `code` and `message`. Exception text is included only when `SATOR_EXPOSE_ERROR_DETAILS=true`. |

---

## 5.8 `POST /v1/explain`

Score recipes the caller already has. The body is an optimize request plus `candidates`, a list of objects keyed by parameter name. The call returns `202` and a `job_id`, like optimize, and runs in a worker process so it does not block other requests. The job result has the same shape as an optimize result: one prediction per candidate, each with `explanation`. `diagnostics.acquisition` is `explain`. The returned `candidate` is the recipe that was sent. `supplied_feasible` is false when it breaks a bound, sum, or ratio, and `violations` names those constraints.

A candidate that omits a parameter is a 422.

## 5.9 Saved studies

Supply an ISO-8601 offset on observation timestamps. SATOR keeps the supplied
text and orders observations by their UTC instant, including fractional seconds
beyond microsecond precision. Both `+02:00` and `+0200` identify the same offset.

A deployment can keep the study for `SATOR_DEPLOYMENT_OWNER` under `SATOR_WORKSPACE_DIR`. One-shot `POST /v1/optimize` and `POST /v1/design` do not write that record. Creating a project, saving a plan, recording an observation, proposing a follow-up, booking a candidate, exporting, and extending retention require `Idempotency-Key` (1–200 characters). The same key and body return the stored `201`. A different body for a visible project is `409` `idempotency conflict`. A stale `expected_revision` with a new key is `409` `revision conflict`. Another owner's project is `404`.

`POST /v1/projects/{project_id}/proposals/{proposal_id}/bookings` names the revision and the candidate. Settings and units come from the saved candidate and the plan, not from this body.

```json
{"expected_revision": 5, "candidate_id": "cnd_000000000001"}
```

The `201` includes `project_id`, `plan_id`, `proposal_id`, `candidate_id`, `run_id`, `revision`, `pending`, `settings`, `units`, `measure`, `outcome_unit`, and `predicted_objectives`. That acknowledgement stores `pending: true`.

After the booked run has an observation, `GET /v1/projects/{project_id}/proposals` reads `pending: false` for that candidate and keeps `booked_run_id` and `predicted_objectives`. `GET /v1/projects/{project_id}/runs?status=pending` no longer lists the run. Retrying the original booking key still returns the acknowledgement above, including `pending: true`, the same `run_id`, and the same `revision`. Import follows the current read.

```python
from sator_os_engine.client import SatorClient

with SatorClient("http://127.0.0.1:8080", "pilot-key") as client:
    booked = client.book_candidate(
        project_id,
        proposal_id,
        {"expected_revision": revision, "candidate_id": candidate_id},
        idempotency_key="book-run",
    )
    current = client.list_proposals(project_id)
```

`booked["pending"]` stays true on a later retry. The candidate in `current["proposals"]` is pending only while its booked run has no observation. The stored schema version is 8. An older supported bundle still imports. An unreachable mixture total is still refused before sampling, on both the one-shot design route and a saved plan.
