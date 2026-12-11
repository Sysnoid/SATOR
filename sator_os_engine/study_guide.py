"""Canonical study guide. HTTP and the local MCP host both return this text."""

GUIDE_PATH = "/v1/guide"


def guide_link(root_path: str = "") -> str:
    """Link the service root to this guide, including an ASGI mount prefix when one is set."""
    return f'<{root_path.rstrip("/")}/v1/guide>; rel="describedby"; type="text/markdown"'


def openapi_link(root_path: str = "") -> str:
    """Link the guide to the OpenAPI document served beside it."""
    return f'<{root_path.rstrip("/")}/openapi.json>; rel="service-desc"; type="application/json"'


GUIDE_LINK = guide_link()

STARTUP_INSTRUCTIONS = (
    "Use SATOR to turn a lab decision into a study with a run sheet and an observation ledger. "
    "When the user gives a goal, work out the outcome, units, controllable factors, safe bounds and physical budget. "
    "Ask for missing facts that would change the design. Resume existing work with list_projects and open_project. "
    "Read saved measurements with list_observations, including runs that are already complete. "
    "For a new study, create_project and plan_initial_experiments can save a screening sheet. "
    "Check the plan status and list_pending_runs before proposing physical work. "
    "Record only supplied observations, using their actual settings and units. "
    "Before record_observation, reconcile the study, plan, run identity and actual settings with the scientist's evidence. "
    "Write only when the scientist names the run, or the supplied settings match exactly one pending row. "
    "Otherwise show that mismatch and ask which run was actually executed. "
    "Do not assign a reading to the first pending run. Do not create another study to make the sheet match the readings. "
    "There is no separate historical-intake operation. "
    "When the scientist names a run and confirms a different actual dose, the planned settings stay the plan. "
    "measured_at needs a UTC offset. When the lab named no unit, send unspecified. "
    "If the user has not said whether a higher or lower outcome is better, ask before propose_follow_up. "
    "On a lost write response, read list_observations, then retry with the same request_id, arguments and expected revision. "
    "An expired request is not a lost write. Read the ledger before any new write, and use a new request id only when that measurement is absent. "
    "Use get_sator_guide for design choices, a worked example and recovery steps."
)


EXPIRED_REQUEST_ACTION = (
    "Open the project, list_observations for this plan and run, and list_pending_runs. "
    "Compare source, value, and units. If that measurement is already in the ledger, "
    "report its observation id and do not write. If it is absent, record it with a new "
    "request id and the current revision."
)


def get_sator_guide() -> str:
    """Start here for SATOR study planning, design selection, result interpretation and retry examples."""
    return (
        """# Working with a SATOR study

## Choose a design from the decision

Identify what decision the experiment should change. Capture the outcome, its units, whether more or less is useful,
and the smallest change worth acting on. Use that change as the practical_margin when the lab supplies it.
Ask for factor bounds, equipment restrictions, and how many physical runs the lab can afford.
If the user asks for advice only, explain the proposed design before saving a project.

A first screening study estimates which of two or three independently adjustable continuous factors affect the outcome.
Factorial corners compare low and high levels. Centre repeats help estimate repeatability and detect curvature.
A curvature signal supports follow-up runs. It cannot identify which factor caused the curvature.
For mixtures with a required total, shared equipment settings or forbidden combinations, state the constraint.
A shared oven temperature belongs to an oven cycle. Panels sharing that cycle are not independent temperature repeats.
Use the operations and intents advertised by this server. If a design needs an unavailable operation, explain the gap.

## Plan a first batch

For an existing study, use list_projects and open_project to recover its decision, saved plans and revision.
For a new study, create_project returns a project ID and revision. Pass these to plan_initial_experiments.
For example, suppose a lab supplies film thickness 40–120 µm and temperature 40–80 °C, adjustable independently
for each panel. Its goal is shorter drying time, and it has seven panels. Use this design object:

```json
{"intent":"screening","n":7,"centre_replicates":2,"reserve":1,"measure":"drying time","outcome_unit":"min",
 "search_space":{"parameters":[{"name":"thickness","type":"float","min":40,"max":120,"unit":"µm"},
                               {"name":"temperature","type":"float","min":40,"max":80,"unit":"°C"}]}}
```

A ready sheet for this example has four corner runs and two centre runs. One slot remains available for follow-up.
Use the returned order, units and plan-scoped run IDs. Only pending physical runs are eligible for recording.
For needs_blocking, keep the treatment list and resolve the cycle schedule before booking panels.
For insufficient_budget, explain the shortfall and ask whether to narrow the question or increase the budget.

## Call the same study over HTTP

Send the deployment key in the `x-api-key` header, or as `Authorization: Bearer`.
Paths below start at the service root. If you fetched this guide under a URL prefix, put that same prefix
in front of every path, including `/openapi.json` and `/v1/guide`.
Request and response shapes are in `GET /openapi.json`.

`POST /v1/projects` creates a study. Send `Idempotency-Key`. The response gives `project_id` and `revision`.
`POST /v1/projects/{project_id}/plans` saves the first sheet. Send `Idempotency-Key` and `expected_revision`
equal to the current revision.
Resume with `GET /v1/projects` and `GET /v1/projects/{project_id}`.
Pending runs are `GET /v1/projects/{project_id}/runs?status=pending`.
`GET /v1/projects/{project_id}/observations` reads the ledger. `plan_id` and `run_id` are optional query
parameters, and the call does not change the revision.
`POST /v1/projects/{project_id}/observations` records a supplied measurement. Send `Idempotency-Key` and
`expected_revision`. Optional `supplemental` is evidence that is not a booked factor. Optional
`missing_settings` names a planned factor the laboratory could not supply. Leave that factor out of
`actual_settings`. A lost response retries that same key. An expired key follows the ledger procedure below
and then uses a new key.
`POST /v1/projects/{project_id}/forecasts` seals one forecast to a booked run. Send `Idempotency-Key`,
`expected_revision`, `booked_settings`, `context`, and `content`. `content.value` and `content.unit` are
required. The service assigns `outcome` from the booked run.
`GET /v1/projects/{project_id}/forecasts` reads sealed forecasts. `plan_id` and `run_id` are optional.

## Record, resume and interpret

Ask for the actual_settings, observed value, units, timestamp and source. Keep a predicted or simulated outcome
clearly distinguished from a lab measurement.
Before record_observation, reconcile the study, plan, run identity and actual settings with the scientist's evidence.
Read the pending rows. Each has a run id and planned settings.
Write a reading only when the scientist names that run, or when the supplied actual settings match exactly one pending row.
If they match none or more than one, do not write. Show the pending run ids and their planned settings beside the supplied settings, and ask which run was actually executed.
Do not assign a reading to the first pending run. Do not create another study to make the sheet match the readings. Keep the saved sheet.
When the scientist names a run and confirms a different actual dose, record that named run. actual_settings are what was executed. The planned settings stay the plan. Say in source that the operator reported the deviation.
There is no separate historical-intake operation. A past reading still uses record_observation on the identified run.
measured_at is an ISO-8601 datetime with a UTC offset, for example 2026-12-10T21:50:00+02:00.
When the laboratory supplied a clock, measured_at is that laboratory clock.
When the laboratory did not supply a clock, measured_at is the time the reading was supplied, and source says that this is the receipt time, not the laboratory clock.
units is 1 to 40 characters. When the lab named no physical unit, send unspecified. Do not send an empty string.
record_observation stores the supplied result against its project, plan and run ID.
This text is get_sator_guide. An HTTP caller reads it at GET /v1/guide, and an MCP host reads the resource sator://guide/studies.
list_observations reads that ledger. Pass the project ID. plan_id and run_id are optional filters.
The call is read-only: revision and the pending list stay as they were. Each row has the plan id, run id,
planned settings, actual settings, measured value, units, timestamp and source. A completed run stays in this
ledger after it leaves the pending list. The same run label can occur on two plans, so filter by both ids
when the label is not unique.
freeze_forecast seals one forecast before a reading. list_forecasts reads it back from the project ID.
plan_id and run_id are optional filters. The same run label on two plans is two forecasts.
Send booked_settings, context, and content. content.value and content.unit are required.
The service assigns the outcome. Do not send an outcome and do not invent a forecast value.
commit_seq is the order the service recorded the forecast and the reading. A lower forecast commit_seq
means the forecast was stored before the observation was entered. measured_at is the time recorded for that reading: the laboratory clock when the lab supplied one, and the receipt time when source says the lab did not.
frozen_at and recorded_at are the service clock. Recorded order does not by itself show that the forecast
preceded the physical measurement.
When list_forecasts returns sealed, hash that object as canonical JSON and compare it with digest.
A forecast without sealed keeps the digest it was stored with. Do not rebuild that older digest from the
visible fields.
record_observation can include supplemental evidence and missing_settings. A missing planned factor stays
out of actual_settings.
After a timeout, call list_observations before assuming the write was lost. If the measurement is already there,
retry the same request_id with the original arguments, including the same revision and numeric representations.
An expired request is not a lost write. Do not reuse that request id.
"""
        + EXPIRED_REQUEST_ACTION
        + """
On a revision conflict, reopen the study and reconcile its ledger and pending runs before a new write.
After a restart, open_project, list_pending_runs and list_observations recover the study from the project ID alone.

After the initial runs have observations, request a follow-up with propose_follow_up. Do this before reading a follow-up proposal. There is no stored follow-up until that request.
propose_follow_up asks the study service for the next settings of the saved plan.
Send the project id, the revision from open_project, and one objective keyed by the measured outcome.
The value names the direction, for example {"strength": {"goal": "maximize"}} or {"strength": {"goal": "minimize"}}.
Use maximize when a higher value is better and minimize when a lower value is better.
If the user has not said which direction is better, ask before propose_follow_up. Do not choose a direction and do not send a null goal.
The stored batch has status proposed. started is false and pending is false.
A label such as S01 is not a bookable run and does not appear in list_pending_runs.
Factor units stay the units on the saved design. Do not invent them.
The same request_id and the same arguments return the stored batch. A different body for that request id conflicts.
Then read that stored proposal with list_proposals. A proposal enters the pending queue only when a later booking inserts a bookable run. This call does not book one.
Then book one candidate with book_candidate. Send the project id, the proposal id, the candidate id, and the revision from open_project. Do not send settings or units. The saved candidate and the saved plan supply them. The same request_id returns the original acknowledgement, including its run id, revision, units, prediction, and pending true. A second request id returns candidate_already_booked and names the original run. A stale revision writes nothing.
After that booked run is measured, a current proposal read says the candidate is not pending and the pending queue is empty. The original acknowledgement is unchanged.
A stored proposal can name measured_deviations. Those rows are measurements already recorded. They are not a new run, and a candidate that breaks the saved region is not stored.

plan_initial_experiments can save intent space_filling. Send each factor's min, max, and resolution, plus sum_constraints and ratio_constraints when the recipe must meet them.
The run budget is n. When exhaustive is true, the legal set was counted. If it is smaller than n, the tool returns batch_unfilled and names available. Nothing is booked.
When exhaustive is false, the tool returns search_inconclusive. found is how many settings that draw returned. It is not the size of the legal set. Nothing is booked.
When a sum target lies outside the range the factor bounds can reach, plan_initial_experiments returns bounds_contradiction. The detail names the target, the attainable minimum and maximum, and the bound that was crossed. Nothing is stored. This is not an inconclusive search.
A sum group with a bad index, mixed units, or a target that is not a finite number returns invalid_input. That refusal does not name an attainable range. Nothing is stored. Send a corrected plan. This is not an unknown result.
A factorial screening sheet stays intent screening. A sum on a factorial sheet is not a space-filling batch.
A stale expected_revision is revision_conflict. Reopen the study and submit the current revision. The rejected write was not saved.
When every legal setting is already used, propose_follow_up returns region_exhausted. The legal set was counted. available is the number still free, which is zero. Nothing is stored.
When the follow-up search does not list the legal set, it returns search_inconclusive. found is how many settings that draw returned. A found count of zero is not available zero, and it is not region_exhausted. Nothing is stored.
A candidate whose settings were already measured is neither report. Do not treat that repeat as a finished grid or as an uncounted search.
When the solver cannot start, the tool returns search_failed and the detail names failure solver. Nothing is stored.
When the engine returns a candidate without one finite prediction for the measured outcome, propose_follow_up returns incomplete_prediction. Nothing is stored. A draft already saved with an empty prediction list still reads back.
When the search finishes with no new setting and none of those reports, the tool returns no_candidate. Do not invent a candidate id.
When the service does not answer in time, the tool returns service_unavailable. The result is unknown. It is not a shortage, an exhausted region, an inconclusive search, or a bounds contradiction. Reopen the project and reconcile its ledger and pending runs, or retry the same request_id.

When reporting back, give the lab its next physical action, the units and the evidence behind the decision.
Distinguish a screening effect from an improvement confirmed on a follow-up run. Treat a reserve as unspent budget.
"""
    )
