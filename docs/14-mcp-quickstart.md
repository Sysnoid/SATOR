---
title: MCP quickstart
sidebar_position: 14
slug: /mcp-quickstart
---

# MCP quickstart

`sator-mcp` connects an AI host to a SATOR HTTP service over stdio. Install it from a checkout of this source:

```bash
python -m pip install -e ".[mcp]"
```

Start the study service in one process. Choose a directory for the study and a deployment key. The example uses a temporary workspace.

```bash
export SATOR_API_KEY="replace-with-deployment-key"
export SATOR_DEPLOYMENT_OWNER="pilot-lab"
export SATOR_WORKSPACE_DIR="/tmp/sator-study"
export SATOR_HTTP_HOST="127.0.0.1"
export SATOR_HTTP_PORT="8080"
python -m sator_os_engine.server
```

On Windows PowerShell, set the same names with `$env:SATOR_API_KEY = "replace-with-deployment-key"` and the other variables the same way.

Configure a stdio MCP server in your host. Set its command to the installed `sator-mcp` executable, with no arguments, and set these two variables in its environment:

```bash
export SATOR_BASE_URL="http://127.0.0.1:8080"
export SATOR_API_KEY="replace-with-deployment-key"
```

Use the same key as the HTTP service. On connection the host receives startup instructions. It can list tools and call `get_sator_guide` to learn the study workflow. An HTTP client can read the same guide at `GET /v1/guide` with the deployment key in the `x-api-key` header.

## One constructed study

Dose is a float from 0 to 2 with resolution 1 and unit `step`. Ask for two runs. Read the returned run sheet before recording. Each row has a run id and planned settings.

Record a supplied reading only when the scientist names that run, or the supplied settings match exactly one pending row. If a supplied dose is not on the sheet, show the pending run ids and their planned settings beside that dose and ask which run was actually executed. Do not assign a reading to the first pending run. Do not create another study to make the sheet match the readings. There is no separate historical-intake operation.

When the scientist names a run and confirms a different actual dose, record that run. `actual_settings` are the dose that was executed. The planned settings stay the plan. Say in `source` that the operator reported the deviation.

Send `measured_at` as an ISO-8601 datetime with a UTC offset, for example `2026-12-10T21:50:00+02:00`. That is the laboratory clock when the lab supplied one. When the lab did not, it is the time the reading was supplied, and `source` says that this is the receipt time, not the laboratory clock. When the lab named no physical unit, send `unspecified`. Do not send an empty unit.

The follow-up objective is keyed by the measured outcome, for example `{"strength": {"goal": "maximize"}}`. Use `minimize` when a lower value is better. If the user has not chosen a direction, ask before requesting the follow-up. Do not choose one.

After those observations, request a follow-up. Do this before reading a follow-up proposal. There is no stored follow-up until that request. Then read the stored proposal. It is not a pending run.

Then book one candidate. Send the project id, the proposal id, the candidate id, and the revision from the open study. Do not send the dose or its unit. The saved candidate and the saved plan supply them. The same request id returns the original acknowledgement: the same run id, unit, prediction, and pending true. A different request id after that booking names the original run and does not insert a second one.

Record the supplied strength on the new run id, then open the project again. A current read says that candidate is not pending, and the pending queue is empty. The original acknowledgement still says pending. The candidate id, the run id, and the prediction remain on the proposal.

## Three planning answers

These are different results. Do not substitute one for another.

- `bounds_contradiction`: the factor bounds cannot reach the sum. Two factors on `[0, 0.1]` with target `1` name maximum `0.2`. Nothing is stored.
- `search_inconclusive`: a reachable search did not list the legal set. `found` is the size of that draw, not the size of the legal set.
- `service_unavailable` after a timeout: the result is unknown. Reopen the project and reconcile its ledger and pending runs, or retry the same request id.
