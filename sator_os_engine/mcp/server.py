"""Stdio MCP tools for one lab study.

Tool results carry the service JSON. Credentials stay in the process environment
and are not tool arguments, results, or log lines.
"""

from __future__ import annotations

import copy
import json
from typing import Annotated, Any

import httpx
from pydantic import Field
from pydantic.json_schema import WithJsonSchema

from sator_os_engine.mcp.design import design_payload, saved_plan_schema
from sator_os_engine.mcp.follow_up import ProposalInputError, proposal_body
from sator_os_engine.mcp.forecasts import ForecastInputError, forecast_body
from sator_os_engine.mcp.guidance import EXPIRED_REQUEST_ACTION, STARTUP_INSTRUCTIONS, get_sator_guide
from sator_os_engine.mcp.projects import MissingCredentials, ProjectProtocolError, client_from_environment

_BLOCKING_NOTICE = "These treatment rows are saved and are not bookable until a cycle schedule exists."
_RETRY = (
    "The result is unknown. Reopen the project and reconcile its ledger and pending runs, "
    "or retry this call with the same request_id and the same arguments."
)
_INVALID = "Correct the fields named in detail and call the tool again."
_OBJECTIVE_SCHEMA = {
    "type": "object",
    "minProperties": 1,
    "maxProperties": 1,
    "description": (
        "One entry keyed by the measured outcome. "
        'Example: {"strength": {"goal": "maximize"}} or {"strength": {"goal": "minimize"}}. '
        "Use maximize when a higher value is better and minimize when a lower value is better. "
        "If the user has not said which direction is better, ask before calling this tool. "
        "Do not choose a direction and do not send a null goal."
    ),
    "additionalProperties": {
        "type": "object",
        "required": ["goal"],
        "properties": {
            "goal": {
                "type": "string",
                "description": "maximize or minimize.",
            }
        },
    },
}
_MEASURED_AT = (
    "ISO-8601 datetime with a UTC offset, for example 2026-12-10T21:50:00+02:00. "
    "When the laboratory supplied a clock, this is that laboratory clock. "
    "When the laboratory did not, this is the time the reading was supplied, "
    "and source says that this is the receipt time, not the laboratory clock."
)
_UNITS = "1 to 40 characters. When the lab named no physical unit, send unspecified. Do not send an empty string."
_SOURCE = (
    "Where the reading came from. When measured_at is the time the reading was supplied "
    "rather than the laboratory clock, say that this is the receipt time."
)


def build_server(projects: Any | None = None) -> Any:
    """Return an MCP server. Pass a project client in tests; otherwise read the environment on each call."""
    from mcp.server import MCPServer

    mcp = MCPServer("sator-projects", instructions=STARTUP_INSTRUCTIONS)
    cached: dict[str, Any] = {}

    def current() -> Any:
        if projects is not None:
            return projects
        if "client" not in cached:
            cached["client"] = client_from_environment()
        return cached["client"]

    def invoke(action):
        try:
            body = action()
        except MissingCredentials as exc:
            return _error(
                {
                    "ok": False,
                    "code": "missing_credentials",
                    "detail": str(exc),
                    "corrective_action": "Set SATOR_BASE_URL and SATOR_API_KEY for the sator-mcp process and start it again.",
                }
            )
        except httpx.HTTPStatusError as exc:
            return _error(_from_status(exc.response))
        except httpx.TransportError:
            return _error(
                {
                    "ok": False,
                    "code": "service_unavailable",
                    "detail": "The service did not answer in time.",
                    "corrective_action": _RETRY,
                }
            )
        except ProjectProtocolError as exc:
            return _error({"ok": False, "code": "service_unavailable", "detail": str(exc), "corrective_action": _RETRY})
        return _ok(_present(body))

    @mcp.tool()
    def create_project(title: str, decision: str, request_id: str) -> dict[str, Any]:
        """Create a study and return its project id, revision, and expiry."""
        return invoke(lambda: current().create_project(title, decision, idempotency_key=request_id))

    @mcp.tool()
    def list_projects() -> dict[str, Any]:
        """List studies for this deployment with their project ids and revisions."""
        return invoke(lambda: current().list_projects())

    @mcp.tool()
    def open_project(project_id: str) -> dict[str, Any]:
        """Open one study. Returns the decision, revision, saved plans, and pending summary."""
        return invoke(lambda: current().open_project(project_id))

    @mcp.tool()
    def plan_initial_experiments(
        project_id: str,
        expected_revision: int,
        request_id: str,
        design: Annotated[dict[str, Any], WithJsonSchema(saved_plan_schema())],
    ) -> dict[str, Any]:
        """Save a screening, space-filling, or split-plot design as a reviewable run sheet.

        Omit design.intent, or set it to screening. This tool sends screening when it is omitted.
        Set intent to space_filling to keep the factor bounds, resolution grid, sum_constraints,
        and ratio_constraints. A request for more distinct legal runs than that grid contains
        is refused, names the shortfall, and books nothing.
        Set intent to split_plot and send cycle_factor, panel_factor, block, days, and improvement.
        Those five are required for split_plot, and null does not satisfy them.
        The one-shot design route still defaults to space_filling.
        design.n is the run budget. outcome_unit is the measurement unit.
        Each search_space.parameters entry names a factor, its type, bounds, resolution, and unit.
        Send the bounds as the lab wrote them. Omitted optional fields stay omitted.

        A ready sheet's rows with run ids are the physical runs to book. A screening reserve slot
        has no run id and is not pending. A split-plot reserve day stays on the plan and out of
        the pending list. Spending that day is not a project operation yet.
        A needs_blocking sheet keeps its treatment rows on the plan and leaves the pending list empty.
        """
        payload = design_payload(design)
        return invoke(
            lambda: current().save_plan(
                project_id,
                payload,
                expected_revision=expected_revision,
                idempotency_key=request_id,
            )
        )

    @mcp.tool()
    def list_pending_runs(project_id: str) -> dict[str, Any]:
        """List outstanding physical runs. A label such as R01 belongs to one plan id."""
        return invoke(lambda: current().pending_runs(project_id))

    @mcp.tool()
    def list_observations(
        project_id: str,
        plan_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Read the measurement ledger for one project. This does not change the study.

        Use the project id alone to read every saved measurement, including runs that
        are no longer pending. Add plan_id, run_id, or both to narrow the rows.
        The same run label can belong to more than one plan. Each row returns its
        plan id, run id, planned settings, actual settings, measured value, units,
        timestamp, and source. A row may include supplemental evidence and missing_settings.
        """
        return invoke(lambda: current().list_observations(project_id, plan_id=plan_id, run_id=run_id))

    @mcp.tool()
    def record_observation(
        project_id: str,
        plan_id: str,
        run_id: Annotated[
            str,
            Field(
                description=(
                    "The plan-scoped run the scientist identified, or the one pending row "
                    "whose planned settings match the supplied settings. If neither is true, "
                    "do not call this tool. Show the mismatch and ask which run was actually executed."
                )
            ),
        ],
        expected_revision: int,
        request_id: str,
        actual_settings: Annotated[dict[str, Any], WithJsonSchema(_settings_schema())],
        measured_name: str,
        measured_value: Annotated[Any, WithJsonSchema(_value_schema())],
        units: Annotated[str, Field(description=_UNITS)],
        measured_at: Annotated[str, Field(description=_MEASURED_AT)],
        source: Annotated[str, Field(description=_SOURCE)],
        supplemental: Annotated[list[dict[str, Any]] | None, WithJsonSchema(_supplemental_schema())] = None,
        missing_settings: list[str] | None = None,
    ) -> dict[str, Any]:
        """Record one measurement for a project, plan, and run.

        Before writing, reconcile the study, plan, run identity and actual settings
        with the scientist's evidence. Write only when the scientist names the run,
        or the supplied settings match exactly one pending row. Otherwise show that
        mismatch and ask which run was actually executed. Do not assign a reading
        to the first pending run.
        Do not create another study to make the sheet match the readings.
        There is no separate historical-intake operation.
        When the scientist names a run and confirms a different actual dose,
        actual_settings are what was executed. The planned settings stay the plan.
        measured_at is an ISO-8601 datetime with a UTC offset, for example
        2026-12-10T21:50:00+02:00. When the laboratory supplied a clock, that is
        the laboratory clock. When the laboratory did not, measured_at is the
        time the reading was supplied, and source says that this is the receipt
        time, not the laboratory clock. units is 1 to 40 characters. When the
        lab named no physical unit, send unspecified. Do not send an empty string.
        Send measured_value and each actual setting as the lab wrote them.
        An integer stays an integer and a decimal stays a decimal.
        A boolean is rejected and is not sent to the service.
        supplemental is evidence that is not a booked factor. Each entry has a name,
        value, unit, and source. missing_settings names planned factors the laboratory
        could not supply. Leave those factors out of actual_settings. This tool does
        not copy a planned value into the missing factor.
        """
        try:
            observation = observation_body(
                expected_revision=expected_revision,
                plan_id=plan_id,
                run_id=run_id,
                actual_settings=actual_settings,
                measured_name=measured_name,
                measured_value=measured_value,
                units=units,
                measured_at=measured_at,
                source=source,
                supplemental=supplemental,
                missing_settings=missing_settings,
            )
        except ObservationInputError as exc:
            return _error({"ok": False, "code": "invalid_input", "detail": str(exc), "corrective_action": _INVALID})
        return invoke(lambda: current().record_observation(project_id, observation, idempotency_key=request_id))

    @mcp.tool()
    def freeze_forecast(
        project_id: str,
        plan_id: str,
        run_id: str,
        expected_revision: int,
        request_id: str,
        booked_settings: Annotated[dict[str, Any], WithJsonSchema(_settings_schema())],
        context: Annotated[dict[str, Any], WithJsonSchema({"type": "object"})],
        content: Annotated[dict[str, Any], WithJsonSchema(_forecast_content_schema())],
    ) -> dict[str, Any]:
        """Seal one forecast to a booked plan and run before a reading exists.

        Send booked_settings for the planned factors, context as supplemental facts,
        and content with value, unit, and method provenance. The service assigns the
        outcome from the booked run. This tool does not send an outcome and does not
        invent a forecast value.
        """
        try:
            forecast = forecast_body(
                expected_revision=expected_revision,
                plan_id=plan_id,
                run_id=run_id,
                booked_settings=booked_settings,
                context=context,
                content=content,
            )
        except ForecastInputError as exc:
            return _error({"ok": False, "code": "invalid_input", "detail": str(exc), "corrective_action": _INVALID})
        return invoke(lambda: current().freeze_forecast(project_id, forecast, idempotency_key=request_id))

    @mcp.tool()
    def list_forecasts(
        project_id: str,
        plan_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Read sealed forecasts for one project. This does not change the study.

        Pass the project id alone to read every forecast. Add plan_id, run_id, or both.
        The same run label on two plans is two forecasts.
        """
        return invoke(lambda: current().list_forecasts(project_id, plan_id=plan_id, run_id=run_id))

    @mcp.tool()
    def propose_follow_up(
        project_id: str,
        expected_revision: int,
        request_id: str,
        objectives: Annotated[dict[str, Any], WithJsonSchema(_OBJECTIVE_SCHEMA)],
        plan_id: str | None = None,
        optimization_config: Annotated[dict[str, Any] | None, WithJsonSchema({"type": "object"})] = None,
    ) -> dict[str, Any]:
        """Ask the study service for the next settings of the saved plan.

        Send the revision from open_project and one objective keyed by the measured
        outcome, for example {"strength": {"goal": "maximize"}} or
        {"strength": {"goal": "minimize"}}. Use maximize when a higher value is
        better and minimize when a lower value is better. If the user has not said
        which direction is better, ask before calling this tool. Do not choose a
        direction and do not send a null goal.
        The stored batch is proposed. It has not started and it is not pending.
        A label such as S01 is not a bookable run. Factor units stay the units on the
        saved design. Retry the same request_id with the same arguments to read that batch.
        A counted grid with nothing free is region_exhausted and available is zero.
        A search that did not list the legal set is search_inconclusive. A found count of
        zero is not available zero. A stale revision is a third refusal. None of them
        stores a candidate. This tool does not book a run.
        """
        try:
            proposal = proposal_body(
                expected_revision=expected_revision,
                objectives=objectives,
                plan_id=plan_id,
                optimization_config=optimization_config,
            )
        except ProposalInputError as exc:
            return _error({"ok": False, "code": "invalid_input", "detail": str(exc), "corrective_action": _INVALID})
        return invoke(lambda: current().propose_follow_up(project_id, proposal, idempotency_key=request_id))

    @mcp.tool()
    def list_proposals(project_id: str) -> dict[str, Any]:
        """Read stored proposals for one project. This does not book a run.

        A proposal stays out of the pending queue. list_pending_runs still lists only
        bookable runs. After a restart, the same proposal id and candidate id come back.
        """
        return invoke(lambda: current().list_proposals(project_id))

    @mcp.tool()
    def book_candidate(
        project_id: str,
        proposal_id: str,
        expected_revision: int,
        candidate_id: str,
        request_id: str,
    ) -> dict[str, Any]:
        """Book one stored candidate as one pending run.

        Send the revision from open_project and the candidate id from list_proposals.
        Do not send settings or units. Those come from the saved candidate and the saved plan.
        list_proposals does not book a run. The same request_id returns the same run.
        A second request id after that booking returns candidate_already_booked and names the original run.
        """
        booking = {"expected_revision": expected_revision, "candidate_id": candidate_id}
        return invoke(
            lambda: current().book_candidate(
                project_id,
                proposal_id,
                booking,
                idempotency_key=request_id,
            )
        )

    mcp.resource("sator://guide/studies", mime_type="text/markdown")(get_sator_guide)
    mcp.tool()(get_sator_guide)
    return mcp


class ObservationInputError(ValueError):
    """The caller sent a boolean where the service requires a number."""


def observation_body(
    *,
    expected_revision: int,
    plan_id: str,
    run_id: str,
    actual_settings: dict[str, Any],
    measured_name: str,
    measured_value: Any,
    units: str,
    measured_at: str,
    source: str,
    supplemental: list[dict[str, Any]] | None = None,
    missing_settings: list[str] | None = None,
) -> dict[str, Any]:
    """Copy the caller values. Integers and decimals stay as given. Booleans are refused.

    A name in missing_settings is not added to actual_settings.
    """
    settings = copy.deepcopy(actual_settings)
    detail = _boolean_detail(measured_value, settings)
    if detail is not None:
        raise ObservationInputError(detail)
    evidence = _supplemental_copy(supplemental)
    missing = _missing_copy(missing_settings)
    body: dict[str, Any] = {
        "expected_revision": expected_revision,
        "plan_id": plan_id,
        "run_id": run_id,
        "actual_settings": settings,
        "measured_name": measured_name,
        "measured_value": measured_value,
        "units": units,
        "measured_at": measured_at,
        "source": source,
    }
    if evidence is not None:
        body["supplemental"] = evidence
    if missing is not None:
        body["missing_settings"] = missing
    return body


def _supplemental_copy(rows: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if rows is None:
        return None
    copied = copy.deepcopy(rows)
    for item in copied:
        if not isinstance(item, dict):
            raise ObservationInputError("supplemental evidence needs a name, value, unit, and source")
        if isinstance(item.get("value"), bool):
            raise ObservationInputError("supplemental value must be a finite number")
    return copied


def _missing_copy(names: list[str] | None) -> list[str] | None:
    if names is None:
        return None
    return list(names)


def _boolean_detail(measured_value: Any, actual_settings: Any) -> str | None:
    if isinstance(measured_value, bool):
        return "measured_value must be a finite number"
    if isinstance(actual_settings, dict):
        for name, value in actual_settings.items():
            if isinstance(value, bool):
                return f"actual_settings.{name} must be a finite number"
    return None


def _value_schema() -> dict[str, Any]:
    return {
        "type": "number",
        "description": (
            "The measured number, sent as an integer or a decimal. An integer stays an integer. "
            "A boolean is rejected and is not stored."
        ),
    }


def _forecast_content_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["value", "unit", "method", "method_version", "training_identity"],
        "properties": {
            "value": {"type": "number"},
            "unit": {"type": "string"},
            "method": {"type": "string"},
            "method_version": {"type": "string"},
            "training_identity": {"type": "string"},
            "cutoff": {"type": ["string", "null"]},
            "decision": {},
        },
        "description": "Forecast value, unit, and method provenance. The service assigns the outcome.",
    }


def _supplemental_schema() -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["name", "value", "unit", "source"],
            "properties": {
                "name": {"type": "string"},
                "value": {"type": "number"},
                "unit": {"type": "string"},
                "source": {"type": "string"},
            },
        },
        "description": "Evidence that is not a booked factor. Each entry has a name, value, unit, and source.",
    }


def _settings_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": {"type": "number"},
        "description": (
            "Factor name to the number the lab set. Integers stay integers and decimals stay decimals. "
            "A boolean is rejected and is not stored."
        ),
    }


def main() -> None:
    """Serve the study tools on stdio. stdout is the protocol stream."""
    try:
        server = build_server()
    except ImportError as exc:
        name = exc.name or ""
        if name != "mcp" and not name.startswith("mcp."):
            raise
        raise SystemExit('sator-mcp needs the mcp extra: python -m pip install -e ".[mcp]"') from exc
    server.run()


def _present(body: dict[str, Any]) -> dict[str, Any]:
    shown: dict[str, Any] = {"ok": True, "result": body}
    plan = body.get("plan")
    summary = None
    if isinstance(plan, dict) and isinstance(plan.get("manager"), dict):
        summary = plan["manager"].get("summary")
        if isinstance(summary, str):
            shown["summary"] = summary
    if body.get("status") == "needs_blocking":
        shown["bookable_run_ids"] = list(body.get("pending_run_ids") or [])
        notice = _BLOCKING_NOTICE
        if isinstance(summary, str) and summary:
            notice = f"{notice} {summary}"
        shown["notice"] = notice
    elif _open_has_blocking(body):
        shown["notice"] = "A saved plan has treatment rows that are not bookable until a cycle schedule exists."
    return shown


def _open_has_blocking(body: dict[str, Any]) -> bool:
    plans = body.get("plans")
    if not isinstance(plans, list):
        return False
    return any(isinstance(item, dict) and item.get("status") == "needs_blocking" for item in plans)


def _from_status(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except json.JSONDecodeError:
        body = {"detail": "The service returned a non-JSON error."}
    detail = body.get("detail") if isinstance(body, dict) else body
    code, action = _status_code(response.status_code, detail)
    shown: dict[str, Any] = {"ok": False, "http_status": response.status_code, "code": code, "detail": detail}
    if action:
        shown["corrective_action"] = action
    return shown


def _search_not_enumerated(detail: dict[str, Any]) -> bool:
    """A counted grid is a shortage. A search that never listed the grid is not."""
    if detail.get("exhaustive") is False or detail.get("enumerated") is False or detail.get("grid_enumerated") is False:
        return True
    if str(detail.get("reason", "")).startswith("search did not find"):
        return True
    occupancy = detail.get("physical_occupancy")
    return isinstance(occupancy, dict) and occupancy.get("status") == "unresolved"


def _status_code(status: int, detail: Any) -> tuple[str, str | None]:
    if status == 409 and isinstance(detail, dict):
        reason = detail.get("reason")
        if reason == "candidate already booked":
            return (
                "candidate_already_booked",
                f"This candidate already has run {detail.get('run_id')}. "
                "Report that run. A second booking was not stored.",
            )
        if reason == "revision conflict":
            current = detail.get("current_revision")
            return (
                "revision_conflict",
                f"Open the project and submit again with expected_revision {current}. "
                "The same request id can be reused because the rejected write was not saved.",
            )
        if reason == "idempotency conflict":
            return (
                "idempotency_conflict",
                "Resend the original arguments with this request id, or choose a new request id for a different write.",
            )
        if reason == "expired request":
            return ("expired_request", EXPIRED_REQUEST_ACTION)
        if reason == "forecast conflict":
            return (
                "forecast_conflict",
                "Report the stored forecast id. A different body for this plan and run cannot replace it.",
            )
        if reason == "forecast after measurement":
            return (
                "forecast_after_measurement",
                "This plan and run already has a reading. Do not freeze a forecast after that reading.",
            )
    if (
        status == 422
        and isinstance(detail, dict)
        and (
            str(detail.get("reason", "")).startswith("cannot provide")
            or str(detail.get("reason", "")).startswith("search did not find")
        )
    ):
        requested = detail.get("requested")
        if _search_not_enumerated(detail):
            return (
                "search_inconclusive",
                f"The search found {detail.get('found')} settings and did not list the legal set. "
                f"The request asked for {requested}. This is not a proven shortage. Nothing was booked.",
            )
        available = detail.get("available")
        return (
            "batch_unfilled",
            f"The legal set has {available} distinct runs and the request asked for {requested}. "
            "Nothing was booked. Reduce the run budget or widen the grid.",
        )
    if status == 422 and isinstance(detail, dict) and detail.get("reason") == "saved region is exhausted":
        return (
            "region_exhausted",
            f"Every legal setting is already used. The grid has {detail.get('available')} free. "
            "Nothing was stored. Do not invent a candidate.",
        )
    if (
        status == 422
        and isinstance(detail, dict)
        and detail.get("reason") == "sum target is outside the attainable range"
    ):
        return (
            "bounds_contradiction",
            "The factor bounds cannot reach this sum. Nothing was stored. "
            "This is not an inconclusive search and not an unknown result.",
        )
    if (
        status == 422
        and isinstance(detail, dict)
        and detail.get("reason") == "optimizer returned an incomplete prediction"
    ):
        return (
            "incomplete_prediction",
            "The candidate has no finite prediction for the measured outcome. Nothing was stored. "
            "Do not invent the missing number.",
        )
    if status == 422 and isinstance(detail, dict) and detail.get("reason") == "optimizer returned no candidate":
        if _search_not_enumerated(detail):
            return (
                "search_inconclusive",
                "The search finished without listing the legal set. Nothing was stored. "
                "This is not a proven shortage and not a stale revision.",
            )
        return (
            "no_candidate",
            "The search finished without a new setting. Nothing was stored. "
            "This is not a proven shortage and not a stale revision.",
        )
    if (
        status == 422
        and isinstance(detail, dict)
        and detail.get("reason") == "optimizer could not search the saved region"
    ):
        return (
            "search_failed",
            "The optimizer could not search the saved region. Nothing was stored. Do not invent a candidate.",
        )
    if status == 422 and detail == "booked_settings must match the planned settings":
        return (
            "booked_settings_mismatch",
            "Send the settings booked for this plan and run. Do not fill a setting the plan does not book.",
        )
    if status == 422 and detail == "content.unit must match the planned outcome unit":
        return ("unit_mismatch", "Use the unit booked for this outcome.")
    if status == 404:
        named = {
            "run not found": "run_not_found",
            "proposal not found": "proposal_not_found",
            "candidate not found": "candidate_not_found",
            "plan not found": "plan_not_found",
        }
        code = named.get(detail, "project_not_found")
        return code, "Check the project id, plan id, proposal id, candidate id, and run id from open_project."
    if status == 422:
        return "invalid_input", _INVALID
    if status == 401:
        return "unauthorized", "Set SATOR_API_KEY to the deployment key for this process and start sator-mcp again."
    if status == 400:
        return "invalid_input", "Send a request id between 1 and 200 characters."
    if status == 503:
        return (
            "service_unavailable",
            "Configure the project workspace and deployment owner on the service, then retry with the same request id.",
        )
    if status == 429:
        return "rate_limited", "Wait, then retry with the same request id and the same arguments."
    return "http_error", None


def _ok(payload: dict[str, Any]) -> Any:
    return _call_result(payload, failed=False)


def _error(payload: dict[str, Any]) -> Any:
    return _call_result(payload, failed=True)


def _call_result(payload: dict[str, Any], *, failed: bool) -> Any:
    from mcp.types import CallToolResult, TextContent

    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
        is_error=failed,
    )
