"""Create, reopen, and save screening plans for one deployment owner."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.design_request import execute_design
from ..core.models.design import DesignRequest
from ..core.models.project import measured_instant
from ..core.optimizer.design import DesignCapacityError, SumBoundError, SumConstraintError
from .bundle import export_bundle, import_bundle
from .errors import ProjectError
from .proposals import (
    BECOMES_PENDING,
    build_problem,
    empty_proposal_detail,
    measurement_deviations,
    proposal_candidates,
    same_setting,
    untried_candidates,
)
from .retention import (
    delete_project_rows,
    discard_managed_dir,
    ensure_managed_dir,
    is_due,
    later_expiry,
)
from .store import Immediate, read_snapshot, workspace_connection

SOFTWARE_VERSION = "0.2.1"


def canonical_json(body: object) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_fingerprint(method: str, path: str, body: object) -> str:
    material = f"{method.upper()}\n{path}\n{canonical_json(body)}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _new_id(prefix: str) -> str:
    return prefix + secrets.token_hex(6)


def _loads(text: str) -> Any:
    return json.loads(text)


class ProjectService:
    def __init__(
        self,
        workspace: Path,
        owner_id: str,
        *,
        read_barrier: Callable[[str], None] | None = None,
        write_barrier: Callable[[str], None] | None = None,
    ) -> None:
        self.workspace = workspace
        self.owner_id = owner_id
        self.read_barrier = read_barrier
        self.write_barrier = write_barrier

    def create_project(
        self,
        *,
        title: str,
        decision: str,
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
    ) -> tuple[int, dict[str, Any]]:
        fingerprint = request_fingerprint(method, path, body)
        with workspace_connection(self.workspace) as connection, Immediate(connection) as tx:
            replay = self._replay(connection, idempotency_key, fingerprint)
            if replay is not None:
                tx.cancel()
                return replay
            created = self._insert_project(connection, title, decision, idempotency_key, fingerprint)
        ensure_managed_dir(self.workspace, created["project_id"])
        return 201, created

    def list_projects(self) -> dict[str, Any]:
        with workspace_connection(self.workspace) as connection:
            rows = connection.execute(
                """
                SELECT project_id, owner_id, title, decision, revision, created_at, updated_at, expires_at
                FROM projects
                WHERE owner_id = ?
                ORDER BY updated_at DESC, project_id ASC
                """,
                (self.owner_id,),
            ).fetchall()
        return {"projects": [_project_fields(row) for row in rows]}

    def open_project(self, project_id: str) -> dict[str, Any]:
        self._prepare(project_id, activity=True)
        with read_snapshot(self.workspace) as connection:
            project = self._visible(connection, project_id)
            self._pause("open-plans")
            plans = connection.execute(
                """
                SELECT plan_id, status, software_version, design_json, plan_json, created_at
                FROM plans
                WHERE project_id = ? AND owner_id = ?
                ORDER BY created_revision ASC, plan_id ASC
                """,
                (project_id, self.owner_id),
            ).fetchall()
            self._pause("open-counts")
            counts = {
                row["plan_id"]: int(row["n"])
                for row in connection.execute(
                    """
                    SELECT plan_id, COUNT(*) AS n
                    FROM runs
                    WHERE project_id = ? AND bookable = 1
                    AND NOT EXISTS (
                        SELECT 1 FROM observations AS recorded
                        WHERE recorded.project_id = runs.project_id
                          AND recorded.plan_id = runs.plan_id
                          AND recorded.run_id = runs.run_id
                    )
                    GROUP BY plan_id
                    """,
                    (project_id,),
                ).fetchall()
            }
        summaries = []
        pending_runs = 0
        plans_with_pending = 0
        for plan in plans:
            pending_count = counts.get(plan["plan_id"], 0)
            pending_runs += pending_count
            if pending_count:
                plans_with_pending += 1
            stored = _loads(plan["plan_json"])
            manager = stored.get("manager") or {}
            summaries.append(
                {
                    "plan_id": plan["plan_id"],
                    "intent": stored.get("intent") or "screening",
                    "status": plan["status"],
                    "software_version": plan["software_version"],
                    "created_at": plan["created_at"],
                    "budget": manager.get("budget"),
                    "committed": manager.get("committed"),
                    "reserved": manager.get("reserved"),
                    "pending_count": pending_count,
                    "design": _loads(plan["design_json"]),
                    "plan": stored,
                }
            )
        opened = _project_fields(project)
        opened["plans"] = summaries
        opened["pending_summary"] = {
            "pending_runs": pending_runs,
            "plans_with_pending": plans_with_pending,
        }
        return opened

    def save_plan(
        self,
        project_id: str,
        *,
        expected_revision: int,
        design: dict[str, Any],
        design_model: DesignRequest,
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
    ) -> tuple[int, dict[str, Any]]:
        if design_model.intent not in {"screening", "split_plot", "space_filling"}:
            raise ProjectError(422, "persisted plans accept intent screening, split_plot, or space_filling")
        self._prepare(project_id, activity=False)
        fingerprint = request_fingerprint(method, path, body)
        replay = self._peek(project_id, idempotency_key, fingerprint)
        if replay is not None:
            return replay
        try:
            plan = execute_design(design_model)
        except (DesignCapacityError, SumBoundError, SumConstraintError) as exc:
            raise ProjectError(422, exc.detail()) from exc
        if plan.get("status") == "ready" and not plan.get("run_sheet"):
            raise ProjectError(422, {"reason": "a ready plan needs a complete run sheet"})
        with workspace_connection(self.workspace) as connection:
            with Immediate(connection) as tx:
                self._visible(connection, project_id)
                replay = self._replay(connection, idempotency_key, fingerprint)
                if replay is not None:
                    tx.cancel()
                    return replay
                saved = self._persist_plan(
                    connection,
                    project_id,
                    expected_revision,
                    design,
                    plan,
                    idempotency_key,
                    fingerprint,
                )
            return 201, saved

    def pending_runs(self, project_id: str) -> dict[str, Any]:
        with read_snapshot(self.workspace) as connection:
            project = self._visible(connection, project_id)
            self._pause("pending-runs")
            rows = connection.execute(
                """
                SELECT runs.plan_id, runs.run_id, runs.run_order, runs.role, runs.replicate_group,
                       runs.replicate_index, runs.replicate_count, runs.settings_json, runs.units_json,
                       runs.coded_json, runs.measure, runs.outcome_unit, runs.schedule_json
                FROM runs
                JOIN plans ON plans.plan_id = runs.plan_id
                WHERE runs.project_id = ? AND runs.bookable = 1 AND plans.owner_id = ?
                AND NOT EXISTS (
                    SELECT 1 FROM observations AS recorded
                    WHERE recorded.project_id = runs.project_id
                      AND recorded.plan_id = runs.plan_id
                      AND recorded.run_id = runs.run_id
                )
                ORDER BY plans.created_revision ASC, plans.plan_id ASC, runs.run_order ASC
                """,
                (project_id, self.owner_id),
            ).fetchall()
        return {
            "project_id": project_id,
            "revision": int(project["revision"]),
            "runs": [_pending_run(row) for row in rows],
        }

    def propose_follow_up(
        self,
        project_id: str,
        *,
        expected_revision: int,
        plan_id: str | None,
        objectives: dict[str, Any],
        optimization_config: dict[str, Any] | None,
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
    ) -> tuple[int, dict[str, Any]]:
        """Store one optimizer batch. The batch is not a pending or started run."""
        self._prepare(project_id, activity=False)
        fingerprint = request_fingerprint(method, path, body)
        replay = self._peek(project_id, idempotency_key, fingerprint)
        if replay is not None:
            return replay
        problem, plan, pending_ids, measured_count, deviations = self._proposal_problem(
            project_id,
            expected_revision,
            plan_id,
            objectives,
            optimization_config,
        )
        from ..core.optimizer.mobo_engine import run_optimization

        try:
            optimized = run_optimization(problem, device="cpu")
        except ValueError as exc:
            raise ProjectError(422, {"missing": ["optimization_config"], "reason": str(exc)}) from exc
        except RuntimeError as exc:
            raise ProjectError(
                422,
                {"reason": "optimizer could not search the saved region", "failure": "solver"},
            ) from exc
        predictions = untried_candidates(problem, list(optimized.get("predictions") or []))
        if not predictions:
            raise ProjectError(422, empty_proposal_detail(optimized))
        recipes = proposal_candidates(predictions, problem)
        with workspace_connection(self.workspace) as connection:
            with Immediate(connection) as tx:
                self._visible(connection, project_id)
                replay = self._replay(connection, idempotency_key, fingerprint)
                if replay is not None:
                    tx.cancel()
                    return replay
                saved = self._persist_proposal(
                    connection,
                    project_id,
                    expected_revision,
                    plan,
                    pending_ids,
                    measured_count,
                    recipes,
                    deviations,
                    idempotency_key,
                    fingerprint,
                )
            return 201, saved

    def book_candidate(
        self,
        project_id: str,
        proposal_id: str,
        *,
        expected_revision: int,
        candidate_id: str,
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
    ) -> tuple[int, dict[str, Any]]:
        """Insert one pending run for a stored candidate. Reading a proposal does not."""
        self._prepare(project_id, activity=False)
        fingerprint = request_fingerprint(method, path, body)
        replay = self._peek(project_id, idempotency_key, fingerprint)
        if replay is not None:
            return replay
        with workspace_connection(self.workspace) as connection:
            with Immediate(connection) as tx:
                self._visible(connection, project_id)
                replay = self._replay(connection, idempotency_key, fingerprint)
                if replay is not None:
                    tx.cancel()
                    return replay
                saved = self._persist_booking(
                    connection,
                    project_id,
                    proposal_id,
                    expected_revision,
                    candidate_id,
                    idempotency_key,
                    fingerprint,
                )
            return 201, saved

    def list_proposals(self, project_id: str) -> dict[str, Any]:
        """Return stored proposals. A booked candidate's pending flag follows the run."""
        with read_snapshot(self.workspace) as connection:
            project = self._visible(connection, project_id)
            rows = connection.execute(
                """
                SELECT response_json
                FROM proposals
                WHERE project_id = ? AND owner_id = ?
                ORDER BY commit_seq ASC, proposal_id ASC
                """,
                (project_id, self.owner_id),
            ).fetchall()
            pending = {
                (row["plan_id"], row["run_id"])
                for row in connection.execute(
                    """
                    SELECT runs.plan_id, runs.run_id
                    FROM runs
                    JOIN plans ON plans.plan_id = runs.plan_id AND plans.project_id = runs.project_id
                    WHERE runs.project_id = ? AND runs.bookable = 1 AND plans.owner_id = ?
                    AND NOT EXISTS (
                        SELECT 1 FROM observations AS recorded
                        WHERE recorded.project_id = runs.project_id
                          AND recorded.plan_id = runs.plan_id
                          AND recorded.run_id = runs.run_id
                    )
                    """,
                    (project_id, self.owner_id),
                )
            }
            proposals = []
            for row in rows:
                body = _loads(row["response_json"])
                if isinstance(body, dict):
                    plan_id = str(body.get("plan_id") or "")
                    for candidate in body.get("candidates") or []:
                        booked = candidate.get("booked_run_id") if isinstance(candidate, dict) else None
                        if booked:
                            candidate["pending"] = (plan_id, str(booked)) in pending
                proposals.append(body)
        return {
            "project_id": project_id,
            "revision": int(project["revision"]),
            "proposals": proposals,
        }

    def _proposal_problem(
        self,
        project_id: str,
        expected_revision: int,
        plan_id: str | None,
        objectives: dict[str, Any],
        optimization_config: dict[str, Any] | None,
    ) -> tuple[Any, str, list[str], int, list[dict[str, Any]]]:
        with read_snapshot(self.workspace) as connection:
            project = self._visible(connection, project_id)
            if int(project["revision"]) != expected_revision:
                raise ProjectError(
                    409,
                    {
                        "reason": "revision conflict",
                        "current_revision": int(project["revision"]),
                        "expected_revision": expected_revision,
                    },
                )
            plans = connection.execute(
                """
                SELECT plan_id, seed, design_json
                FROM plans
                WHERE project_id = ? AND owner_id = ?
                ORDER BY created_revision ASC, plan_id ASC
                """,
                (project_id, self.owner_id),
            ).fetchall()
            if plan_id is None:
                if len(plans) != 1:
                    raise ProjectError(
                        422,
                        {
                            "missing": ["plan_id"],
                            "reason": "plan_id is required when the study has more than one plan",
                        },
                    )
                chosen = plans[0]
            else:
                chosen = next((row for row in plans if row["plan_id"] == plan_id), None)
                if chosen is None:
                    raise ProjectError(404, "plan not found")
            observations = connection.execute(
                """
                SELECT run_id, measured_name, measured_value, actual_settings_json
                FROM observations
                WHERE project_id = ? AND plan_id = ?
                ORDER BY created_revision ASC, observation_id ASC
                """,
                (project_id, chosen["plan_id"]),
            ).fetchall()
            pending = connection.execute(
                """
                SELECT run_id, settings_json
                FROM runs
                WHERE project_id = ? AND plan_id = ? AND bookable = 1
                AND NOT EXISTS (
                    SELECT 1 FROM observations AS recorded
                    WHERE recorded.project_id = runs.project_id
                      AND recorded.plan_id = runs.plan_id
                      AND recorded.run_id = runs.run_id
                )
                ORDER BY run_order ASC
                """,
                (project_id, chosen["plan_id"]),
            ).fetchall()
        observed = [
            {
                "run_id": row["run_id"],
                "measured_name": row["measured_name"],
                "measured_value": row["measured_value"],
                "actual_settings": _loads(row["actual_settings_json"]),
            }
            for row in observations
        ]
        problem = build_problem(
            design=_loads(chosen["design_json"]),
            seed=None if chosen["seed"] is None else int(chosen["seed"]),
            observations=observed,
            pending=[{"run_id": row["run_id"], "settings": _loads(row["settings_json"])} for row in pending],
            objectives=objectives,
            optimization_config=optimization_config,
        )
        return (
            problem,
            chosen["plan_id"],
            [row["run_id"] for row in pending],
            len(problem.dataset["X"]),
            measurement_deviations(problem, observed),
        )

    def freeze_forecast(
        self,
        project_id: str,
        *,
        expected_revision: int,
        plan_id: str,
        run_id: str,
        booked_settings: dict[str, Any],
        context: dict[str, Any],
        content: dict[str, Any],
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
    ) -> tuple[int, dict[str, Any]]:
        self._prepare(project_id, activity=False)
        fingerprint = request_fingerprint(method, path, body)
        replay = self._peek(project_id, idempotency_key, fingerprint)
        if replay is not None:
            return replay
        with workspace_connection(self.workspace) as connection, Immediate(connection) as tx:
            self._visible(connection, project_id)
            replay = self._replay(connection, idempotency_key, fingerprint)
            if replay is not None:
                tx.cancel()
                return replay
            saved = self._persist_forecast(
                connection,
                project_id,
                expected_revision,
                plan_id,
                run_id,
                booked_settings,
                context,
                content,
                idempotency_key,
                fingerprint,
                body,
            )
        return 201, saved

    def list_forecasts(
        self,
        project_id: str,
        *,
        plan_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        clauses = ["project_id = ?", "owner_id = ?"]
        params: list[Any] = [project_id, self.owner_id]
        if plan_id:
            clauses.append("plan_id = ?")
            params.append(plan_id)
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        with read_snapshot(self.workspace) as connection:
            project = self._visible(connection, project_id)
            rows = connection.execute(
                f"""
                SELECT forecast_id, project_id, plan_id, run_id, commit_seq, frozen_at, digest,
                       booked_settings_json, context_json, content_json, outcome_measure, outcome_unit,
                       sealed_json
                FROM forecasts
                WHERE {" AND ".join(clauses)}
                ORDER BY commit_seq ASC, forecast_id ASC
                """,
                params,
            ).fetchall()
        return {
            "project_id": project_id,
            "revision": int(project["revision"]),
            "forecasts": [_forecast_fields(row) for row in rows],
        }

    def record_observation(
        self,
        project_id: str,
        *,
        expected_revision: int,
        plan_id: str,
        run_id: str,
        actual_settings: dict[str, Any],
        measured_name: str,
        measured_value: float,
        units: str,
        measured_at: str,
        source: str,
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
        supplemental: list[dict[str, Any]] | None = None,
        missing_settings: list[str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        fingerprint = request_fingerprint(method, path, body)
        replay = self._peek(project_id, idempotency_key, fingerprint)
        if replay is not None:
            return replay
        removed = False
        with workspace_connection(self.workspace) as connection, Immediate(connection) as tx:
            project = self._visible(connection, project_id)
            replay = self._replay(connection, idempotency_key, fingerprint)
            if replay is not None and is_due(project["expires_at"], _now()):
                delete_project_rows(connection, project_id)
                removed = True
            elif replay is not None:
                tx.cancel()
                return replay
            else:
                saved = self._persist_observation(
                    connection,
                    project_id,
                    expected_revision,
                    plan_id,
                    run_id,
                    actual_settings,
                    measured_name,
                    measured_value,
                    units,
                    measured_at,
                    source,
                    idempotency_key,
                    fingerprint,
                    supplemental=supplemental,
                    missing_settings=missing_settings,
                )
        if removed:
            discard_managed_dir(self.workspace, project_id)
            raise ProjectError(404, "project not found")
        return 201, saved

    def list_observations(
        self,
        project_id: str,
        *,
        plan_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        clauses = ["project_id = ?", "owner_id = ?"]
        params: list[Any] = [project_id, self.owner_id]
        if plan_id:
            clauses.append("plan_id = ?")
            params.append(plan_id)
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        with read_snapshot(self.workspace) as connection:
            project = self._visible(connection, project_id)
            rows = connection.execute(
                f"""
                SELECT observation_id, project_id, plan_id, run_id, created_revision,
                       measured_name, measured_value, units, measured_at, source,
                       actual_settings_json, planned_settings_json, supplemental_json,
                       missing_settings_json, recorded_at
                FROM observations
                WHERE {" AND ".join(clauses)}
                """,
                params,
            ).fetchall()
        ordered = sorted(rows, key=lambda row: (measured_instant(str(row["measured_at"])), str(row["observation_id"])))
        return {
            "project_id": project_id,
            "revision": int(project["revision"]),
            "observations": [_observation_fields(row) for row in ordered],
        }

    def export_study(
        self,
        project_id: str,
        *,
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
    ) -> tuple[int, dict[str, Any]]:
        self._prepare(project_id, activity=False)
        fingerprint = request_fingerprint(method, path, body)
        status, exported = export_bundle(self, project_id, idempotency_key=idempotency_key, fingerprint=fingerprint)
        if status == 201:
            ensure_managed_dir(self.workspace, project_id)
        return status, exported

    def extend_retention(
        self,
        project_id: str,
        expected_measurement_at: str,
        *,
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
    ) -> tuple[int, dict[str, Any]]:
        self._prepare(project_id, activity=False)
        fingerprint = request_fingerprint(method, path, body)
        replay = self._peek(project_id, idempotency_key, fingerprint)
        if replay is not None:
            return replay
        with workspace_connection(self.workspace) as connection, Immediate(connection) as tx:
            project = self._visible(connection, project_id)
            replay = self._replay(connection, idempotency_key, fingerprint)
            if replay is not None:
                tx.cancel()
                return replay
            if self._outstanding(connection, project_id) == 0:
                raise ProjectError(422, "retention extension requires an outstanding run")
            stamp = _now()
            expiry = later_expiry(project["expires_at"], stamp, expected_measurement_at)
            connection.execute(
                """
                UPDATE projects SET updated_at = ?, expires_at = ?
                WHERE project_id = ? AND owner_id = ?
                """,
                (stamp, expiry, project_id, self.owner_id),
            )
            saved = {
                "project_id": project_id,
                "revision": int(project["revision"]),
                "updated_at": stamp,
                "expires_at": expiry,
            }
            self._bind(connection, idempotency_key, fingerprint, saved, stamp)
        return 201, saved

    def import_study(
        self,
        bundle_directory: str,
        *,
        idempotency_key: str,
        method: str,
        path: str,
        body: object,
    ) -> tuple[int, dict[str, Any]]:
        fingerprint = request_fingerprint(method, path, body)
        return import_bundle(
            self,
            bundle_directory,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
        )

    def _pause(self, stage: str) -> None:
        if self.read_barrier is not None:
            self.read_barrier(stage)

    def _pause_write(self, stage: str) -> None:
        if self.write_barrier is not None:
            self.write_barrier(stage)

    def _prepare(self, project_id: str, *, activity: bool) -> None:
        """Drop a due study before its acknowledgement can be replayed. Open also refreshes the window."""
        with read_snapshot(self.workspace) as connection:
            row = self._visible(connection, project_id)
            due = is_due(row["expires_at"], _now())
        if not due and not activity:
            return
        removed = False
        with workspace_connection(self.workspace) as connection, Immediate(connection):
            current = self._visible(connection, project_id)
            stamp = _now()
            if is_due(current["expires_at"], stamp):
                delete_project_rows(connection, project_id)
                removed = True
            elif activity:
                expiry = later_expiry(current["expires_at"], stamp)
                connection.execute(
                    """
                    UPDATE projects SET updated_at = ?, expires_at = ?
                    WHERE project_id = ? AND owner_id = ?
                    """,
                    (stamp, expiry, project_id, self.owner_id),
                )
        if removed:
            discard_managed_dir(self.workspace, project_id)
            raise ProjectError(404, "project not found")

    def _stored_expiry(self, connection: sqlite3.Connection, project_id: str) -> str | None:
        row = connection.execute(
            "SELECT expires_at FROM projects WHERE project_id = ? AND owner_id = ?",
            (project_id, self.owner_id),
        ).fetchone()
        if row is None:
            return None
        return row["expires_at"]

    def _lifecycle_rejected(self, connection: sqlite3.Connection, project_id: str, stored: str | None) -> bool:
        if not stored:
            return False
        row = connection.execute(
            "SELECT lifecycle_id FROM projects WHERE project_id = ? AND owner_id = ?",
            (project_id, self.owner_id),
        ).fetchone()
        if row is None or not row["lifecycle_id"]:
            return False
        return str(row["lifecycle_id"]) != stored

    def _project_exists(self, connection: sqlite3.Connection, project_id: str) -> bool:
        row = connection.execute(
            "SELECT 1 FROM projects WHERE project_id = ? AND owner_id = ?",
            (project_id, self.owner_id),
        ).fetchone()
        return row is not None

    def _outstanding(self, connection: sqlite3.Connection, project_id: str) -> int:
        row = connection.execute(
            """
            SELECT COUNT(*) AS n FROM runs
            WHERE project_id = ? AND bookable = 1
            AND NOT EXISTS (
                SELECT 1 FROM observations AS recorded
                WHERE recorded.project_id = runs.project_id
                  AND recorded.plan_id = runs.plan_id
                  AND recorded.run_id = runs.run_id
            )
            """,
            (project_id,),
        ).fetchone()
        return int(row["n"])

    def note_activity(self, connection: sqlite3.Connection, project_id: str) -> None:
        stamp = _now()
        expiry = later_expiry(self._stored_expiry(connection, project_id), stamp)
        connection.execute(
            """
            UPDATE projects SET updated_at = ?, expires_at = ?
            WHERE project_id = ? AND owner_id = ?
            """,
            (stamp, expiry, project_id, self.owner_id),
        )

    def _peek(
        self,
        project_id: str,
        idempotency_key: str,
        fingerprint: str,
    ) -> tuple[int, dict[str, Any]] | None:
        with read_snapshot(self.workspace) as connection:
            project = self._visible(connection, project_id)
            if is_due(project["expires_at"], _now()):
                return None
            return self._replay(connection, idempotency_key, fingerprint)

    def _visible(self, connection: sqlite3.Connection, project_id: str) -> sqlite3.Row:
        row = connection.execute(
            """
            SELECT project_id, owner_id, title, decision, revision, created_at, updated_at, expires_at
            FROM projects
            WHERE project_id = ? AND owner_id = ?
            """,
            (project_id, self.owner_id),
        ).fetchone()
        if row is None:
            raise ProjectError(404, "project not found")
        return row

    def _replay(
        self,
        connection: sqlite3.Connection,
        idempotency_key: str,
        fingerprint: str,
    ) -> tuple[int, dict[str, Any]] | None:
        row = connection.execute(
            """
            SELECT fingerprint, status_code, response_json, project_id, lifecycle_id
            FROM idempotency
            WHERE owner_id = ? AND idempotency_key = ?
            """,
            (self.owner_id, idempotency_key),
        ).fetchone()
        if row is None:
            return None
        if row["fingerprint"] != fingerprint:
            raise ProjectError(
                409,
                {"reason": "idempotency conflict", "idempotency_key": idempotency_key},
            )
        body = _loads(row["response_json"])
        project_id = row["project_id"] or (body.get("project_id") if isinstance(body, dict) else None)
        if project_id is not None and not self._project_exists(connection, str(project_id)):
            raise ProjectError(404, "project not found")
        if project_id is not None and self._lifecycle_rejected(connection, str(project_id), row["lifecycle_id"]):
            raise ProjectError(409, {"reason": "expired request", "idempotency_key": idempotency_key})
        if int(row["status_code"]) != 201:
            raise ProjectError(409, {"reason": "expired request", "idempotency_key": idempotency_key})
        return 201, body

    def _insert_project(
        self,
        connection: sqlite3.Connection,
        title: str,
        decision: str,
        idempotency_key: str,
        fingerprint: str,
    ) -> dict[str, Any]:
        stamp = _now()
        project_id = self._unused_id(connection, "projects", "project_id", "prj_")
        expires_at = later_expiry(None, stamp)
        lifecycle_id = "lc_" + secrets.token_hex(8)
        connection.execute(
            """
            INSERT INTO projects (
                project_id, owner_id, title, decision, revision, created_at, updated_at,
                expires_at, lifecycle_id
            ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)
            """,
            (project_id, self.owner_id, title, decision, stamp, stamp, expires_at, lifecycle_id),
        )
        body = {
            "project_id": project_id,
            "revision": 1,
            "owner_id": self.owner_id,
            "title": title,
            "decision": decision,
            "created_at": stamp,
            "updated_at": stamp,
            "expires_at": expires_at,
        }
        self._bind(connection, idempotency_key, fingerprint, body, stamp)
        return body

    def _persist_plan(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        expected_revision: int,
        design: dict[str, Any],
        plan: dict[str, Any],
        idempotency_key: str,
        fingerprint: str,
    ) -> dict[str, Any]:
        stamp = _now()
        expiry = later_expiry(self._stored_expiry(connection, project_id), stamp)
        updated = connection.execute(
            """
            UPDATE projects
            SET revision = revision + 1, updated_at = ?, expires_at = ?
            WHERE project_id = ? AND owner_id = ? AND revision = ?
            """,
            (stamp, expiry, project_id, self.owner_id, expected_revision),
        )
        if updated.rowcount != 1:
            current = connection.execute(
                "SELECT revision FROM projects WHERE project_id = ? AND owner_id = ?",
                (project_id, self.owner_id),
            ).fetchone()
            if current is None:
                raise ProjectError(404, "project not found")
            raise ProjectError(
                409,
                {
                    "reason": "revision conflict",
                    "current_revision": int(current["revision"]),
                    "expected_revision": expected_revision,
                },
            )
        revision = expected_revision + 1
        plan_id = self._unused_id(connection, "plans", "plan_id", "pln_")
        sheet = list(plan.get("run_sheet") or [])
        status = str(plan.get("status") or "")
        bookable = status == "ready"
        seed = (plan.get("diagnostics") or {}).get("seed")
        connection.execute(
            """
            INSERT INTO plans (
                plan_id, project_id, owner_id, status, software_version, seed,
                design_json, plan_json, created_at, created_revision
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                plan_id,
                project_id,
                self.owner_id,
                status,
                SOFTWARE_VERSION,
                None if seed is None else int(seed),
                canonical_json(design),
                canonical_json(plan),
                stamp,
                revision,
            ),
        )
        connection.executemany(
            """
            INSERT INTO runs (
                project_id, plan_id, run_id, run_order, role, replicate_group,
                replicate_index, replicate_count, settings_json, units_json, coded_json,
                measure, outcome_unit, bookable, schedule_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [_stored_run(project_id, plan_id, row, bookable) for row in sheet],
        )
        run_ids = [_physical_run_id(row) for row in sheet]
        body = {
            "project_id": project_id,
            "plan_id": plan_id,
            "revision": revision,
            "software_version": SOFTWARE_VERSION,
            "status": status,
            "run_ids": run_ids,
            "pending_run_ids": run_ids if bookable else [],
            "plan": plan,
        }
        self._bind(connection, idempotency_key, fingerprint, body, stamp)
        return body

    def _persist_forecast(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        expected_revision: int,
        plan_id: str,
        run_id: str,
        booked_settings: dict[str, Any],
        context: dict[str, Any],
        content: dict[str, Any],
        idempotency_key: str,
        fingerprint: str,
        body: object,
    ) -> dict[str, Any]:
        run = connection.execute(
            """
            SELECT runs.settings_json, runs.measure, runs.outcome_unit
            FROM runs
            JOIN plans ON plans.plan_id = runs.plan_id AND plans.project_id = runs.project_id
            WHERE runs.project_id = ? AND runs.plan_id = ? AND runs.run_id = ? AND plans.owner_id = ?
            """,
            (project_id, plan_id, run_id, self.owner_id),
        ).fetchone()
        if run is None:
            raise ProjectError(404, "run not found")
        planned = _loads(run["settings_json"])
        if not _settings_match(booked_settings, planned):
            raise ProjectError(422, "booked_settings must match the planned settings")
        outcome_unit = run["outcome_unit"]
        if outcome_unit and content.get("unit") != outcome_unit:
            raise ProjectError(422, "content.unit must match the planned outcome unit")
        measured = connection.execute(
            """
            SELECT 1 FROM observations
            WHERE project_id = ? AND plan_id = ? AND run_id = ?
            """,
            (project_id, plan_id, run_id),
        ).fetchone()
        if measured is not None:
            raise ProjectError(409, {"reason": "forecast after measurement"})
        existing = connection.execute(
            """
            SELECT forecast_id FROM forecasts
            WHERE project_id = ? AND plan_id = ? AND run_id = ?
            """,
            (project_id, plan_id, run_id),
        ).fetchone()
        if existing is not None:
            raise ProjectError(409, {"reason": "forecast conflict", "forecast_id": existing["forecast_id"]})
        stamp = _now()
        expiry = later_expiry(self._stored_expiry(connection, project_id), stamp)
        updated = connection.execute(
            """
            UPDATE projects
            SET revision = revision + 1, updated_at = ?, expires_at = ?
            WHERE project_id = ? AND owner_id = ? AND revision = ?
            """,
            (stamp, expiry, project_id, self.owner_id, expected_revision),
        )
        if updated.rowcount != 1:
            current = connection.execute(
                "SELECT revision FROM projects WHERE project_id = ? AND owner_id = ?",
                (project_id, self.owner_id),
            ).fetchone()
            if current is None:
                raise ProjectError(404, "project not found")
            raise ProjectError(
                409,
                {
                    "reason": "revision conflict",
                    "current_revision": int(current["revision"]),
                    "expected_revision": expected_revision,
                },
            )
        revision = expected_revision + 1
        forecast_id = self._unused_id(connection, "forecasts", "forecast_id", "fct_")
        outcome = {"measure": run["measure"], "unit": outcome_unit}
        sealed = {
            "version": 1,
            "project_id": project_id,
            "plan_id": plan_id,
            "run_id": run_id,
            "outcome": outcome,
            "booked_settings": booked_settings,
            "context": context,
            "content": content,
        }
        digest = body_digest(sealed)
        connection.execute(
            """
            INSERT INTO forecasts (
                forecast_id, project_id, plan_id, run_id, owner_id, commit_seq, frozen_at, digest,
                booked_settings_json, context_json, content_json, outcome_measure, outcome_unit,
                sealed_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                forecast_id,
                project_id,
                plan_id,
                run_id,
                self.owner_id,
                revision,
                stamp,
                digest,
                canonical_json(booked_settings),
                canonical_json(context),
                canonical_json(content),
                run["measure"],
                outcome_unit,
                canonical_json(sealed),
            ),
        )
        saved = {
            "forecast_id": forecast_id,
            "project_id": project_id,
            "plan_id": plan_id,
            "run_id": run_id,
            "revision": revision,
            "commit_seq": revision,
            "frozen_at": stamp,
            "digest": digest,
            "sealed": sealed,
            "booked_settings": booked_settings,
            "context": context,
            "content": content,
            "outcome": outcome,
        }
        self._bind(connection, idempotency_key, fingerprint, saved, stamp)
        self._pause_write("forecast-recorded")
        return saved

    def _persist_booking(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        proposal_id: str,
        expected_revision: int,
        candidate_id: str,
        idempotency_key: str,
        fingerprint: str,
    ) -> dict[str, Any]:
        proposal = connection.execute(
            """
            SELECT plan_id, response_json FROM proposals
            WHERE proposal_id = ? AND project_id = ? AND owner_id = ?
            """,
            (proposal_id, project_id, self.owner_id),
        ).fetchone()
        if proposal is None:
            raise ProjectError(404, "proposal not found")
        saved = _loads(proposal["response_json"])
        chosen = next(
            (row for row in saved.get("candidates") or [] if row.get("candidate_id") == candidate_id),
            None,
        )
        if not isinstance(chosen, dict):
            raise ProjectError(404, "candidate not found")
        current = connection.execute(
            "SELECT revision FROM projects WHERE project_id = ? AND owner_id = ?",
            (project_id, self.owner_id),
        ).fetchone()
        if current is None:
            raise ProjectError(404, "project not found")
        if int(current["revision"]) != expected_revision:
            raise ProjectError(
                409,
                {
                    "reason": "revision conflict",
                    "current_revision": int(current["revision"]),
                    "expected_revision": expected_revision,
                },
            )
        if chosen.get("booked_run_id"):
            raise ProjectError(
                409,
                {
                    "reason": "candidate already booked",
                    "candidate_id": candidate_id,
                    "run_id": chosen["booked_run_id"],
                },
            )
        plan = connection.execute(
            """
            SELECT design_json FROM plans
            WHERE plan_id = ? AND project_id = ? AND owner_id = ?
            """,
            (proposal["plan_id"], project_id, self.owner_id),
        ).fetchone()
        if plan is None:
            raise ProjectError(404, "plan not found")
        parameters = list((_loads(plan["design_json"]).get("search_space") or {}).get("parameters") or [])
        names = [str(parameter.get("name")) for parameter in parameters]
        settings = dict(chosen.get("settings") or {})
        if not names or set(settings) != set(names):
            raise ProjectError(
                422,
                {"reason": "candidate settings do not match the saved plan", "settings": settings},
            )
        if _setting_occupied(connection, project_id, self.owner_id, parameters, settings):
            raise ProjectError(422, {"reason": "saved setting is occupied", "settings": settings})
        example = connection.execute(
            """
            SELECT measure, outcome_unit FROM runs
            WHERE project_id = ? AND plan_id = ?
            ORDER BY run_order ASC LIMIT 1
            """,
            (project_id, proposal["plan_id"]),
        ).fetchone()
        units = {str(parameter["name"]): str(parameter.get("unit") or "") for parameter in parameters}
        existing = connection.execute(
            "SELECT run_id, run_order FROM runs WHERE project_id = ? AND plan_id = ?",
            (project_id, proposal["plan_id"]),
        ).fetchall()
        run_id = _next_label([str(row["run_id"]) for row in existing])
        run_order = max((int(row["run_order"]) for row in existing), default=0) + 1
        stamp = _now()
        expiry = later_expiry(self._stored_expiry(connection, project_id), stamp)
        updated = connection.execute(
            """
            UPDATE projects
            SET revision = revision + 1, updated_at = ?, expires_at = ?
            WHERE project_id = ? AND owner_id = ? AND revision = ?
            """,
            (stamp, expiry, project_id, self.owner_id, expected_revision),
        )
        if updated.rowcount != 1:
            raise ProjectError(
                409,
                {
                    "reason": "revision conflict",
                    "current_revision": int(current["revision"]),
                    "expected_revision": expected_revision,
                },
            )
        revision = expected_revision + 1
        connection.execute(
            """
            INSERT INTO runs (
                project_id, plan_id, run_id, run_order, role, replicate_group,
                replicate_index, replicate_count, settings_json, units_json, coded_json,
                measure, outcome_unit, bookable, schedule_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            _stored_run(
                project_id,
                str(proposal["plan_id"]),
                {
                    "run_id": run_id,
                    "run_order": run_order,
                    "role": "follow_up",
                    "replicate_group": "follow_up",
                    "replicate_index": 1,
                    "replicate_count": 1,
                    "settings": settings,
                    "units": units,
                    "coded": {},
                    "measure": None if example is None else example["measure"],
                    "outcome_unit": None if example is None else example["outcome_unit"],
                },
                True,
            ),
        )
        chosen["pending"] = True
        chosen["booked_run_id"] = run_id
        connection.execute(
            """
            UPDATE proposals SET response_json = ?
            WHERE proposal_id = ? AND project_id = ? AND owner_id = ?
            """,
            (canonical_json(saved), proposal_id, project_id, self.owner_id),
        )
        body = {
            "project_id": project_id,
            "plan_id": proposal["plan_id"],
            "proposal_id": proposal_id,
            "candidate_id": candidate_id,
            "run_id": run_id,
            "revision": revision,
            "pending": True,
            "settings": settings,
            "units": units,
            "measure": None if example is None else example["measure"],
            "outcome_unit": None if example is None else example["outcome_unit"],
            "predicted_objectives": list(chosen.get("predicted_objectives") or []),
        }
        self._bind(connection, idempotency_key, fingerprint, body, stamp)
        return body

    def _persist_proposal(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        expected_revision: int,
        plan_id: str,
        pending_ids: list[str],
        measured_count: int,
        recipes: list[dict[str, Any]],
        deviations: list[dict[str, Any]],
        idempotency_key: str,
        fingerprint: str,
    ) -> dict[str, Any]:
        stamp = _now()
        expiry = later_expiry(self._stored_expiry(connection, project_id), stamp)
        updated = connection.execute(
            """
            UPDATE projects
            SET revision = revision + 1, updated_at = ?, expires_at = ?
            WHERE project_id = ? AND owner_id = ? AND revision = ?
            """,
            (stamp, expiry, project_id, self.owner_id, expected_revision),
        )
        if updated.rowcount != 1:
            current = connection.execute(
                "SELECT revision FROM projects WHERE project_id = ? AND owner_id = ?",
                (project_id, self.owner_id),
            ).fetchone()
            if current is None:
                raise ProjectError(404, "project not found")
            raise ProjectError(
                409,
                {
                    "reason": "revision conflict",
                    "current_revision": int(current["revision"]),
                    "expected_revision": expected_revision,
                },
            )
        revision = expected_revision + 1
        proposal_id = self._unused_id(connection, "proposals", "proposal_id", "prp_")
        candidates = []
        for index, recipe in enumerate(recipes, start=1):
            candidates.append(
                {
                    "candidate_id": _new_id("cnd_"),
                    "run_id": f"S{index:02d}",
                    "settings": recipe["settings"],
                    "predicted_objectives": recipe["predicted_objectives"],
                    "started": False,
                    "pending": False,
                }
            )
        saved = {
            "proposal_id": proposal_id,
            "project_id": project_id,
            "plan_id": plan_id,
            "revision": revision,
            "commit_seq": revision,
            "proposed_at": stamp,
            "status": "proposed",
            "started": False,
            "pending": False,
            "becomes_pending": BECOMES_PENDING,
            "candidates": candidates,
            "pending_run_ids": pending_ids,
            "measured_count": measured_count,
            "measured_deviations": deviations,
        }
        connection.execute(
            """
            INSERT INTO proposals (
                proposal_id, project_id, plan_id, owner_id, commit_seq, proposed_at, response_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                proposal_id,
                project_id,
                plan_id,
                self.owner_id,
                revision,
                stamp,
                canonical_json(saved),
            ),
        )
        self._bind(connection, idempotency_key, fingerprint, saved, stamp)
        return saved

    def _persist_observation(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        expected_revision: int,
        plan_id: str,
        run_id: str,
        actual_settings: dict[str, Any],
        measured_name: str,
        measured_value: float,
        units: str,
        measured_at: str,
        source: str,
        idempotency_key: str,
        fingerprint: str,
        supplemental: list[dict[str, Any]] | None = None,
        missing_settings: list[str] | None = None,
    ) -> dict[str, Any]:
        run = connection.execute(
            """
            SELECT runs.settings_json, runs.outcome_unit
            FROM runs
            JOIN plans ON plans.plan_id = runs.plan_id AND plans.project_id = runs.project_id
            WHERE runs.project_id = ? AND runs.plan_id = ? AND runs.run_id = ? AND plans.owner_id = ?
            """,
            (project_id, plan_id, run_id, self.owner_id),
        ).fetchone()
        if run is None:
            raise ProjectError(404, "run not found")
        if (
            isinstance(measured_value, bool)
            or not isinstance(measured_value, (int, float))
            or not math.isfinite(measured_value)
        ):
            raise ProjectError(422, "measured_value must be a finite number")
        planned = _loads(run["settings_json"])
        missing = list(missing_settings or [])
        if any(name not in planned for name in missing):
            raise ProjectError(422, "missing_settings must name planned factors")
        if any(name in actual_settings for name in missing):
            raise ProjectError(422, "missing_settings names a supplied factor")
        if set(actual_settings) != set(planned) - set(missing):
            raise ProjectError(422, "actual_settings must match the planned factor names")
        evidence = _supplemental_rows(supplemental)
        for value in actual_settings.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ProjectError(422, "actual_settings values must be finite numbers")
        declared = run["outcome_unit"]
        if declared and units != declared:
            raise ProjectError(422, "units must match the planned outcome unit")
        stamp = _now()
        expiry = later_expiry(self._stored_expiry(connection, project_id), stamp)
        updated = connection.execute(
            """
            UPDATE projects
            SET revision = revision + 1, updated_at = ?, expires_at = ?
            WHERE project_id = ? AND owner_id = ? AND revision = ?
            """,
            (stamp, expiry, project_id, self.owner_id, expected_revision),
        )
        if updated.rowcount != 1:
            current = connection.execute(
                "SELECT revision FROM projects WHERE project_id = ? AND owner_id = ?",
                (project_id, self.owner_id),
            ).fetchone()
            if current is None:
                raise ProjectError(404, "project not found")
            raise ProjectError(
                409,
                {
                    "reason": "revision conflict",
                    "current_revision": int(current["revision"]),
                    "expected_revision": expected_revision,
                },
            )
        revision = expected_revision + 1
        observation_id = self._unused_id(connection, "observations", "observation_id", "obs_")
        connection.execute(
            """
            INSERT INTO observations (
                observation_id, project_id, plan_id, run_id, owner_id, measured_name, measured_value,
                units, measured_at, source, actual_settings_json, planned_settings_json, created_revision,
                supplemental_json, missing_settings_json, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                observation_id,
                project_id,
                plan_id,
                run_id,
                self.owner_id,
                measured_name,
                measured_value,
                units,
                measured_at,
                source,
                canonical_json(actual_settings),
                canonical_json(planned),
                revision,
                None if not evidence else canonical_json(evidence),
                None if not missing else canonical_json(missing),
                stamp,
            ),
        )
        body = {
            "observation_id": observation_id,
            "project_id": project_id,
            "plan_id": plan_id,
            "run_id": run_id,
            "revision": revision,
            "commit_seq": revision,
            "measured_name": measured_name,
            "measured_value": measured_value,
            "units": units,
            "measured_at": measured_at,
            "recorded_at": stamp,
            "source": source,
            "actual_settings": actual_settings,
            "planned_settings": planned,
        }
        if evidence:
            body["supplemental"] = evidence
        if missing:
            body["missing_settings"] = missing
        self._bind(connection, idempotency_key, fingerprint, body, stamp)
        self._pause_write("observation-recorded")
        return body

    def _bind(
        self,
        connection: sqlite3.Connection,
        idempotency_key: str,
        fingerprint: str,
        body: dict[str, Any],
        stamp: str,
    ) -> None:
        project_id = body.get("project_id")
        lifecycle_id = None
        if project_id:
            found = connection.execute(
                "SELECT lifecycle_id FROM projects WHERE project_id = ? AND owner_id = ?",
                (project_id, self.owner_id),
            ).fetchone()
            if found is not None:
                lifecycle_id = found["lifecycle_id"]
        connection.execute(
            """
            INSERT INTO idempotency (
                owner_id, idempotency_key, fingerprint, status_code, response_json, created_at,
                project_id, lifecycle_id
            ) VALUES (?, ?, ?, 201, ?, ?, ?, ?)
            """,
            (
                self.owner_id,
                idempotency_key,
                fingerprint,
                canonical_json(body),
                stamp,
                project_id,
                lifecycle_id,
            ),
        )

    def _unused_id(self, connection: sqlite3.Connection, table: str, column: str, prefix: str) -> str:
        for _ in range(5):
            candidate = _new_id(prefix)
            found = connection.execute(
                f"SELECT 1 FROM {table} WHERE {column} = ?",
                (candidate,),
            ).fetchone()
            if found is None:
                return candidate
        raise ProjectError(503, "project workspace is unavailable")


def _project_fields(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "project_id": row["project_id"],
        "revision": int(row["revision"]),
        "owner_id": row["owner_id"],
        "title": row["title"],
        "decision": row["decision"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "expires_at": row["expires_at"],
    }


def _observation_fields(row: sqlite3.Row) -> dict[str, Any]:
    revision = int(row["created_revision"])
    body = {
        "observation_id": row["observation_id"],
        "project_id": row["project_id"],
        "plan_id": row["plan_id"],
        "run_id": row["run_id"],
        "revision": revision,
        "commit_seq": revision,
        "measured_name": row["measured_name"],
        "measured_value": row["measured_value"],
        "units": row["units"],
        "measured_at": row["measured_at"],
        "source": row["source"],
        "actual_settings": _loads(row["actual_settings_json"]),
        "planned_settings": _loads(row["planned_settings_json"]),
    }
    if row["recorded_at"]:
        body["recorded_at"] = row["recorded_at"]
    supplemental = _optional_json(row, "supplemental_json")
    if supplemental:
        body["supplemental"] = supplemental
    missing = _optional_json(row, "missing_settings_json")
    if missing:
        body["missing_settings"] = missing
    return body


def _optional_json(row: sqlite3.Row, column: str) -> Any:
    raw = row[column]
    if raw in (None, ""):
        return None
    return _loads(raw)


def _supplemental_rows(rows: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not rows:
        return []
    cleaned = []
    for row in rows:
        name = row.get("name")
        value = row.get("value")
        unit = row.get("unit")
        source = row.get("source")
        if not isinstance(name, str) or not name:
            raise ProjectError(422, "supplemental evidence needs a name")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ProjectError(422, "supplemental evidence needs a finite value")
        if not isinstance(unit, str) or not unit or not isinstance(source, str) or not source:
            raise ProjectError(422, "supplemental evidence needs a unit and source")
        cleaned.append({"name": name, "value": value, "unit": unit, "source": source})
    return cleaned


def body_digest(body: object) -> str:
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def _settings_match(booked: dict[str, Any], planned: dict[str, Any]) -> bool:
    if set(booked) != set(planned):
        return False
    for name, value in booked.items():
        other = planned[name]
        if isinstance(value, bool) or isinstance(other, bool):
            return False
        if not isinstance(value, (int, float)) or not isinstance(other, (int, float)):
            return False
        if float(value) != float(other):
            return False
    return True


def _forecast_fields(row: sqlite3.Row) -> dict[str, Any]:
    commit = int(row["commit_seq"])
    body = {
        "forecast_id": row["forecast_id"],
        "project_id": row["project_id"],
        "plan_id": row["plan_id"],
        "run_id": row["run_id"],
        "revision": commit,
        "commit_seq": commit,
        "frozen_at": row["frozen_at"],
        "digest": row["digest"],
        "booked_settings": _loads(row["booked_settings_json"]),
        "context": _loads(row["context_json"]),
        "content": _loads(row["content_json"]),
        "outcome": {"measure": row["outcome_measure"], "unit": row["outcome_unit"]},
    }
    if row["sealed_json"]:
        body["sealed"] = _loads(row["sealed_json"])
    return body


def _next_label(run_ids: list[str]) -> str:
    numbers = [int(run_id[1:]) for run_id in run_ids if run_id.startswith("R") and run_id[1:].isdigit()]
    return f"R{max(numbers, default=0) + 1:02d}"


def _setting_occupied(
    connection: sqlite3.Connection,
    project_id: str,
    owner_id: str,
    parameters: list[dict[str, Any]],
    settings: dict[str, Any],
) -> bool:
    rows: list[object] = []
    observed = connection.execute(
        """
        SELECT actual_settings_json FROM observations
        WHERE project_id = ? AND owner_id = ?
        """,
        (project_id, owner_id),
    )
    rows.extend(_loads(row["actual_settings_json"]) for row in observed)
    pending = connection.execute(
        """
        SELECT runs.settings_json
        FROM runs
        JOIN plans ON plans.plan_id = runs.plan_id AND plans.project_id = runs.project_id
        WHERE runs.project_id = ? AND runs.bookable = 1 AND plans.owner_id = ?
        AND NOT EXISTS (
            SELECT 1 FROM observations AS recorded
            WHERE recorded.project_id = runs.project_id
              AND recorded.plan_id = runs.plan_id
              AND recorded.run_id = runs.run_id
        )
        """,
        (project_id, owner_id),
    )
    rows.extend(_loads(row["settings_json"]) for row in pending)
    return any(isinstance(row, dict) and same_setting(parameters, settings, row) for row in rows)


def _pending_run(row: sqlite3.Row) -> dict[str, Any]:
    plan_id = row["plan_id"]
    run_id = row["run_id"]
    body = {
        "plan_id": plan_id,
        "run_id": run_id,
        "physical_run_id": f"{plan_id}:{run_id}",
        "status": "pending",
        "run_order": int(row["run_order"]),
        "role": row["role"],
        "replicate_group": row["replicate_group"],
        "replicate_index": int(row["replicate_index"]),
        "replicate_count": int(row["replicate_count"]),
        "settings": _loads(row["settings_json"]),
        "units": _loads(row["units_json"]),
        "coded": _loads(row["coded_json"]),
        "measure": row["measure"],
        "outcome_unit": row["outcome_unit"],
    }
    raw = row["schedule_json"]
    if raw:
        schedule = _loads(raw)
        for key in ("day_id", "cycle_id", "panel_id", "stage", "position_within_cycle", "block"):
            if key in schedule:
                body[key] = schedule[key]
    return body


def _physical_run_id(row: dict[str, Any]) -> str:
    if "panel_id" in row:
        return str(row["panel_id"])
    return str(row["run_id"])


def _stored_run(project_id: str, plan_id: str, row: dict[str, Any], bookable: bool) -> tuple[Any, ...]:
    panel = "panel_id" in row
    if panel:
        schedule = {
            "day_id": row.get("day_id"),
            "cycle_id": row.get("cycle_id"),
            "panel_id": row["panel_id"],
            "stage": row.get("stage"),
            "position_within_cycle": row.get("position_within_cycle"),
            "block": row.get("block"),
        }
        replicate_group = str(row.get("day_id") or "")
        replicate_index = int(row.get("position_within_cycle") or 0)
        replicate_count = 2
        coded: object = {}
        schedule_json: str | None = canonical_json(schedule)
    else:
        replicate_group = row["replicate_group"]
        replicate_index = int(row["replicate_index"])
        replicate_count = int(row["replicate_count"])
        coded = row["coded"]
        schedule_json = None
    return (
        project_id,
        plan_id,
        _physical_run_id(row),
        int(row["run_order"]),
        row["role"],
        replicate_group,
        replicate_index,
        replicate_count,
        canonical_json(row["settings"]),
        canonical_json(row["units"]),
        canonical_json(coded),
        row.get("measure"),
        row.get("outcome_unit"),
        1 if bookable else 0,
        schedule_json,
    )
