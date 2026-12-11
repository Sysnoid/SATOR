"""Versioned study bundle. Lab files stay outside the workspace and are named by reference."""

from __future__ import annotations

import hashlib
import json
import secrets
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .errors import ProjectError
from .retention import ensure_managed_dir, later_expiry
from .store import Immediate, read_snapshot, workspace_connection

BUNDLE_VERSION = 1
_LEGACY_MEMBERS = ("project.json", "plans.json", "runs.json", "observations.json")
_FORECAST_MEMBERS = _LEGACY_MEMBERS + ("forecasts.json",)
_MEMBERS = _FORECAST_MEMBERS + ("proposals.json",)
_ACCEPTED_MEMBERS = (_LEGACY_MEMBERS, _FORECAST_MEMBERS, _MEMBERS)

import_barrier: Callable[[str], None] | None = None


def export_bundle(
    service: Any,
    project_id: str,
    *,
    idempotency_key: str,
    fingerprint: str,
) -> tuple[int, dict[str, Any]]:
    written: Path | None = None
    committed = False
    try:
        with workspace_connection(service.workspace) as connection:
            with Immediate(connection) as tx:
                replay = service._replay(connection, idempotency_key, fingerprint)
                if replay is not None:
                    tx.cancel()
                    return replay
                project = service._visible(connection, project_id)
                members = _member_bytes(connection, project)
                export_id = _new_export_id(service.workspace)
                directory = service.workspace / "exports" / export_id
                _require_inside(service.workspace, directory)
                written = directory
                checksums = _write_members(directory, members, project_id)
                body = {
                    "export_id": export_id,
                    "project_id": project_id,
                    "bundle_version": BUNDLE_VERSION,
                    "bundle_directory": f"exports/{export_id}",
                    "members": checksums,
                    "external_sources": _external_sources(members["observations.json"]),
                }
                service.note_activity(connection, project_id)
                service._bind(connection, idempotency_key, fingerprint, body, _now())
            committed = True
        return 201, body
    finally:
        if written is not None and not committed:
            shutil.rmtree(written, ignore_errors=True)


def import_bundle(
    service: Any,
    bundle_directory: str,
    *,
    idempotency_key: str,
    fingerprint: str,
) -> tuple[int, dict[str, Any]]:
    stored = _stored_reply(service, idempotency_key, fingerprint)
    if stored is not None:
        return _with_managed_dir(service, stored)
    directory = _bundle_directory(service.workspace, bundle_directory)
    payload = _verified_payload(directory)
    project = dict(payload["project"])
    project_id = str(project["project_id"])
    if "/" in project_id or "\\" in project_id or project_id in {".", ".."}:
        raise ProjectError(422, "bundle is incomplete")
    if project["owner_id"] != service.owner_id:
        raise ProjectError(422, "bundle owner does not match this deployment")
    project["expires_at"] = later_expiry(project.get("expires_at"), _now())
    project["lifecycle_id"] = "lc_" + secrets.token_hex(8)
    payload = {**payload, "project": project}
    with workspace_connection(service.workspace) as connection, Immediate(connection) as tx:
        replay = service._replay(connection, idempotency_key, fingerprint)
        if replay is not None:
            tx.cancel()
            stored = replay
        elif _identity_taken(connection, payload):
            raise ProjectError(409, {"reason": "project collision", "project_id": project_id})
        else:
            _insert_project(connection, project)
            if import_barrier is not None:
                import_barrier("project-inserted")
            _insert_plans(connection, project_id, payload["plans"])
            _insert_runs(connection, payload["runs"])
            _insert_observations(connection, payload["observations"])
            _insert_forecasts(connection, payload["forecasts"])
            _insert_proposals(connection, payload["proposals"])
            stored = (
                201,
                {
                    "project_id": project_id,
                    "revision": int(project["revision"]),
                    "plan_count": len(payload["plans"]),
                    "run_count": len(payload["runs"]),
                    "observation_count": len(payload["observations"]),
                },
            )
            service._bind(connection, idempotency_key, fingerprint, stored[1], _now())
    return _with_managed_dir(service, stored)


def _stored_reply(
    service: Any,
    idempotency_key: str,
    fingerprint: str,
) -> tuple[int, dict[str, Any]] | None:
    with read_snapshot(service.workspace) as connection:
        return service._replay(connection, idempotency_key, fingerprint)


def _with_managed_dir(service: Any, result: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    status, body = result
    project_id = body.get("project_id") if isinstance(body, dict) else None
    if status == 201 and project_id:
        ensure_managed_dir(service.workspace, str(project_id))
    return result


def _member_bytes(connection: Any, project: Any) -> dict[str, bytes]:
    project_id = project["project_id"]
    plans = connection.execute(
        """
        SELECT plan_id, owner_id, status, software_version, seed, design_json, plan_json,
               created_at, created_revision
        FROM plans
        WHERE project_id = ? AND owner_id = ?
        ORDER BY created_revision ASC, plan_id ASC
        """,
        (project_id, project["owner_id"]),
    ).fetchall()
    runs = connection.execute(
        """
        SELECT project_id, plan_id, run_id, run_order, role, replicate_group, replicate_index,
               replicate_count, settings_json, units_json, coded_json, measure, outcome_unit,
               bookable, schedule_json
        FROM runs
        WHERE project_id = ?
        ORDER BY plan_id ASC, run_order ASC, run_id ASC
        """,
        (project_id,),
    ).fetchall()
    observations = connection.execute(
        """
        SELECT observation_id, project_id, plan_id, run_id, owner_id, measured_name, measured_value,
               units, measured_at, source, actual_settings_json, planned_settings_json, created_revision,
               supplemental_json, missing_settings_json, recorded_at
        FROM observations
        WHERE project_id = ? AND owner_id = ?
        ORDER BY observation_id ASC
        """,
        (project_id, project["owner_id"]),
    ).fetchall()
    forecasts = connection.execute(
        """
        SELECT forecast_id, project_id, plan_id, run_id, owner_id, commit_seq, frozen_at, digest,
               booked_settings_json, context_json, content_json, outcome_measure, outcome_unit,
               sealed_json
        FROM forecasts
        WHERE project_id = ? AND owner_id = ?
        ORDER BY commit_seq ASC, forecast_id ASC
        """,
        (project_id, project["owner_id"]),
    ).fetchall()
    proposals = connection.execute(
        """
        SELECT proposal_id, project_id, plan_id, owner_id, commit_seq, proposed_at, response_json
        FROM proposals
        WHERE project_id = ? AND owner_id = ?
        ORDER BY commit_seq ASC, proposal_id ASC
        """,
        (project_id, project["owner_id"]),
    ).fetchall()
    return {
        "project.json": _encode(_project_member(project)),
        "plans.json": _encode([_plan_member(row) for row in plans]),
        "runs.json": _encode([_run_member(row) for row in runs]),
        "observations.json": _encode([_observation_member(row) for row in observations]),
        "forecasts.json": _encode([_forecast_member(row) for row in forecasts]),
        "proposals.json": _encode([_proposal_member(row) for row in proposals]),
    }


def _write_members(directory: Path, members: dict[str, bytes], project_id: str) -> list[dict[str, str]]:
    directory.mkdir(parents=True)
    checksums = []
    for name in _MEMBERS:
        (directory / name).write_bytes(members[name])
        checksums.append({"name": name, "sha256": hashlib.sha256(members[name]).hexdigest()})
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "project_id": project_id,
        "members": checksums,
        "external_sources": _external_sources(members["observations.json"]),
    }
    (directory / "manifest.json").write_bytes(_encode(manifest))
    return checksums


def _verified_payload(directory: Path) -> dict[str, Any]:
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ProjectError(422, "bundle is incomplete")
    manifest = _decode(manifest_path.read_bytes())
    if not isinstance(manifest, dict):
        raise ProjectError(422, "bundle is incomplete")
    if manifest.get("bundle_version") != BUNDLE_VERSION:
        raise ProjectError(422, "unsupported bundle version")
    listed = manifest.get("members")
    if not isinstance(listed, list):
        raise ProjectError(422, "bundle is incomplete")
    names = []
    digests = {}
    for member in listed:
        if not isinstance(member, dict):
            raise ProjectError(422, "bundle is incomplete")
        name = member.get("name")
        if not isinstance(name, str) or "/" in name or "\\" in name or ".." in Path(name).parts:
            raise ProjectError(422, "unsafe bundle member")
        digest = member.get("sha256")
        if not isinstance(digest, str):
            raise ProjectError(422, "bundle is incomplete")
        names.append(name)
        digests[name] = digest
    listed_names = tuple(names)
    if listed_names not in _ACCEPTED_MEMBERS:
        raise ProjectError(422, "bundle is incomplete")
    required = listed_names
    payload: dict[str, Any] = {}
    for name in required:
        path = directory / name
        if path.parent.resolve() != directory.resolve() or not path.is_file():
            raise ProjectError(422, "unsafe bundle member")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digests[name]:
            raise ProjectError(422, "bundle checksum mismatch")
        payload[name] = _decode(raw)
    project = payload["project.json"]
    plans = payload["plans.json"]
    runs = payload["runs.json"]
    observations = payload["observations.json"]
    forecasts = payload.get("forecasts.json", [])
    proposals = payload.get("proposals.json", [])
    if not isinstance(project, dict) or not isinstance(plans, list):
        raise ProjectError(422, "bundle is incomplete")
    if not isinstance(runs, list) or not isinstance(observations, list):
        raise ProjectError(422, "bundle is incomplete")
    if not isinstance(forecasts, list) or not isinstance(proposals, list):
        raise ProjectError(422, "bundle is incomplete")
    return {
        "project": project,
        "plans": plans,
        "runs": runs,
        "observations": observations,
        "forecasts": forecasts,
        "proposals": proposals,
    }


def _bundle_directory(workspace: Path, raw: str) -> Path:
    text = raw.strip().replace("\\", "/")
    if not text or text.startswith("/") or ":" in text:
        raise ProjectError(422, "unsafe bundle path")
    parts = Path(text).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ProjectError(422, "unsafe bundle path")
    target = (workspace / Path(*parts)).resolve()
    _require_inside(workspace, target)
    if not target.is_dir():
        raise ProjectError(422, "bundle is incomplete")
    return target


def _require_inside(workspace: Path, path: Path) -> None:
    if not path.resolve().is_relative_to(workspace.resolve()):
        raise ProjectError(422, "unsafe bundle path")


def _identity_taken(connection: Any, payload: dict[str, Any]) -> bool:
    project_id = payload["project"]["project_id"]
    found = connection.execute("SELECT 1 FROM projects WHERE project_id = ?", (project_id,)).fetchone()
    if found is not None:
        return True
    plan_ids = [row["plan_id"] for row in payload["plans"]]
    observation_ids = [row["observation_id"] for row in payload["observations"]]
    forecast_ids = [row["forecast_id"] for row in payload.get("forecasts", [])]
    proposal_ids = [row["proposal_id"] for row in payload.get("proposals", [])]
    return (
        _any_id(connection, "plans", "plan_id", plan_ids)
        or _any_id(connection, "observations", "observation_id", observation_ids)
        or _any_id(connection, "forecasts", "forecast_id", forecast_ids)
        or _any_id(connection, "proposals", "proposal_id", proposal_ids)
    )


def _any_id(connection: Any, table: str, column: str, values: list[str]) -> bool:
    if not values:
        return False
    marks = ",".join("?" for _ in values)
    row = connection.execute(f"SELECT 1 FROM {table} WHERE {column} IN ({marks})", values).fetchone()
    return row is not None


def _insert_project(connection: Any, project: dict[str, Any]) -> None:
    connection.execute(
        """
        INSERT INTO projects (
            project_id, owner_id, title, decision, revision, created_at, updated_at,
            expires_at, lifecycle_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            project["project_id"],
            project["owner_id"],
            project["title"],
            project["decision"],
            int(project["revision"]),
            project["created_at"],
            project["updated_at"],
            project["expires_at"],
            project["lifecycle_id"],
        ),
    )


def _insert_plans(connection: Any, project_id: str, plans: list[dict[str, Any]]) -> None:
    connection.executemany(
        """
        INSERT INTO plans (
            plan_id, project_id, owner_id, status, software_version, seed,
            design_json, plan_json, created_at, created_revision
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                plan["plan_id"],
                project_id,
                plan["owner_id"],
                plan["status"],
                plan["software_version"],
                plan["seed"],
                _canonical(plan["design"]),
                _canonical(plan["plan"]),
                plan["created_at"],
                int(plan["created_revision"]),
            )
            for plan in plans
        ],
    )


def _insert_runs(connection: Any, runs: list[dict[str, Any]]) -> None:
    connection.executemany(
        """
        INSERT INTO runs (
            project_id, plan_id, run_id, run_order, role, replicate_group, replicate_index,
            replicate_count, settings_json, units_json, coded_json, measure, outcome_unit,
            bookable, schedule_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                run["project_id"],
                run["plan_id"],
                run["run_id"],
                int(run["run_order"]),
                run["role"],
                run["replicate_group"],
                int(run["replicate_index"]),
                int(run["replicate_count"]),
                _canonical(run["settings"]),
                _canonical(run["units"]),
                _canonical(run["coded"]),
                run["measure"],
                run["outcome_unit"],
                int(run["bookable"]),
                None if run["schedule"] is None else _canonical(run["schedule"]),
            )
            for run in runs
        ],
    )


def _insert_observations(connection: Any, observations: list[dict[str, Any]]) -> None:
    connection.executemany(
        """
        INSERT INTO observations (
            observation_id, project_id, plan_id, run_id, owner_id, measured_name, measured_value,
            units, measured_at, source, actual_settings_json, planned_settings_json, created_revision,
            supplemental_json, missing_settings_json, recorded_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                row["observation_id"],
                row["project_id"],
                row["plan_id"],
                row["run_id"],
                row["owner_id"],
                row["measured_name"],
                row["measured_value"],
                row["units"],
                row["measured_at"],
                row["source"],
                _canonical(row["actual_settings"]),
                _canonical(row["planned_settings"]),
                int(row["created_revision"]),
                None if "supplemental" not in row else _canonical(row["supplemental"]),
                None if "missing_settings" not in row else _canonical(row["missing_settings"]),
                row.get("recorded_at"),
            )
            for row in observations
        ],
    )


def _insert_forecasts(connection: Any, forecasts: list[dict[str, Any]]) -> None:
    connection.executemany(
        """
        INSERT INTO forecasts (
            forecast_id, project_id, plan_id, run_id, owner_id, commit_seq, frozen_at, digest,
            booked_settings_json, context_json, content_json, outcome_measure, outcome_unit,
            sealed_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                row["forecast_id"],
                row["project_id"],
                row["plan_id"],
                row["run_id"],
                row["owner_id"],
                int(row["commit_seq"]),
                row["frozen_at"],
                row["digest"],
                _canonical(row["booked_settings"]),
                _canonical(row["context"]),
                _canonical(row["content"]),
                row["outcome"]["measure"],
                row["outcome"]["unit"],
                None if "sealed" not in row else _canonical(row["sealed"]),
            )
            for row in forecasts
        ],
    )


def _insert_proposals(connection: Any, proposals: list[dict[str, Any]]) -> None:
    connection.executemany(
        """
        INSERT INTO proposals (
            proposal_id, project_id, plan_id, owner_id, commit_seq, proposed_at, response_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                row["proposal_id"],
                row["project_id"],
                row["plan_id"],
                row["owner_id"],
                int(row["commit_seq"]),
                row["proposed_at"],
                _canonical(row["response"]),
            )
            for row in proposals
        ],
    )


def _project_member(row: Any) -> dict[str, Any]:
    return {
        "project_id": row["project_id"],
        "owner_id": row["owner_id"],
        "title": row["title"],
        "decision": row["decision"],
        "revision": int(row["revision"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "expires_at": row["expires_at"],
    }


def _plan_member(row: Any) -> dict[str, Any]:
    return {
        "plan_id": row["plan_id"],
        "owner_id": row["owner_id"],
        "status": row["status"],
        "software_version": row["software_version"],
        "seed": None if row["seed"] is None else int(row["seed"]),
        "design": json.loads(row["design_json"]),
        "plan": json.loads(row["plan_json"]),
        "created_at": row["created_at"],
        "created_revision": int(row["created_revision"]),
    }


def _run_member(row: Any) -> dict[str, Any]:
    schedule = row["schedule_json"]
    return {
        "project_id": row["project_id"],
        "plan_id": row["plan_id"],
        "run_id": row["run_id"],
        "run_order": int(row["run_order"]),
        "role": row["role"],
        "replicate_group": row["replicate_group"],
        "replicate_index": int(row["replicate_index"]),
        "replicate_count": int(row["replicate_count"]),
        "settings": json.loads(row["settings_json"]),
        "units": json.loads(row["units_json"]),
        "coded": json.loads(row["coded_json"]),
        "measure": row["measure"],
        "outcome_unit": row["outcome_unit"],
        "bookable": int(row["bookable"]),
        "schedule": None if schedule is None else json.loads(schedule),
    }


def _observation_member(row: Any) -> dict[str, Any]:
    body = {
        "observation_id": row["observation_id"],
        "project_id": row["project_id"],
        "plan_id": row["plan_id"],
        "run_id": row["run_id"],
        "owner_id": row["owner_id"],
        "measured_name": row["measured_name"],
        "measured_value": row["measured_value"],
        "units": row["units"],
        "measured_at": row["measured_at"],
        "source": row["source"],
        "actual_settings": json.loads(row["actual_settings_json"]),
        "planned_settings": json.loads(row["planned_settings_json"]),
        "created_revision": int(row["created_revision"]),
    }
    if row["recorded_at"]:
        body["recorded_at"] = row["recorded_at"]
    if row["supplemental_json"]:
        body["supplemental"] = json.loads(row["supplemental_json"])
    if row["missing_settings_json"]:
        body["missing_settings"] = json.loads(row["missing_settings_json"])
    return body


def _forecast_member(row: Any) -> dict[str, Any]:
    body = {
        "forecast_id": row["forecast_id"],
        "project_id": row["project_id"],
        "plan_id": row["plan_id"],
        "run_id": row["run_id"],
        "owner_id": row["owner_id"],
        "commit_seq": int(row["commit_seq"]),
        "frozen_at": row["frozen_at"],
        "digest": row["digest"],
        "booked_settings": json.loads(row["booked_settings_json"]),
        "context": json.loads(row["context_json"]),
        "content": json.loads(row["content_json"]),
        "outcome": {"measure": row["outcome_measure"], "unit": row["outcome_unit"]},
    }
    if row["sealed_json"]:
        body["sealed"] = json.loads(row["sealed_json"])
    return body


def _proposal_member(row: Any) -> dict[str, Any]:
    return {
        "proposal_id": row["proposal_id"],
        "project_id": row["project_id"],
        "plan_id": row["plan_id"],
        "owner_id": row["owner_id"],
        "commit_seq": int(row["commit_seq"]),
        "proposed_at": row["proposed_at"],
        "response": json.loads(row["response_json"]),
    }


def _external_sources(raw: bytes) -> list[dict[str, Any]]:
    rows = json.loads(raw.decode("utf-8"))
    references = sorted({str(row["source"]) for row in rows})
    return [{"reference": reference, "included": False} for reference in references]


def _encode(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def _decode(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ProjectError(422, "bundle is incomplete") from exc


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _new_export_id(workspace: Path) -> str:
    for _ in range(5):
        export_id = "exp_" + secrets.token_hex(6)
        if not (workspace / "exports" / export_id).exists():
            return export_id
    raise ProjectError(503, "project workspace is unavailable")


def _now() -> str:
    from .service import _now as service_now

    return service_now()
