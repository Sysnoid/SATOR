"""Expire an idle study after 30 days without touching lab files or the exported bundle."""

from __future__ import annotations

import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event, Thread

import httpx
from fastapi.testclient import TestClient

from sator_os_engine.projects.service import ProjectService
from sator_os_engine.settings import Settings, get_settings

AUTH = {"x-api-key": "pilot-key"}


def _two_factor() -> dict:
    return {
        "intent": "screening",
        "n": 8,
        "seed": 4,
        "centre_replicates": 2,
        "reserve": 1,
        "measure": "panel strength",
        "outcome_unit": "MPa",
        "search_space": {
            "parameters": [
                {"name": "gap_mm", "type": "float", "min": 0.0, "max": 0.4, "resolution": 0.1, "unit": "mm"},
                {"name": "temp_c", "type": "float", "min": 20.0, "max": 40.0, "resolution": 1.0, "unit": "°C"},
            ]
        },
    }


def _configure(monkeypatch, workspace: Path) -> None:
    monkeypatch.setenv("SATOR_API_KEY", "pilot-key")
    monkeypatch.setenv("SATOR_DEPLOYMENT_OWNER", "pilot-lab")
    monkeypatch.setenv("SATOR_WORKSPACE_DIR", str(workspace))
    get_settings.cache_clear()


def _app() -> TestClient:
    from sator_os_engine.api.app import create_app

    return TestClient(create_app(Settings()))


def _clock(monkeypatch, stamp: str) -> dict[str, str]:
    state = {"now": stamp}
    monkeypatch.setattr("sator_os_engine.projects.service._now", lambda: state["now"])
    return state


def _advance(state: dict[str, str], days: int) -> None:
    state["now"] = (datetime.fromisoformat(state["now"]) + timedelta(days=days)).isoformat()


def _expiry(workspace: Path, project_id: str) -> str | None:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        row = connection.execute("SELECT expires_at FROM projects WHERE project_id = ?", (project_id,)).fetchone()
    finally:
        connection.close()
    if row is None:
        return None
    return row[0]


def _create(client: TestClient, key: str, title: str) -> dict:
    response = client.post(
        "/v1/projects",
        json={"title": title, "decision": "How long should this study stay on the bench?"},
        headers={**AUTH, "Idempotency-Key": key},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _plan(client: TestClient, project_id: str, key: str) -> dict:
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        json={"expected_revision": 1, "design": _two_factor()},
        headers={**AUTH, "Idempotency-Key": key},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_polling_does_not_move_expiry_and_open_does(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    state = _clock(monkeypatch, "2026-12-08T08:00:00+00:00")
    with _app() as client:
        created = _create(client, "retain-create", "Polled study")
        project_id = created["project_id"]
        original = created["expires_at"]
        assert datetime.fromisoformat(original) - datetime.fromisoformat(created["created_at"]) == timedelta(days=30)
        _plan(client, project_id, "retain-plan")
        assert _expiry(workspace, project_id) == original
        _advance(state, 10)
        listed = client.get("/v1/projects", headers=AUTH)
        pending = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        assert listed.status_code == 200, listed.text
        assert pending.status_code == 200, pending.text
        assert _expiry(workspace, project_id) == original
        opened = client.get(f"/v1/projects/{project_id}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        assert opened.json()["expires_at"] != original
        refreshed = datetime.fromisoformat(opened.json()["expires_at"])
        assert refreshed - datetime.fromisoformat(state["now"]) == timedelta(days=30)
        assert Settings().job_ttl_sec == 600


def test_outstanding_run_can_outlive_the_idle_window(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    state = _clock(monkeypatch, "2026-12-08T08:00:00+00:00")
    with _app() as client:
        bare = _create(client, "retain-bare", "No outstanding run")
        refused = client.post(
            f"/v1/projects/{bare['project_id']}/retention",
            json={"expected_measurement_at": "2027-02-01T08:00:00+00:00"},
            headers={**AUTH, "Idempotency-Key": "retain-bare-extend"},
        )
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"] == "retention extension requires an outstanding run"
        assert _expiry(workspace, bare["project_id"]) == bare["expires_at"]
        extended = _create(client, "retain-extended", "Waiting on a panel")
        idle = _create(client, "retain-idle", "Idle panel screen")
        _plan(client, extended["project_id"], "retain-plan-extended")
        _plan(client, idle["project_id"], "retain-plan-idle")
        expected = "2027-01-22T08:00:00+00:00"
        granted = client.post(
            f"/v1/projects/{extended['project_id']}/retention",
            json={"expected_measurement_at": expected},
            headers={**AUTH, "Idempotency-Key": "retain-extend"},
        )
        assert granted.status_code == 201, granted.text
        assert granted.json()["expires_at"] == expected
        assert granted.json()["revision"] == 2
        _advance(state, 40)
        listed = client.get("/v1/projects", headers=AUTH)
        assert {row["project_id"] for row in listed.json()["projects"]} >= {
            extended["project_id"],
            idle["project_id"],
        }
        assert _expiry(workspace, idle["project_id"]) == idle["expires_at"]
        removed = client.get(f"/v1/projects/{idle['project_id']}", headers=AUTH)
        assert removed.status_code == 404, removed.text
        assert _expiry(workspace, idle["project_id"]) is None
        assert not (workspace / "projects" / idle["project_id"]).exists()
        kept = client.get(f"/v1/projects/{extended['project_id']}", headers=AUTH)
        assert kept.status_code == 200, kept.text
        replay = client.post(
            "/v1/projects",
            json={"title": "Idle panel screen", "decision": "How long should this study stay on the bench?"},
            headers={**AUTH, "Idempotency-Key": "retain-idle"},
        )
        assert replay.status_code == 404, replay.text
        assert replay.json()["detail"] == "project not found"
        assert _expiry(workspace, idle["project_id"]) is None


def test_expiry_removes_managed_files_and_keeps_the_bundle(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    source = tmp_path / "lab-notebook.csv"
    source.write_text("panel log\n", encoding="utf-8")
    _configure(monkeypatch, workspace)
    state = _clock(monkeypatch, "2026-12-08T08:00:00+00:00")
    with _app() as client:
        created = _create(client, "retain-export-create", "Exported study")
        project_id = created["project_id"]
        plan = _plan(client, project_id, "retain-export-plan")
        pending = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        run = pending.json()["runs"][0]
        actual = dict(run["settings"])
        actual["temp_c"] = run["settings"]["temp_c"] + 1.0
        recorded = client.post(
            f"/v1/projects/{project_id}/observations",
            json={
                "expected_revision": plan["revision"],
                "plan_id": plan["plan_id"],
                "run_id": run["run_id"],
                "actual_settings": actual,
                "measured_name": "panel strength",
                "measured_value": 12.5,
                "units": "MPa",
                "measured_at": "2026-12-08T09:00:00+00:00",
                "source": str(source),
            },
            headers={**AUTH, "Idempotency-Key": "retain-export-obs"},
        )
        assert recorded.status_code == 201, recorded.text
        opened = client.get(f"/v1/projects/{project_id}", headers=AUTH).json()
        ledger = client.get(f"/v1/projects/{project_id}/observations", headers=AUTH).json()
        exported = client.post(
            f"/v1/projects/{project_id}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "retain-export"},
        )
        assert exported.status_code == 201, exported.text
        bundle = workspace / exported.json()["bundle_directory"]
        assert (workspace / "projects" / project_id / "study.txt").is_file()
        _advance(state, 31)
        gone = client.get(f"/v1/projects/{project_id}", headers=AUTH)
        assert gone.status_code == 404, gone.text
        assert _expiry(workspace, project_id) is None
        assert not (workspace / "projects" / project_id).exists()
        assert bundle.is_dir()
        assert source.read_text(encoding="utf-8") == "panel log\n"
        hidden = client.post(
            "/v1/projects",
            json={"title": "Exported study", "decision": "How long should this study stay on the bench?"},
            headers={**AUTH, "Idempotency-Key": "retain-export-create"},
        )
        assert hidden.status_code == 404, hidden.text
        assert hidden.json() == {"detail": "project not found"}
    copy = tmp_path / "copy"
    copy.mkdir()
    relative = Path(exported.json()["bundle_directory"])
    target = copy / relative
    target.parent.mkdir(parents=True)
    shutil.copytree(bundle, target)
    _configure(monkeypatch, copy)
    with _app() as client:
        imported = client.post(
            "/v1/imports",
            json={"bundle_directory": exported.json()["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "retain-import"},
        )
        assert imported.status_code == 201, imported.text
        recovered = client.get(f"/v1/projects/{project_id}", headers=AUTH)
        assert recovered.status_code == 200, recovered.text
        assert recovered.json()["plans"] == opened["plans"]
        restored = client.get(f"/v1/projects/{project_id}/observations", headers=AUTH)
        assert restored.status_code == 200, restored.text
        assert restored.json()["observations"] == ledger["observations"]
        assert source.is_file()


def test_in_flight_observation_keeps_a_due_study(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    state = _clock(monkeypatch, "2026-12-08T08:00:00+00:00")
    writer = ProjectService(workspace, "pilot-lab")
    _, created = writer.create_project(
        title="Due study",
        decision="A reading is already in the transaction.",
        idempotency_key="retain-race-create",
        method="POST",
        path="/v1/projects",
        body={"title": "Due study"},
    )
    from sator_os_engine.core.models.design import DesignRequest

    design = _two_factor()
    writer.save_plan(
        created["project_id"],
        expected_revision=1,
        design=design,
        design_model=DesignRequest.model_validate(design),
        idempotency_key="retain-race-plan",
        method="POST",
        path=f"/v1/projects/{created['project_id']}/plans",
        body={"expected_revision": 1},
    )
    run = writer.pending_runs(created["project_id"])["runs"][0]
    actual = dict(run["settings"])
    actual["temp_c"] = run["settings"]["temp_c"] + 1.0
    _advance(state, 31)
    holding = Event()
    release = Event()

    def hold(stage: str) -> None:
        assert stage == "observation-recorded"
        holding.set()
        assert release.wait(10)

    writer.write_barrier = hold
    opener = ProjectService(workspace, "pilot-lab")
    opened: list[dict] = []

    def record() -> None:
        writer.record_observation(
            created["project_id"],
            expected_revision=2,
            plan_id=run["plan_id"],
            run_id=run["run_id"],
            actual_settings=actual,
            measured_name="panel strength",
            measured_value=12.5,
            units="MPa",
            measured_at="2026-12-08T09:00:00+00:00",
            source="bench",
            idempotency_key="retain-race-obs",
            method="POST",
            path=f"/v1/projects/{created['project_id']}/observations",
            body={"expected_revision": 2},
        )

    def open_due() -> None:
        opened.append(opener.open_project(created["project_id"]))

    recording = Thread(target=record)
    opening = Thread(target=open_due)
    recording.start()
    assert holding.wait(10)
    opening.start()
    release.set()
    recording.join(10)
    opening.join(10)
    assert opened and opened[0]["project_id"] == created["project_id"]
    assert _expiry(workspace, created["project_id"]) is not None


def _post(client, path: str, body: dict, key: str):
    return client.post(path, json=body, headers={**AUTH, "Idempotency-Key": key})


def _assert_expired(response, key: str) -> None:
    assert response.status_code == 409, response.text
    assert response.json()["detail"] == {"reason": "expired request", "idempotency_key": key}
    assert "measured_value" not in response.text
    assert "panel log" not in response.text


def test_expired_measurement_key_does_not_apply_to_the_restored_study(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    source = tmp_path / "bench.csv"
    source.write_text("panel log\n", encoding="utf-8")
    _configure(monkeypatch, workspace)
    state = _clock(monkeypatch, "2026-12-08T08:00:00+00:00")
    create_body = {"title": "Restored screen", "decision": "How long should this study stay on the bench?"}
    plan_body = {"expected_revision": 1, "design": _two_factor()}
    with _app() as client:
        created = _post(client, "/v1/projects", create_body, "life-create")
        assert created.status_code == 201, created.text
        project_id = created.json()["project_id"]
        plan = _post(client, f"/v1/projects/{project_id}/plans", plan_body, "life-plan")
        assert plan.status_code == 201, plan.text
        exported = _post(client, f"/v1/projects/{project_id}/exports", {}, "life-export")
        assert exported.status_code == 201, exported.text
        bundle = exported.json()["bundle_directory"]
        pending = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        pending_ids = [row["run_id"] for row in pending.json()["runs"]]
        assert len(pending_ids) == 6
        run = pending.json()["runs"][0]
        actual = dict(run["settings"])
        actual["temp_c"] = run["settings"]["temp_c"] + 1.0
        reading = {
            "expected_revision": plan.json()["revision"],
            "plan_id": plan.json()["plan_id"],
            "run_id": run["run_id"],
            "actual_settings": actual,
            "measured_name": "panel strength",
            "measured_value": 12.5,
            "units": "MPa",
            "measured_at": "2026-12-08T09:00:00+00:00",
            "source": str(source),
        }
        recorded = _post(client, f"/v1/projects/{project_id}/observations", reading, "life-measure")
        assert recorded.status_code == 201, recorded.text
        replayed = _post(client, f"/v1/projects/{project_id}/observations", reading, "life-measure")
        assert replayed.status_code == 201, replayed.text
        assert replayed.json() == recorded.json()
        _advance(state, 31)
        neighbor = _create(client, "life-neighbor", "Neighbor screen")
        neighbor_id = neighbor["project_id"]
        expired = client.get(f"/v1/projects/{project_id}", headers=AUTH)
        assert expired.status_code == 404, expired.text
        for path, body, key in (
            ("/v1/projects", create_body, "life-create"),
            (f"/v1/projects/{project_id}/plans", plan_body, "life-plan"),
            (f"/v1/projects/{project_id}/exports", {}, "life-export"),
            (f"/v1/projects/{project_id}/observations", reading, "life-measure"),
        ):
            hidden = _post(client, path, body, key)
            assert hidden.status_code == 404, hidden.text
            assert hidden.json() == {"detail": "project not found"}
        changed = dict(reading)
        changed["measured_value"] = 99.0
        connection = sqlite3.connect(workspace / "sator.sqlite")
        try:
            stored = connection.execute(
                "SELECT status_code, response_json FROM idempotency WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            kept = connection.execute(
                "SELECT response_json FROM idempotency WHERE project_id = ?",
                (neighbor_id,),
            ).fetchone()
        finally:
            connection.close()
        assert stored
        assert all(row == (409, "{}") for row in stored)
        assert kept is not None and "Neighbor screen" in kept[0]
        assert source.read_text(encoding="utf-8") == "panel log\n"
        assert (workspace / bundle).is_dir()
        still_neighbor = client.get(f"/v1/projects/{neighbor_id}", headers=AUTH)
        assert still_neighbor.status_code == 200, still_neighbor.text
        restored = _post(client, "/v1/imports", {"bundle_directory": bundle}, "life-import")
        assert restored.status_code == 201, restored.text
        imported = restored.json()
        opened = client.get(f"/v1/projects/{project_id}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        assert opened.json()["revision"] == 2
        assert len(opened.json()["plans"]) == 1
        ledger = client.get(f"/v1/projects/{project_id}/observations", headers=AUTH)
        assert ledger.json()["observations"] == []
        queued = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        assert [row["run_id"] for row in queued.json()["runs"]] == pending_ids
        for path, body, key in (
            ("/v1/projects", create_body, "life-create"),
            (f"/v1/projects/{project_id}/plans", plan_body, "life-plan"),
            (f"/v1/projects/{project_id}/exports", {}, "life-export"),
            (f"/v1/projects/{project_id}/observations", reading, "life-measure"),
        ):
            _assert_expired(_post(client, path, body, key), key)
        again_conflict = _post(client, f"/v1/projects/{project_id}/observations", changed, "life-measure")
        assert again_conflict.status_code == 409, again_conflict.text
        assert again_conflict.json()["detail"]["reason"] == "idempotency conflict"
        listed = client.get("/v1/projects", headers=AUTH)
        assert sorted(row["project_id"] for row in listed.json()["projects"]) == sorted([project_id, neighbor_id])
        assert client.get(f"/v1/projects/{project_id}/observations", headers=AUTH).json()["observations"] == []
        replay_import = _post(client, "/v1/imports", {"bundle_directory": bundle}, "life-import")
        assert replay_import.status_code == 201, replay_import.text
        assert replay_import.json() == imported
        fresh_body = dict(reading)
        fresh_body["expected_revision"] = 2
        fresh = _post(client, f"/v1/projects/{project_id}/observations", fresh_body, "life-measure-again")
        assert fresh.status_code == 201, fresh.text
        acknowledgement = fresh.json()
        again = _post(client, f"/v1/projects/{project_id}/observations", fresh_body, "life-measure-again")
        assert again.status_code == 201, again.text
        assert again.json() == acknowledgement
        final = client.get(f"/v1/projects/{project_id}/observations", headers=AUTH)
        assert [row["observation_id"] for row in final.json()["observations"]] == [acknowledgement["observation_id"]]
        remaining = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        assert run["run_id"] not in [row["run_id"] for row in remaining.json()["runs"]]
        assert len(remaining.json()["runs"]) == 5
        assert client.get(f"/v1/projects/{neighbor_id}", headers=AUTH).status_code == 200
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "server.log"
    proc = _start_server(workspace, port, log_path)
    try:
        _wait_ready(proc, base, log_path)
        replay = httpx.post(
            f"{base}/v1/projects/{project_id}/observations",
            json=fresh_body,
            headers={**AUTH, "Idempotency-Key": "life-measure-again"},
            timeout=30.0,
        )
        assert replay.status_code == 201, replay.text
        assert replay.json() == acknowledgement
        opened = httpx.get(f"{base}/v1/projects/{project_id}", headers=AUTH, timeout=30.0)
        assert opened.status_code == 200, opened.text
        assert opened.json()["revision"] == acknowledgement["revision"]
        ledger = httpx.get(f"{base}/v1/projects/{project_id}/observations", headers=AUTH, timeout=30.0)
        assert [row["observation_id"] for row in ledger.json()["observations"]] == [acknowledgement["observation_id"]]
    finally:
        _stop_server(proc)


def _study(client: TestClient, prefix: str, title: str, source: str) -> dict:
    created = _create(client, f"{prefix}-create", title)
    project_id = created["project_id"]
    plan = _plan(client, project_id, f"{prefix}-plan")
    exported = _post(client, f"/v1/projects/{project_id}/exports", {}, f"{prefix}-export")
    assert exported.status_code == 201, exported.text
    pending = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
    runs = pending.json()["runs"]
    run = runs[0]
    actual = dict(run["settings"])
    actual["temp_c"] = run["settings"]["temp_c"] + 1.0
    reading = {
        "expected_revision": plan["revision"],
        "plan_id": plan["plan_id"],
        "run_id": run["run_id"],
        "actual_settings": actual,
        "measured_name": "panel strength",
        "measured_value": 12.5,
        "units": "MPa",
        "measured_at": "2026-12-08T09:00:00+00:00",
        "source": source,
    }
    recorded = _post(client, f"/v1/projects/{project_id}/observations", reading, f"{prefix}-measure")
    assert recorded.status_code == 201, recorded.text
    replayed = _post(client, f"/v1/projects/{project_id}/observations", reading, f"{prefix}-measure")
    assert replayed.status_code == 201, replayed.text
    assert replayed.json() == recorded.json()
    return {
        "project_id": project_id,
        "plan_id": plan["plan_id"],
        "bundle": exported.json()["bundle_directory"],
        "pending_ids": [row["run_id"] for row in runs],
        "reading": reading,
        "acknowledgement": recorded.json(),
        "run_id": run["run_id"],
        "create_body": {"title": title, "decision": "How long should this study stay on the bench?"},
    }


def _rewrite_as_v4(database: Path, project_id: str, *, restored_before_upgrade: bool) -> None:
    """Leave the store as the 15:05 schema would have after expiry, with responses intact."""
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("DELETE FROM observations WHERE project_id = ?", (project_id,))
    if restored_before_upgrade:
        connection.execute("UPDATE projects SET revision = 2 WHERE project_id = ?", (project_id,))
    else:
        connection.execute("DELETE FROM runs WHERE project_id = ?", (project_id,))
        connection.execute("DELETE FROM plans WHERE project_id = ?", (project_id,))
        connection.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
    connection.execute("ALTER TABLE projects DROP COLUMN lifecycle_id")
    connection.execute("ALTER TABLE idempotency DROP COLUMN lifecycle_id")
    connection.execute("ALTER TABLE idempotency DROP COLUMN project_id")
    connection.execute("UPDATE schema_meta SET version = 4")
    connection.commit()
    connection.close()


def _stored_ack(database: Path, key: str) -> tuple[int, str]:
    connection = sqlite3.connect(database)
    try:
        row = connection.execute(
            "SELECT status_code, response_json FROM idempotency WHERE idempotency_key = ?",
            (key,),
        ).fetchone()
    finally:
        connection.close()
    assert row is not None
    return int(row[0]), row[1]


def _exercise_v4_upgrade(tmp_path, monkeypatch, *, restored_before_upgrade: bool) -> None:
    workspace = tmp_path / "lab"
    workspace.mkdir()
    subject_source = tmp_path / "subject-bench.csv"
    subject_source.write_text("subject log\n", encoding="utf-8")
    control_source = tmp_path / "control-bench.csv"
    control_source.write_text("control log\n", encoding="utf-8")
    _configure(monkeypatch, workspace)
    with _app() as client:
        subject = _study(client, "subject", "Expired screen", str(subject_source))
        control = _study(client, "control", "Live screen", str(control_source))
    _rewrite_as_v4(
        workspace / "sator.sqlite",
        subject["project_id"],
        restored_before_upgrade=restored_before_upgrade,
    )
    with _app() as client:
        listed = client.get("/v1/projects", headers=AUTH)
        assert listed.status_code == 200, listed.text
        status_code, stored = _stored_ack(workspace / "sator.sqlite", "subject-measure")
        assert status_code == 409, stored
        assert "subject log" not in stored
        again = client.get("/v1/projects", headers=AUTH)
        assert again.status_code == 200, again.text
        rerun_status, rerun_stored = _stored_ack(workspace / "sator.sqlite", "subject-measure")
        assert (rerun_status, rerun_stored) == (status_code, stored)
        if not restored_before_upgrade:
            restored = _post(
                client,
                "/v1/imports",
                {"bundle_directory": subject["bundle"]},
                "subject-import",
            )
            assert restored.status_code == 201, restored.text
        project_id = subject["project_id"]
        opened = client.get(f"/v1/projects/{project_id}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        assert opened.json()["revision"] == 2
        ledger = client.get(f"/v1/projects/{project_id}/observations", headers=AUTH)
        assert ledger.json()["observations"] == []
        queued = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        assert [row["run_id"] for row in queued.json()["runs"]] == subject["pending_ids"]
        rejected = _post(client, f"/v1/projects/{project_id}/observations", subject["reading"], "subject-measure")
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["detail"] == {"reason": "expired request", "idempotency_key": "subject-measure"}
        assert "subject log" not in rejected.text
        assert client.get(f"/v1/projects/{project_id}/observations", headers=AUTH).json()["observations"] == []
        retired = _post(client, "/v1/projects", subject["create_body"], "subject-create")
        _assert_expired(retired, "subject-create")
        kept = _post(
            client,
            f"/v1/projects/{control['project_id']}/observations",
            control["reading"],
            "control-measure",
        )
        assert kept.status_code == 201, kept.text
        assert kept.json() == control["acknowledgement"]
        control_create = _post(client, "/v1/projects", control["create_body"], "control-create")
        assert control_create.status_code == 201, control_create.text
        fresh_body = dict(subject["reading"])
        fresh_body["expected_revision"] = 2
        fresh = _post(client, f"/v1/projects/{project_id}/observations", fresh_body, "subject-measure-again")
        assert fresh.status_code == 201, fresh.text
        acknowledgement = fresh.json()
        replayed = _post(client, f"/v1/projects/{project_id}/observations", fresh_body, "subject-measure-again")
        assert replayed.status_code == 201, replayed.text
        assert replayed.json() == acknowledgement
        final = client.get(f"/v1/projects/{project_id}/observations", headers=AUTH)
        assert [row["observation_id"] for row in final.json()["observations"]] == [acknowledgement["observation_id"]]
        remaining = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        assert subject["run_id"] not in [row["run_id"] for row in remaining.json()["runs"]]
        assert len(remaining.json()["runs"]) == 5
        assert (workspace / subject["bundle"]).is_dir()
        assert subject_source.read_text(encoding="utf-8") == "subject log\n"
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "server.log"
    proc = _start_server(workspace, port, log_path)
    try:
        _wait_ready(proc, base, log_path)
        replay = httpx.post(
            f"{base}/v1/projects/{subject['project_id']}/observations",
            json=fresh_body,
            headers={**AUTH, "Idempotency-Key": "subject-measure-again"},
            timeout=30.0,
        )
        assert replay.status_code == 201, replay.text
        assert replay.json() == acknowledgement
        stale = httpx.post(
            f"{base}/v1/projects/{subject['project_id']}/observations",
            json=subject["reading"],
            headers={**AUTH, "Idempotency-Key": "subject-measure"},
            timeout=30.0,
        )
        assert stale.status_code == 409, stale.text
        assert stale.json()["detail"]["reason"] == "expired request"
        opened = httpx.get(f"{base}/v1/projects/{subject['project_id']}", headers=AUTH, timeout=30.0)
        assert opened.json()["revision"] == acknowledgement["revision"]
        ledger = httpx.get(
            f"{base}/v1/projects/{subject['project_id']}/observations",
            headers=AUTH,
            timeout=30.0,
        )
        assert [row["observation_id"] for row in ledger.json()["observations"]] == [acknowledgement["observation_id"]]
    finally:
        _stop_server(proc)


def _restore_create_only_v4(database: Path, project_id: str) -> None:
    """A v4 restore of the project as it stood at revision 1, after a plan had been booked."""
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("DELETE FROM observations WHERE project_id = ?", (project_id,))
    connection.execute("DELETE FROM runs WHERE project_id = ?", (project_id,))
    connection.execute("DELETE FROM plans WHERE project_id = ?", (project_id,))
    connection.execute("UPDATE projects SET revision = 1 WHERE project_id = ?", (project_id,))
    connection.execute("ALTER TABLE projects DROP COLUMN lifecycle_id")
    connection.execute("ALTER TABLE idempotency DROP COLUMN lifecycle_id")
    connection.execute("ALTER TABLE idempotency DROP COLUMN project_id")
    connection.execute("UPDATE schema_meta SET version = 4")
    connection.commit()
    connection.close()


def test_v4_create_only_restore_rejects_the_booked_plan(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    plan_body = {"expected_revision": 1, "design": _two_factor()}
    with _app() as client:
        subject = _create(client, "book-create", "Create only screen")
        subject_id = subject["project_id"]
        booked = _post(client, f"/v1/projects/{subject_id}/plans", plan_body, "book-plan")
        assert booked.status_code == 201, booked.text
        control = _create(client, "live-create", "Live plan screen")
        control_id = control["project_id"]
        live = _post(client, f"/v1/projects/{control_id}/plans", plan_body, "live-plan")
        assert live.status_code == 201, live.text
        live_ack = live.json()
    _restore_create_only_v4(workspace / "sator.sqlite", subject_id)
    with _app() as client:
        listed = client.get("/v1/projects", headers=AUTH)
        assert listed.status_code == 200, listed.text
        rejected = _post(client, f"/v1/projects/{subject_id}/plans", plan_body, "book-plan")
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["detail"] == {"reason": "expired request", "idempotency_key": "book-plan"}
        opened = client.get(f"/v1/projects/{subject_id}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        assert opened.json()["revision"] == 1
        assert opened.json()["plans"] == []
        pending = client.get(f"/v1/projects/{subject_id}/runs", params={"status": "pending"}, headers=AUTH)
        assert pending.json()["runs"] == []
        assert client.get(f"/v1/projects/{subject_id}/observations", headers=AUTH).json()["observations"] == []
        status_code, stored = _stored_ack(workspace / "sator.sqlite", "book-plan")
        assert status_code == 409, stored
        assert "plan_id" not in stored
        kept = _post(client, f"/v1/projects/{control_id}/plans", plan_body, "live-plan")
        assert kept.status_code == 201, kept.text
        assert kept.json() == live_ack
        control_open = client.get(f"/v1/projects/{control_id}", headers=AUTH)
        assert [row["plan_id"] for row in control_open.json()["plans"]] == [live_ack["plan_id"]]
        fresh = _post(client, f"/v1/projects/{subject_id}/plans", plan_body, "book-plan-again")
        assert fresh.status_code == 201, fresh.text
        acknowledgement = fresh.json()
        replayed = _post(client, f"/v1/projects/{subject_id}/plans", plan_body, "book-plan-again")
        assert replayed.status_code == 201, replayed.text
        assert replayed.json() == acknowledgement
        reopened = client.get(f"/v1/projects/{subject_id}", headers=AUTH)
        assert reopened.json()["revision"] == acknowledgement["revision"]
        assert [row["plan_id"] for row in reopened.json()["plans"]] == [acknowledgement["plan_id"]]
        queued = client.get(f"/v1/projects/{subject_id}/runs", params={"status": "pending"}, headers=AUTH)
        assert len(queued.json()["runs"]) == 6
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "server.log"
    proc = _start_server(workspace, port, log_path)
    try:
        _wait_ready(proc, base, log_path)
        replay = httpx.post(
            f"{base}/v1/projects/{subject_id}/plans",
            json=plan_body,
            headers={**AUTH, "Idempotency-Key": "book-plan-again"},
            timeout=30.0,
        )
        assert replay.status_code == 201, replay.text
        assert replay.json()["plan_id"] == acknowledgement["plan_id"]
        opened = httpx.get(f"{base}/v1/projects/{subject_id}", headers=AUTH, timeout=30.0)
        assert [row["plan_id"] for row in opened.json()["plans"]] == [acknowledgement["plan_id"]]
        stale = httpx.post(
            f"{base}/v1/projects/{subject_id}/plans",
            json=plan_body,
            headers={**AUTH, "Idempotency-Key": "book-plan"},
            timeout=30.0,
        )
        assert stale.status_code == 409, stale.text
        assert stale.json()["detail"]["reason"] == "expired request"
    finally:
        _stop_server(proc)


def _as_v4_schema(database: Path) -> None:
    connection = sqlite3.connect(database)
    connection.execute("ALTER TABLE projects DROP COLUMN lifecycle_id")
    connection.execute("ALTER TABLE idempotency DROP COLUMN lifecycle_id")
    connection.execute("ALTER TABLE idempotency DROP COLUMN project_id")
    connection.execute("UPDATE schema_meta SET version = 4")
    connection.commit()
    connection.close()


def _extend(client: TestClient, project_id: str, when: str, key: str) -> dict:
    response = _post(
        client,
        f"/v1/projects/{project_id}/retention",
        {"expected_measurement_at": when},
        key,
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_v4_restore_rejects_a_retention_promise_the_deadline_does_not_keep(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    state = _clock(monkeypatch, "2026-12-08T08:00:00+00:00")
    march = "2027-03-01T00:00:00+00:00"
    april = "2027-04-01T00:00:00+00:00"
    june = "2027-06-01T00:00:00+00:00"
    with _app() as client:
        stale = _create(client, "deadline-create", "Restored deadline")
        stale_id = stale["project_id"]
        _plan(client, stale_id, "deadline-plan")
        original = stale["expires_at"]
        promised = _extend(client, stale_id, march, "deadline-extend")
        matched = _create(client, "matched-create", "Matched deadline")
        matched_id = matched["project_id"]
        _plan(client, matched_id, "matched-plan")
        matched_ack = _extend(client, matched_id, march, "matched-extend")
        longer = _create(client, "longer-create", "Longer deadline")
        longer_id = longer["project_id"]
        _plan(client, longer_id, "longer-plan")
        longer_first = _extend(client, longer_id, march, "longer-first")
        longer_second = _extend(client, longer_id, april, "longer-second")
    assert promised["revision"] == 2
    assert promised["expires_at"] == march
    assert original.startswith("2027-01-07")
    connection = sqlite3.connect(workspace / "sator.sqlite")
    connection.execute("UPDATE projects SET expires_at = ? WHERE project_id = ?", (original, stale_id))
    connection.commit()
    connection.close()
    assert _expiry(workspace, stale_id) == original
    _as_v4_schema(workspace / "sator.sqlite")
    with _app() as client:
        listed = client.get("/v1/projects", headers=AUTH)
        assert listed.status_code == 200, listed.text
        rejected = _post(
            client,
            f"/v1/projects/{stale_id}/retention",
            {"expected_measurement_at": march},
            "deadline-extend",
        )
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["detail"] == {"reason": "expired request", "idempotency_key": "deadline-extend"}
        assert march not in rejected.text
        assert _expiry(workspace, stale_id) == original
        opened = client.get(f"/v1/projects/{stale_id}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        assert opened.json()["revision"] == 2
        status_code, stored = _stored_ack(workspace / "sator.sqlite", "deadline-extend")
        assert status_code == 409, stored
        assert march not in stored
        kept = _post(
            client,
            f"/v1/projects/{matched_id}/retention",
            {"expected_measurement_at": march},
            "matched-extend",
        )
        assert kept.status_code == 201, kept.text
        assert kept.json() == matched_ack
        assert _expiry(workspace, matched_id) == march
        earlier = _post(
            client,
            f"/v1/projects/{longer_id}/retention",
            {"expected_measurement_at": march},
            "longer-first",
        )
        assert earlier.status_code == 201, earlier.text
        assert earlier.json() == longer_first
        later = _post(
            client,
            f"/v1/projects/{longer_id}/retention",
            {"expected_measurement_at": april},
            "longer-second",
        )
        assert later.status_code == 201, later.text
        assert later.json() == longer_second
        assert _expiry(workspace, longer_id) == april
        fresh = _extend(client, stale_id, june, "deadline-extend-again")
        assert fresh["expires_at"] == june
        assert fresh["revision"] == 2
        replayed = _post(
            client,
            f"/v1/projects/{stale_id}/retention",
            {"expected_measurement_at": june},
            "deadline-extend-again",
        )
        assert replayed.status_code == 201, replayed.text
        assert replayed.json() == fresh
        _advance(state, 31)
        assert state["now"].startswith("2027-01-08")
        available = client.get(f"/v1/projects/{stale_id}", headers=AUTH)
        assert available.status_code == 200, available.text
        assert available.json()["expires_at"] == june
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "server.log"
    proc = _start_server(workspace, port, log_path)
    try:
        _wait_ready(proc, base, log_path)
        replay = httpx.post(
            f"{base}/v1/projects/{stale_id}/retention",
            json={"expected_measurement_at": june},
            headers={**AUTH, "Idempotency-Key": "deadline-extend-again"},
            timeout=30.0,
        )
        assert replay.status_code == 201, replay.text
        assert replay.json() == fresh
        stale_again = httpx.post(
            f"{base}/v1/projects/{stale_id}/retention",
            json={"expected_measurement_at": march},
            headers={**AUTH, "Idempotency-Key": "deadline-extend"},
            timeout=30.0,
        )
        assert stale_again.status_code == 409, stale_again.text
        assert stale_again.json()["detail"]["reason"] == "expired request"
    finally:
        _stop_server(proc)


def test_v4_upgrade_then_restore_rejects_the_expired_measurement(tmp_path, monkeypatch):
    _exercise_v4_upgrade(tmp_path, monkeypatch, restored_before_upgrade=False)


def test_v4_restore_then_upgrade_rejects_the_expired_measurement(tmp_path, monkeypatch):
    _exercise_v4_upgrade(tmp_path, monkeypatch, restored_before_upgrade=True)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_server(workspace: Path, port: int, log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(
        {
            "SATOR_API_KEY": "pilot-key",
            "SATOR_DEPLOYMENT_OWNER": "pilot-lab",
            "SATOR_WORKSPACE_DIR": str(workspace),
            "SATOR_HTTP_HOST": "127.0.0.1",
            "SATOR_HTTP_PORT": str(port),
            "SATOR_ENABLE_TLS": "false",
            "LOG_LEVEL": "warning",
        }
    )
    log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "sator_os_engine.server"],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    proc._server_log = log  # type: ignore[attr-defined]
    return proc


def _stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)
    log = getattr(proc, "_server_log", None)
    if log is not None and not log.closed:
        log.close()


def _wait_ready(proc: subprocess.Popen, base: str, log_path: Path) -> None:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(log_path.read_text(encoding="utf-8", errors="replace")[-2000:])
        try:
            response = httpx.get(f"{base}/v1/projects", headers=AUTH, timeout=1.0)
        except httpx.HTTPError:
            time.sleep(0.2)
            continue
        if response.status_code == 200:
            return
        time.sleep(0.2)
    detail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if log_path.exists() else ""
    raise AssertionError(detail or "server did not accept a project list")
