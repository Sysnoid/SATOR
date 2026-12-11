"""Record a measurement once, replay it after restart, and keep the run identity."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock, Thread

import httpx
from fastapi.testclient import TestClient

from sator_os_engine.client import SatorClient
from sator_os_engine.projects.errors import ProjectError
from sator_os_engine.projects.service import ProjectService
from sator_os_engine.settings import get_settings

AUTH = {"x-api-key": "pilot-key"}
_ROOT = Path(__file__).resolve().parents[2]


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


def _configure(monkeypatch, workspace, owner="pilot-lab", api_key="pilot-key"):
    monkeypatch.setenv("SATOR_API_KEY", api_key)
    monkeypatch.setenv("SATOR_DEPLOYMENT_OWNER", owner)
    monkeypatch.setenv("SATOR_WORKSPACE_DIR", str(workspace))
    get_settings.cache_clear()


def _forget() -> None:
    import sator_os_engine.api.deps as deps

    if deps._executor is not None:
        deps._executor.shutdown(wait=True)
    deps._executor = None
    deps._job_store = None
    deps._idem_store = None
    deps._limiter = None
    get_settings.cache_clear()


def _app():
    from sator_os_engine.api.app import create_app
    from sator_os_engine.settings import Settings

    return TestClient(create_app(Settings()))


def _create(client: TestClient, key: str) -> dict:
    response = client.post(
        "/v1/projects",
        json={"title": "Two-factor panel screen", "decision": "Which factor moves panel strength enough to matter?"},
        headers={**AUTH, "Idempotency-Key": key},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _save(client: TestClient, project_id: str, revision: int, key: str):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        json={"expected_revision": revision, "design": _two_factor()},
        headers={**AUTH, "Idempotency-Key": key},
    )


def _ready(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        project = _create(client, "obs-create")
        saved = _save(client, project["project_id"], 1, "obs-plan")
        assert saved.status_code == 201, saved.text
        plan = saved.json()
        pending = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        )
        assert pending.status_code == 200, pending.text
    return workspace, project, plan, pending.json()["runs"]


def _reading(plan: dict, run: dict, *, revision: int, value: float, source: str, when: str) -> dict:
    actual = dict(run["settings"])
    actual["temp_c"] = run["settings"]["temp_c"] + 1.0
    return {
        "expected_revision": revision,
        "plan_id": plan["plan_id"],
        "run_id": run["run_id"],
        "actual_settings": actual,
        "measured_name": "panel strength",
        "measured_value": value,
        "units": "MPa",
        "measured_at": when,
        "source": source,
    }


def _post(client: TestClient, project_id: str, body: dict, key: str):
    return client.post(
        f"/v1/projects/{project_id}/observations",
        json=body,
        headers={**AUTH, "Idempotency-Key": key},
    )


def test_one_reading_leaves_pending_and_replays(tmp_path, monkeypatch):
    _workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    target = next(row for row in runs if row["role"] == "centre")
    body = _reading(plan, target, revision=2, value=12.5, source="bench notebook p.4", when="2026-12-08T08:30:00+00:00")
    with _app() as client:
        first = _post(client, project["project_id"], body, "s3-obs")
        assert first.status_code == 201, first.text
        recorded = first.json()
        assert recorded["revision"] == 3
        assert recorded["planned_settings"] == target["settings"]
        assert recorded["actual_settings"] == body["actual_settings"]
        assert recorded["measured_name"] == "panel strength"
        replay = _post(client, project["project_id"], body, "s3-obs")
        assert replay.status_code == 201, replay.text
        assert replay.json() == recorded
        pending = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert target["run_id"] not in {row["run_id"] for row in pending}
        assert len(pending) == len(runs) - 1
        repeat = _reading(
            plan,
            target,
            revision=3,
            value=13.0,
            source="intentional repeat",
            when="2026-12-08T09:00:00+00:00",
        )
        second = _post(client, project["project_id"], repeat, "s3-repeat")
        assert second.status_code == 201, second.text
        listed = client.get(
            f"/v1/projects/{project['project_id']}/observations",
            params={"plan_id": plan["plan_id"], "run_id": target["run_id"]},
            headers=AUTH,
        )
        assert listed.status_code == 200, listed.text
        observations = listed.json()["observations"]
        assert [row["observation_id"] for row in observations] == [
            recorded["observation_id"],
            second.json()["observation_id"],
        ]
        assert {row["run_id"] for row in observations} == {target["run_id"]}
        still = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert target["run_id"] not in {row["run_id"] for row in still}
        assert len(still) == len(runs) - 1


def test_stale_revision_can_be_corrected_and_a_changed_body_conflicts(tmp_path, monkeypatch):
    _workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    first_run, second_run = runs[0], runs[1]
    original = _reading(plan, first_run, revision=2, value=11.0, source="first", when="2026-12-08T08:30:00+00:00")
    with _app() as client:
        saved = _post(client, project["project_id"], original, "obs-keep")
        assert saved.status_code == 201, saved.text
        stale = _reading(plan, second_run, revision=2, value=11.5, source="stale", when="2026-12-08T08:40:00+00:00")
        rejected = _post(client, project["project_id"], stale, "obs-stale")
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["detail"]["reason"] == "revision conflict"
        assert rejected.json()["detail"]["current_revision"] == 3
        corrected = dict(stale)
        corrected["expected_revision"] = 3
        accepted = _post(client, project["project_id"], corrected, "obs-stale")
        assert accepted.status_code == 201, accepted.text
        assert accepted.json()["revision"] == 4
        changed = dict(original)
        changed["measured_value"] = 99.0
        conflict = _post(client, project["project_id"], changed, "obs-keep")
        assert conflict.status_code == 409, conflict.text
        assert conflict.json()["detail"]["reason"] == "idempotency conflict"
        later = _post(client, project["project_id"], original, "obs-keep")
        assert later.status_code == 201, later.text
        assert later.json() == saved.json()


def test_unknown_run_other_project_and_unit_mismatch(tmp_path, monkeypatch):
    workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    target = runs[0]
    with _app() as client:
        missing = _reading(plan, target, revision=2, value=12.5, source="missing", when="2026-12-08T08:30:00+00:00")
        missing["run_id"] = "R99"
        unknown = _post(client, project["project_id"], missing, "obs-missing")
        assert unknown.status_code == 404, unknown.text
        assert unknown.json()["detail"] == "run not found"
        mismatch = _reading(plan, target, revision=2, value=12.5, source="units", when="2026-12-08T08:30:00+00:00")
        mismatch["units"] = "psi"
        rejected = _post(client, project["project_id"], mismatch, "obs-units")
        assert rejected.status_code == 422, rejected.text
        assert rejected.json()["detail"] == "units must match the planned outcome unit"
        extra = _reading(plan, target, revision=2, value=12.5, source="extra", when="2026-12-08T08:30:00+00:00")
        extra["actual_settings"] = {**target["settings"], "oven": 1.0}
        names = _post(client, project["project_id"], extra, "obs-names")
        assert names.status_code == 422, names.text
        assert names.json()["detail"] == "actual_settings must match the planned factor names"
        other = _create(client, "obs-other-project")
        foreign = _reading(plan, target, revision=1, value=12.5, source="foreign", when="2026-12-08T08:30:00+00:00")
        moved = _post(client, other["project_id"], foreign, "obs-foreign")
        assert moved.status_code == 404, moved.text
        assert moved.json()["detail"] == "run not found"
    _forget()
    _configure(monkeypatch, workspace, owner="other-lab")
    with _app() as client:
        hidden = client.get(f"/v1/projects/{project['project_id']}/observations", headers=AUTH)
        assert hidden.status_code == 404, hidden.text
        denied = _post(
            client,
            project["project_id"],
            _reading(plan, target, revision=2, value=12.5, source="other", when="2026-12-08T08:30:00+00:00"),
            "obs-other-owner",
        )
        assert denied.status_code == 404, denied.text


def test_rotated_key_reads_the_same_owner_ledger(tmp_path, monkeypatch):
    workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    body = _reading(plan, runs[0], revision=2, value=12.5, source="bench", when="2026-12-08T08:30:00+00:00")
    with _app() as client:
        saved = _post(client, project["project_id"], body, "obs-rotate")
        assert saved.status_code == 201, saved.text
        invalid = client.get(
            f"/v1/projects/{project['project_id']}/observations",
            headers={"x-api-key": "wrong-key"},
        )
        assert invalid.status_code == 401, invalid.text
    _forget()
    _configure(monkeypatch, workspace, api_key="rotated-key")
    with _app() as client:
        opened = client.get(f"/v1/projects/{project['project_id']}", headers={"x-api-key": "rotated-key"})
        assert opened.status_code == 200, opened.text
        listed = client.get(
            f"/v1/projects/{project['project_id']}/observations",
            headers={"x-api-key": "rotated-key"},
        )
        assert listed.status_code == 200, listed.text
        assert listed.json()["observations"][0]["observation_id"] == saved.json()["observation_id"]
        stale_key = client.get(
            f"/v1/projects/{project['project_id']}/observations",
            headers={"x-api-key": "pilot-key"},
        )
        assert stale_key.status_code == 401, stale_key.text


def test_concurrent_writers_leave_one_revision_conflict(tmp_path, monkeypatch):
    workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    service = ProjectService(workspace, "pilot-lab")
    outcomes: list[tuple[str, tuple]] = []
    guard = Lock()

    def write(run: dict, key: str) -> None:
        body = _reading(plan, run, revision=2, value=10.0, source=key, when="2026-12-08T08:30:00+00:00")
        try:
            result = (
                "ok",
                service.record_observation(
                    project["project_id"],
                    expected_revision=2,
                    plan_id=body["plan_id"],
                    run_id=body["run_id"],
                    actual_settings=body["actual_settings"],
                    measured_name=body["measured_name"],
                    measured_value=body["measured_value"],
                    units=body["units"],
                    measured_at=body["measured_at"],
                    source=body["source"],
                    idempotency_key=key,
                    method="POST",
                    path=f"/v1/projects/{project['project_id']}/observations",
                    body=body,
                ),
            )
        except ProjectError as exc:
            result = ("err", exc.status_code, exc.detail)
        with guard:
            outcomes.append((key, result))

    threads = [Thread(target=write, args=(runs[0], "race-a")), Thread(target=write, args=(runs[1], "race-b"))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wins = [item for item in outcomes if item[1][0] == "ok"]
    losses = [item for item in outcomes if item[1][0] == "err"]
    assert len(wins) == 1
    assert len(losses) == 1
    assert losses[0][1][1] == 409
    assert losses[0][1][2]["reason"] == "revision conflict"
    loser_key = losses[0][0]
    loser_run = runs[0] if loser_key == "race-a" else runs[1]
    corrected = _reading(
        plan,
        loser_run,
        revision=losses[0][1][2]["current_revision"],
        value=10.0,
        source=loser_key,
        when="2026-12-08T08:30:00+00:00",
    )
    status, _saved = service.record_observation(
        project["project_id"],
        expected_revision=corrected["expected_revision"],
        plan_id=corrected["plan_id"],
        run_id=corrected["run_id"],
        actual_settings=corrected["actual_settings"],
        measured_name=corrected["measured_name"],
        measured_value=corrected["measured_value"],
        units=corrected["units"],
        measured_at=corrected["measured_at"],
        source=corrected["source"],
        idempotency_key=loser_key,
        method="POST",
        path=f"/v1/projects/{project['project_id']}/observations",
        body=corrected,
    )
    assert status == 201
    listed = service.list_observations(project["project_id"])
    assert len(listed["observations"]) == 2
    assert {row["run_id"] for row in listed["observations"]} == {runs[0]["run_id"], runs[1]["run_id"]}
    remaining = service.pending_runs(project["project_id"])["runs"]
    assert len(remaining) == len(runs) - 2


class _TestClientTransport(httpx.BaseTransport):
    def __init__(self, client: TestClient) -> None:
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        headers = {
            name: value
            for name, value in request.headers.items()
            if name.lower() in {"x-api-key", "idempotency-key", "content-type"}
        }
        response = self._client.request(
            request.method,
            request.url.raw_path.decode(),
            content=request.content,
            headers=headers,
        )
        return httpx.Response(response.status_code, content=response.content)


def test_python_client_records_and_lists(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _two_factor()
    with _app() as app_client:
        http = httpx.Client(
            transport=_TestClientTransport(app_client),
            base_url="http://sator.test",
            headers=AUTH,
        )
        with SatorClient("http://sator.test", "pilot-key", http=http) as sator:
            created = sator.create_project(
                "Two-factor panel screen",
                "Which factor moves panel strength enough to matter?",
                idempotency_key="client-create",
            )
            saved = sator.save_plan(created["project_id"], design, expected_revision=1, idempotency_key="client-plan")
            pending = sator.pending_runs(created["project_id"])
            target = next(row for row in pending["runs"] if row["role"] == "centre")
            body = _reading(
                saved,
                target,
                revision=saved["revision"],
                value=12.5,
                source="client",
                when="2026-12-08T08:30:00+00:00",
            )
            recorded = sator.record_observation(created["project_id"], body, idempotency_key="client-obs")
            replay = sator.record_observation(created["project_id"], body, idempotency_key="client-obs")
            assert replay == recorded
            listed = sator.list_observations(created["project_id"], plan_id=saved["plan_id"], run_id=target["run_id"])
            assert listed["observations"][0]["observation_id"] == recorded["observation_id"]
            assert target["run_id"] not in {row["run_id"] for row in sator.pending_runs(created["project_id"])["runs"]}


def test_boolean_measured_value_is_rejected_and_the_key_can_be_reused(tmp_path, monkeypatch):
    _workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    target = runs[0]
    with _app() as client:
        opened = client.get(f"/v1/projects/{project['project_id']}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        revision = opened.json()["revision"]
        pending_ids = [row["run_id"] for row in runs]
        for flag in (True, False):
            body = _reading(
                plan,
                target,
                revision=revision,
                value=12.5,
                source="boolean",
                when="2026-12-08T08:30:00+00:00",
            )
            body["measured_value"] = flag
            rejected = _post(client, project["project_id"], body, "obs-boolean")
            assert rejected.status_code == 422, rejected.text
            again = client.get(f"/v1/projects/{project['project_id']}", headers=AUTH)
            assert again.json()["revision"] == revision
            ledger = client.get(f"/v1/projects/{project['project_id']}/observations", headers=AUTH)
            assert ledger.status_code == 200, ledger.text
            assert ledger.json()["observations"] == []
            pending = client.get(
                f"/v1/projects/{project['project_id']}/runs",
                params={"status": "pending"},
                headers=AUTH,
            )
            assert [row["run_id"] for row in pending.json()["runs"]] == pending_ids
        numeric = _reading(
            plan,
            target,
            revision=revision,
            value=12.5,
            source="boolean",
            when="2026-12-08T08:30:00+00:00",
        )
        accepted = _post(client, project["project_id"], numeric, "obs-boolean")
        assert accepted.status_code == 201, accepted.text
        assert accepted.json()["measured_value"] == 12.5
        assert accepted.json()["revision"] == revision + 1


def test_ledger_orders_stored_instants_and_keeps_the_original_timestamp(tmp_path, monkeypatch):
    workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    target = runs[0]
    stored = (
        ("obs_bbbbbbbbbbbb", "2026-12-08T08:00:00+00:00"),
        ("obs_aaaaaaaaaaaa", "2026-12-08T10:00:00+02:00"),
        ("obs_dddddddddddd", "2026-12-08T08:00:00.600000+00:00"),
        ("obs_cccccccccccc", "2026-12-08T10:00:00.500000+02:00"),
        ("obs_eeeeeeeeeeee", "2026-12-08T08:30:00+00:00"),
    )
    _insert_v3_observations(workspace, project["project_id"], plan["plan_id"], target, stored)
    with _app() as client:
        posted = _reading(
            plan,
            target,
            revision=2,
            value=9.5,
            source="offset clock",
            when="2026-12-08T09:00:00+02:00",
        )
        saved = _post(client, project["project_id"], posted, "obs-offset")
        assert saved.status_code == 201, saved.text
        assert saved.json()["measured_at"] == "2026-12-08T09:00:00+02:00"
        listed = client.get(
            f"/v1/projects/{project['project_id']}/observations",
            params={"run_id": target["run_id"]},
            headers=AUTH,
        )
        assert listed.status_code == 200, listed.text
        observations = listed.json()["observations"]
    assert [row["measured_at"] for row in observations] == [
        "2026-12-08T09:00:00+02:00",
        "2026-12-08T10:00:00+02:00",
        "2026-12-08T08:00:00+00:00",
        "2026-12-08T10:00:00.500000+02:00",
        "2026-12-08T08:00:00.600000+00:00",
        "2026-12-08T08:30:00+00:00",
    ]
    assert [row["observation_id"] for row in observations[1:3]] == ["obs_aaaaaaaaaaaa", "obs_bbbbbbbbbbbb"]


def test_submicrosecond_timestamps_keep_order_across_offsets(tmp_path, monkeypatch):
    workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    target = runs[0]
    _insert_v3_observations(
        workspace,
        project["project_id"],
        plan["plan_id"],
        target,
        (
            ("obs_bbbbbbbbbbbb", "2026-12-08T08:00:00.123456001+00:00"),
            ("obs_aaaaaaaaaaaa", "2026-12-08T10:00:00.123456001+02:00"),
            ("obs_cccccccccccc", "2026-12-08T08:00:00.123456009+00:00"),
        ),
    )
    with _app() as client:
        fresh = _reading(
            plan,
            target,
            revision=2,
            value=11.0,
            source="finer clock",
            when="2026-12-08T08:00:00.123456005+00:00",
        )
        saved = _post(client, project["project_id"], fresh, "obs-finer")
        assert saved.status_code == 201, saved.text
        assert saved.json()["measured_at"] == "2026-12-08T08:00:00.123456005+00:00"
        listed = client.get(
            f"/v1/projects/{project['project_id']}/observations",
            params={"run_id": target["run_id"]},
            headers=AUTH,
        )
        assert listed.status_code == 200, listed.text
        stamps = [row["measured_at"] for row in listed.json()["observations"]]
    assert stamps == [
        "2026-12-08T10:00:00.123456001+02:00",
        "2026-12-08T08:00:00.123456001+00:00",
        "2026-12-08T08:00:00.123456005+00:00",
        "2026-12-08T08:00:00.123456009+00:00",
    ]


def test_compact_and_comma_offsets_stay_on_the_ledger(tmp_path, monkeypatch):
    workspace, project, plan, runs = _ready(tmp_path, monkeypatch)
    target = runs[0]
    _insert_v3_observations(
        workspace,
        project["project_id"],
        plan["plan_id"],
        target,
        (
            ("obs_aaaaaaaaaaaa", "2026-12-08T08:00:00.123456009+0000"),
            ("obs_bbbbbbbbbbbb", "2026-12-08T08:00:00,123456001+00:00"),
        ),
    )
    with _app() as client:
        fresh = _reading(
            plan,
            target,
            revision=2,
            value=11.0,
            source="compact clock",
            when="2026-12-08T10:00:00.123456005+0200",
        )
        saved = _post(client, project["project_id"], fresh, "obs-compact")
        assert saved.status_code == 201, saved.text
        assert saved.json()["measured_at"] == "2026-12-08T10:00:00.123456005+0200"
        missing_offset = _reading(
            plan,
            target,
            revision=2,
            value=11.0,
            source="compact clock",
            when="2026-12-08T10:00:00.123456005",
        )
        rejected = _post(client, project["project_id"], missing_offset, "obs-no-offset")
        assert rejected.status_code == 422, rejected.text
        listed = client.get(f"/v1/projects/{project['project_id']}/observations", headers=AUTH)
        assert listed.status_code == 200, listed.text
        stamps = [row["measured_at"] for row in listed.json()["observations"]]
    assert stamps == [
        "2026-12-08T08:00:00,123456001+00:00",
        "2026-12-08T10:00:00.123456005+0200",
        "2026-12-08T08:00:00.123456009+0000",
    ]


def _insert_v3_observations(
    workspace, project_id: str, plan_id: str, run: dict, rows: tuple[tuple[str, str], ...]
) -> None:
    import json
    import sqlite3

    connection = sqlite3.connect(workspace / "sator.sqlite")
    connection.execute("PRAGMA foreign_keys = ON")
    planned = json.dumps(run["settings"], sort_keys=True, separators=(",", ":"))
    connection.executemany(
        """
        INSERT INTO observations (
            observation_id, project_id, plan_id, run_id, owner_id, measured_name, measured_value,
            units, measured_at, source, actual_settings_json, planned_settings_json, created_revision
        ) VALUES (?, ?, ?, ?, 'pilot-lab', 'panel strength', 1.0, 'MPa', ?, 'already stored', ?, ?, 3)
        """,
        [
            (observation_id, project_id, plan_id, run["run_id"], measured_at, planned, planned)
            for observation_id, measured_at in rows
        ],
    )
    connection.commit()
    connection.close()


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
        cwd=_ROOT,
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


def test_lost_observation_replays_after_process_restart(tmp_path):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    first_log = tmp_path / "server-a.log"
    second_log = tmp_path / "server-b.log"
    first = _start_server(workspace, port, first_log)
    second = None
    try:
        _wait_ready(first, base, first_log)
        with SatorClient(base, "pilot-key", timeout=30.0) as client:
            created = client.create_project(
                "Two-factor panel screen",
                "Which factor moves panel strength enough to matter?",
                idempotency_key="restart-create",
            )
            saved = client.save_plan(
                created["project_id"],
                _two_factor(),
                expected_revision=1,
                idempotency_key="restart-plan",
            )
            pending = client.pending_runs(created["project_id"])["runs"]
            target = next(row for row in pending if row["role"] == "centre")
            body = _reading(
                saved,
                target,
                revision=saved["revision"],
                value=12.5,
                source="bench notebook p.4",
                when="2026-12-08T08:30:00+00:00",
            )
            recorded = client.record_observation(created["project_id"], body, idempotency_key="restart-obs")
        _stop_server(first)
        first = None
        stored = _observation_count(workspace)
        assert stored == 1
        second = _start_server(workspace, port, second_log)
        _wait_ready(second, base, second_log)
        with SatorClient(base, "pilot-key", timeout=30.0) as client:
            replay = client.record_observation(created["project_id"], body, idempotency_key="restart-obs")
            assert replay == recorded
            assert _observation_count(workspace) == 1
            opened = client.open_project(created["project_id"])
            assert opened["revision"] == recorded["revision"]
            remaining = client.pending_runs(created["project_id"])["runs"]
            assert target["run_id"] not in {row["run_id"] for row in remaining}
            assert len(remaining) == len(pending) - 1
            repeat = _reading(
                saved,
                target,
                revision=replay["revision"],
                value=13.0,
                source="intentional repeat",
                when="2026-12-08T09:00:00+00:00",
            )
            second_reading = client.record_observation(created["project_id"], repeat, idempotency_key="restart-repeat")
            listed = client.list_observations(
                created["project_id"],
                plan_id=saved["plan_id"],
                run_id=target["run_id"],
            )
            assert [row["observation_id"] for row in listed["observations"]] == [
                recorded["observation_id"],
                second_reading["observation_id"],
            ]
            assert listed["observations"][0]["run_id"] == target["run_id"]
            assert listed["observations"][1]["planned_settings"] == target["settings"]
    finally:
        _stop_server(first)
        _stop_server(second)


def _observation_count(workspace: Path) -> int:
    import sqlite3

    connection = sqlite3.connect(workspace / "sator.sqlite")
    count = connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    connection.close()
    return int(count)
