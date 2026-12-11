"""Save a screening sheet and reopen it from a second service instance."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import Thread

import httpx
from fastapi.testclient import TestClient

from sator_os_engine.client import SatorClient
from sator_os_engine.core.models.design import DesignRequest
from sator_os_engine.projects.errors import ProjectError
from sator_os_engine.projects.service import ProjectService, canonical_json, request_fingerprint
from sator_os_engine.settings import Settings, get_settings

AUTH = {"x-api-key": "pilot-key"}


def _two_factor(**overrides) -> dict:
    payload = {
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
    payload.update(overrides)
    return payload


def _blocking() -> dict:
    return {
        "intent": "screening",
        "n": 12,
        "seed": 7,
        "centre_replicates": 3,
        "reserve": 1,
        "measure": "drying time",
        "outcome_unit": "min",
        "search_space": {
            "parameters": [
                {"name": "gap_mm", "type": "float", "min": 0.0, "max": 1.0, "unit": "mm"},
                {"name": "temp_c", "type": "float", "min": 20.0, "max": 40.0, "unit": "°C"},
                {"name": "oven", "type": "float", "min": 0.0, "max": 1.0, "unit": "", "hard_to_change": True},
            ]
        },
    }


def create_app():
    from sator_os_engine.api.app import create_app as _create_app

    return _create_app(Settings())


def _configure(monkeypatch, workspace, owner="pilot-lab"):
    monkeypatch.setenv("SATOR_API_KEY", "pilot-key")
    monkeypatch.setenv("SATOR_DEPLOYMENT_OWNER", owner)
    monkeypatch.setenv("SATOR_WORKSPACE_DIR", str(workspace))
    get_settings.cache_clear()


def forget_process_memory() -> None:
    """Drop in-process job, idempotency, and executor state between service instances."""
    import sator_os_engine.api.deps as deps

    if deps._executor is not None:
        deps._executor.shutdown(wait=True)
    deps._executor = None
    deps._job_store = None
    deps._idem_store = None
    deps._limiter = None
    get_settings.cache_clear()


def _client(*, raise_server_exceptions: bool = True):
    return TestClient(create_app(), raise_server_exceptions=raise_server_exceptions)


def _create(client: TestClient, key: str, title: str = "Two-factor panel screen") -> dict:
    response = client.post(
        "/v1/projects",
        json={"title": title, "decision": "Which factor moves panel strength enough to matter?"},
        headers={**AUTH, "Idempotency-Key": key},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _save(client: TestClient, project_id: str, design: dict, revision: int, key: str):
    return client.post(
        f"/v1/projects/{project_id}/plans",
        json={"expected_revision": revision, "design": design},
        headers={**AUTH, "Idempotency-Key": key},
    )


def test_second_instance_reopens_the_saved_sheet(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _two_factor()
    with _client() as first:
        screened = first.post("/v1/design", json=design, headers=AUTH)
        assert screened.status_code == 200, screened.text
        created = _create(first, "create-sheet")
        again = _create(first, "create-sheet")
        assert again == created
        assert len(first.get("/v1/projects", headers=AUTH).json()["projects"]) == 1
        saved = _save(first, created["project_id"], design, 1, "plan-sheet")
        assert saved.status_code == 201, saved.text
        body = saved.json()
        assert body["plan"] == screened.json()
        assert body["run_ids"] == ["R01", "R02", "R03", "R04", "R05", "R06"]
        assert body["pending_run_ids"] == body["run_ids"]
        assert body["revision"] == 2
        replay = _save(first, created["project_id"], design, 1, "plan-sheet")
        assert replay.status_code == 201, replay.text
        assert replay.json() == body

    forget_process_memory()
    _configure(monkeypatch, workspace)
    import sator_os_engine.projects.service as service

    def _planner_must_not_run(*_args, **_kwargs):
        raise AssertionError("reopen must use the saved plan")

    monkeypatch.setattr(service, "execute_design", _planner_must_not_run)
    with _client() as second:
        opened = second.get(f"/v1/projects/{created['project_id']}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        project = opened.json()
        assert project["revision"] == 2
        assert project["plans"][0]["plan"] == body["plan"]
        assert project["plans"][0]["design"] == design
        assert project["plans"][0]["plan"]["reserved_slots"] == body["plan"]["reserved_slots"]
        assert project["pending_summary"]["pending_runs"] == 6
        pending = second.get(
            f"/v1/projects/{created['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        )
        assert pending.status_code == 200, pending.text
        runs = pending.json()["runs"]
        by_id = {row["run_id"]: row for row in runs}
        for original in body["plan"]["run_sheet"]:
            recovered = by_id[original["run_id"]]
            assert recovered["plan_id"] == body["plan_id"]
            assert recovered["settings"] == original["settings"]
            assert recovered["units"] == original["units"]
            assert recovered["replicate_group"] == original["replicate_group"]
            assert recovered["replicate_index"] == original["replicate_index"]
            assert recovered["physical_run_id"] == f"{body['plan_id']}:{original['run_id']}"
        assert all(slot["run_id"] is None for slot in body["plan"]["reserved_slots"])
        assert len(runs) == len(body["plan"]["run_sheet"])


def test_two_plans_keep_distinct_r01_labels(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _two_factor()
    with _client() as client:
        project = _create(client, "create-two")
        first = _save(client, project["project_id"], design, 1, "plan-a").json()
        second = _save(client, project["project_id"], _two_factor(seed=5), 2, "plan-b")
        assert second.status_code == 201, second.text
        other = second.json()
        assert first["run_ids"][0] == other["run_ids"][0] == "R01"
        assert first["plan_id"] != other["plan_id"]
        pending = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        )
        labels = [(row["plan_id"], row["run_id"]) for row in pending.json()["runs"]]
        assert (first["plan_id"], "R01") in labels
        assert (other["plan_id"], "R01") in labels
        assert len(labels) == 12


def test_saved_refusal_has_no_pending_runs(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _two_factor()
    design["search_space"]["parameters"][0]["resolution"] = 1.0
    with _client() as client:
        screened = client.post("/v1/design", json=design, headers=AUTH)
        assert screened.json()["status"] == "levels_collapsed"
        project = _create(client, "create-refusal")
        saved = _save(client, project["project_id"], design, 1, "plan-refusal")
        assert saved.status_code == 201, saved.text
        body = saved.json()
        assert body["status"] == "levels_collapsed"
        assert body["plan"] == screened.json()
        assert body["run_ids"] == []
        assert body["pending_run_ids"] == []
        assert body["revision"] == 2
        opened = client.get(f"/v1/projects/{project['project_id']}", headers=AUTH).json()
        assert opened["plans"][0]["plan"]["run_sheet"] == []
        assert opened["plans"][0]["status"] == "levels_collapsed"
        assert opened["pending_summary"]["pending_runs"] == 0
        pending = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        )
        assert pending.json()["runs"] == []


def test_needs_blocking_keeps_the_treatment_list_out_of_pending(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _blocking()
    with _client() as client:
        screened = client.post("/v1/design", json=design, headers=AUTH)
        assert screened.status_code == 200, screened.text
        reference = screened.json()
        assert reference["status"] == "needs_blocking"
        assert reference["run_sheet"]
        project = _create(client, "create-block")
        saved = _save(client, project["project_id"], design, 1, "plan-block")
        assert saved.status_code == 201, saved.text
        body = saved.json()
        assert body["plan"] == reference
        assert body["run_ids"] == [row["run_id"] for row in reference["run_sheet"]]
        assert body["pending_run_ids"] == []
        warning = body["plan"]["manager"]["summary"].lower()
        assert "split-plot" in warning or "blocking" in warning
        opened = client.get(f"/v1/projects/{project['project_id']}", headers=AUTH).json()
        assert opened["plans"][0]["plan"] == reference
        assert opened["pending_summary"]["pending_runs"] == 0
        pending = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        )
        assert pending.json()["runs"] == []


def test_failed_plan_write_leaves_the_project_unchanged(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _two_factor()
    with _client(raise_server_exceptions=False) as client:
        project = _create(client, "create-fail")
        original = ProjectService_persist()

        def fail(self, connection, *args, **kwargs):
            original(self, connection, *args, **kwargs)
            raise RuntimeError("injected write failure")

        monkeypatch.setattr("sator_os_engine.projects.service.ProjectService._persist_plan", fail)
        try:
            failed = _save(client, project["project_id"], design, 1, "plan-fail")
        finally:
            monkeypatch.undo()
        assert failed.status_code == 500, failed.text
        opened = client.get(f"/v1/projects/{project['project_id']}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        assert opened.json()["revision"] == 1
        assert opened.json()["plans"] == []
        saved = _save(client, project["project_id"], design, 1, "plan-fail")
        assert saved.status_code == 201, saved.text
        assert saved.json()["revision"] == 2
        listed = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        )
        assert len(listed.json()["runs"]) == 6


def ProjectService_persist():
    from sator_os_engine.projects.service import ProjectService

    return ProjectService._persist_plan


def test_other_owner_cannot_see_the_project(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace, owner="lab-a")
    with _client() as first:
        project = _create(first, "create-owner")
        project_id = project["project_id"]
    forget_process_memory()
    _configure(monkeypatch, workspace, owner="lab-b")
    with _client() as second:
        assert second.get("/v1/projects", headers=AUTH).json()["projects"] == []
        hidden = second.get(f"/v1/projects/{project_id}", headers=AUTH)
        assert hidden.status_code == 404
        assert hidden.json()["detail"] == "project not found"
        stolen = _save(second, project_id, _two_factor(), 1, "create-owner")
        assert stolen.status_code == 404
    forget_process_memory()
    _configure(monkeypatch, workspace, owner="lab-a")
    with _client() as returned:
        opened = returned.get(f"/v1/projects/{project_id}", headers=AUTH)
        assert opened.status_code == 200, opened.text
        assert opened.json()["revision"] == 1
        assert opened.json()["plans"] == []


def test_one_shot_design_does_not_persist(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _client() as client:
        screened = client.post("/v1/design", json=_two_factor(), headers=AUTH)
        assert screened.status_code == 200, screened.text
        assert not (workspace / "sator.sqlite").exists()
        space = client.post(
            "/v1/design",
            json={
                "n": 4,
                "seed": 1,
                "search_space": {
                    "parameters": [
                        {"name": "a", "type": "float", "min": 0.0, "max": 1.0},
                        {"name": "b", "type": "float", "min": 0.0, "max": 1.0},
                    ]
                },
            },
            headers=AUTH,
        )
        assert space.status_code == 200, space.text
        assert set(space.json()) == {"candidates", "X", "diagnostics"}
        assert client.get("/v1/projects", headers=AUTH).json()["projects"] == []


def test_same_key_on_a_second_project_conflicts(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _two_factor()
    with _client() as client:
        first = _create(client, "create-a", title="First study")
        second = _create(client, "create-b", title="Second study")
        saved = _save(client, first["project_id"], design, 1, "shared-plan")
        assert saved.status_code == 201, saved.text
        conflict = _save(client, second["project_id"], design, 1, "shared-plan")
        assert conflict.status_code == 409, conflict.text
        assert conflict.json()["detail"]["reason"] == "idempotency conflict"
        opened = client.get(f"/v1/projects/{second['project_id']}", headers=AUTH).json()
        assert opened["revision"] == 1
        assert opened["plans"] == []
        replay = _save(client, first["project_id"], design, 1, "shared-plan")
        assert replay.json() == saved.json()
        later = _save(client, first["project_id"], _two_factor(seed=9), 2, "later-plan")
        assert later.status_code == 201, later.text
        assert later.json()["revision"] == 3
        replay_after = _save(client, first["project_id"], design, 1, "shared-plan")
        assert replay_after.json() == saved.json()
        assert client.get(f"/v1/projects/{first['project_id']}", headers=AUTH).json()["revision"] == 3


def test_stale_revision_can_be_corrected_with_the_same_key(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _client() as client:
        project = _create(client, "create-stale")
        stale = _save(client, project["project_id"], _two_factor(), 4, "plan-stale")
        assert stale.status_code == 409, stale.text
        assert stale.json()["detail"]["reason"] == "revision conflict"
        assert stale.json()["detail"]["current_revision"] == 1
        corrected = _save(client, project["project_id"], _two_factor(), 1, "plan-stale")
        assert corrected.status_code == 201, corrected.text
        assert corrected.json()["revision"] == 2


class _TestClientTransport(httpx.BaseTransport):
    """Send the real Python client through an in-process service instance."""

    def __init__(self, client: TestClient) -> None:
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.decode()
        headers = {
            name: value
            for name, value in request.headers.items()
            if name.lower() in {"x-api-key", "idempotency-key", "content-type"}
        }
        response = self._client.request(request.method, path, content=request.content, headers=headers)
        return httpx.Response(response.status_code, content=response.content)


def test_python_client_saves_and_reopens(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _two_factor()
    with _client() as app_client:
        http = httpx.Client(
            transport=_TestClientTransport(app_client),
            base_url="http://sator.test",
            headers=AUTH,
        )
        with SatorClient("http://sator.test", "pilot-key", http=http) as sator:
            screened = sator.design(design)
            created = sator.create_project(
                "Two-factor panel screen",
                "Which factor moves panel strength enough to matter?",
                idempotency_key="client-create",
            )
            saved = sator.save_plan(
                created["project_id"],
                design,
                expected_revision=1,
                idempotency_key="client-plan",
            )
            assert saved["plan"] == screened
            forget_process_memory()
            _configure(monkeypatch, workspace)
            opened = sator.open_project(created["project_id"])
            assert opened["plans"][0]["plan"] == saved["plan"]
            pending = sator.pending_runs(created["project_id"])
            assert [row["run_id"] for row in pending["runs"]] == saved["run_ids"]
            listed = sator.list_projects()
            assert listed["projects"][0]["project_id"] == created["project_id"]


def test_plan_retry_does_not_call_the_planner(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _two_factor()
    with _client() as client:
        project = _create(client, "create-retry")
        saved = _save(client, project["project_id"], design, 1, "plan-retry")
        assert saved.status_code == 201, saved.text
        calls = {"n": 0}

        def unavailable(*_args, **_kwargs):
            calls["n"] += 1
            raise RuntimeError("planner unavailable")

        monkeypatch.setattr("sator_os_engine.projects.service.execute_design", unavailable)
        replay = _save(client, project["project_id"], design, 1, "plan-retry")
        other = _create(client, "create-other", title="Second study")
        conflict = _save(client, other["project_id"], design, 1, "plan-retry")
        missing = _save(client, "prj_missing00000", design, 1, "plan-retry")
    assert replay.status_code == 201, replay.text
    assert replay.json() == saved.json()
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()["detail"]["reason"] == "idempotency conflict"
    assert missing.status_code == 404, missing.text
    assert calls["n"] == 0


def test_open_and_pending_read_one_revision(tmp_path):
    workspace = tmp_path / "lab"
    design = _two_factor()
    model = DesignRequest.model_validate(design)
    writer = ProjectService(workspace, "pilot-lab")
    _, project = writer.create_project(
        title="Snapshot study",
        decision="Read one revision.",
        idempotency_key="snap-create",
        method="POST",
        path="/v1/projects",
        body={"title": "Snapshot study", "decision": "Read one revision."},
    )
    project_id = project["project_id"]
    _, first = _direct_plan(writer, project_id, design, model, 1, "snap-plan-1")
    saved_ids: dict[str, str] = {}

    def barrier(stage: str) -> None:
        if stage == "open-plans" and "second" not in saved_ids:
            _, saved = _direct_plan(writer, project_id, design, model, 2, "snap-plan-2")
            saved_ids["second"] = saved["plan_id"]
        elif stage == "pending-runs" and "third" not in saved_ids:
            _, saved = _direct_plan(writer, project_id, design, model, 3, "snap-plan-3")
            saved_ids["third"] = saved["plan_id"]

    reader = ProjectService(workspace, "pilot-lab", read_barrier=barrier)
    opened = reader.open_project(project_id)
    assert opened["revision"] == 2
    assert [item["plan_id"] for item in opened["plans"]] == [first["plan_id"]]
    assert opened["pending_summary"]["pending_runs"] == 6
    pending = reader.pending_runs(project_id)
    assert pending["revision"] == 3
    assert len(pending["runs"]) == 12
    assert {row["plan_id"] for row in pending["runs"]} == {first["plan_id"], saved_ids["second"]}
    assert saved_ids["third"] not in {row["plan_id"] for row in pending["runs"]}
    fresh = ProjectService(workspace, "pilot-lab")
    later = fresh.open_project(project_id)
    assert later["revision"] == 4
    assert len(later["plans"]) == 3
    assert fresh.pending_runs(project_id)["revision"] == 4
    assert len(fresh.pending_runs(project_id)["runs"]) == 18


def test_plan_order_follows_creation_not_plan_id(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    issued = iter(("prj_100000000001", "pln_ffffffffffff", "pln_000000000000"))
    monkeypatch.setattr("sator_os_engine.projects.service._new_id", lambda _prefix: next(issued))
    monkeypatch.setattr("sator_os_engine.projects.service._now", lambda: "2026-12-08T08:00:00+00:00")
    design = _two_factor()
    with _client() as client:
        project = _create(client, "create-order")
        first = _save(client, project["project_id"], design, 1, "order-a")
        second = _save(client, project["project_id"], _two_factor(seed=9), 2, "order-b")
        assert first.status_code == 201, first.text
        assert second.status_code == 201, second.text
        first_id = first.json()["plan_id"]
        second_id = second.json()["plan_id"]
        assert first_id == "pln_ffffffffffff"
        assert second_id == "pln_000000000000"
        opened = client.get(f"/v1/projects/{project['project_id']}", headers=AUTH).json()
        assert [item["plan_id"] for item in opened["plans"]] == [first_id, second_id]
        runs = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
    assert [row["plan_id"] for row in runs[:6]] == [first_id] * 6
    assert [row["plan_id"] for row in runs[6:]] == [second_id] * 6
    assert [row["run_order"] for row in runs[:6]] == list(range(1, 7))
    assert [row["run_id"] for row in runs[:6]] == [f"R{index:02d}" for index in range(1, 7)]
    assert [row["run_order"] for row in runs[6:]] == list(range(1, 7))


def test_interrupted_schema_creation_recovers(tmp_path):
    workspace = tmp_path / "partial"
    workspace.mkdir()
    connection = sqlite3.connect(workspace / "sator.sqlite")
    connection.execute("CREATE TABLE schema_meta (version INTEGER NOT NULL)")
    connection.execute(
        """
        CREATE TABLE projects (
            project_id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            title TEXT NOT NULL,
            decision TEXT NOT NULL,
            revision INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            expires_at TEXT
        )
        """
    )
    connection.execute("CREATE TABLE plans (plan_id TEXT PRIMARY KEY)")
    connection.commit()
    connection.close()
    service = ProjectService(workspace, "pilot-lab")
    status, _created = service.create_project(
        title="Recovered study",
        decision="The workspace can be opened.",
        idempotency_key="recover-1",
        method="POST",
        path="/v1/projects",
        body={"title": "Recovered study", "decision": "The workspace can be opened."},
    )
    assert status == 201
    assert service.list_projects()["projects"][0]["title"] == "Recovered study"
    stored = sqlite3.connect(workspace / "sator.sqlite")
    version = stored.execute("SELECT version FROM schema_meta").fetchone()[0]
    stored.close()
    assert version == 8


def test_unsupported_schema_is_not_rebuilt(tmp_path):
    workspace = tmp_path / "kept"
    service = ProjectService(workspace, "pilot-lab")
    service.create_project(
        title="Keep me",
        decision="A later schema must not wipe this study.",
        idempotency_key="keep-1",
        method="POST",
        path="/v1/projects",
        body={"title": "Keep me", "decision": "A later schema must not wipe this study."},
    )
    connection = sqlite3.connect(workspace / "sator.sqlite")
    connection.execute("UPDATE schema_meta SET version = 99")
    connection.commit()
    connection.close()
    try:
        service.list_projects()
    except ProjectError as exc:
        assert exc.status_code == 503
        assert exc.detail == "unsupported project schema"
    else:
        raise AssertionError("a future schema was opened")
    try:
        service.list_projects()
    except ProjectError as exc:
        assert exc.status_code == 503
    else:
        raise AssertionError("the rejected schema stayed locked")
    kept = sqlite3.connect(workspace / "sator.sqlite")
    count = kept.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    kept.close()
    assert count == 1


def test_concurrent_first_open_initializes_once(tmp_path):
    workspace = tmp_path / "fresh"
    errors: list[BaseException] = []

    def open_one() -> None:
        try:
            ProjectService(workspace, "pilot-lab").list_projects()
        except BaseException as exc:  # noqa: BLE001 - the test reports every thread failure
            errors.append(exc)

    threads = [Thread(target=open_one) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    service = ProjectService(workspace, "pilot-lab")
    status, _created = service.create_project(
        title="First study",
        decision="Concurrent opens left one schema.",
        idempotency_key="race-1",
        method="POST",
        path="/v1/projects",
        body={"title": "First study", "decision": "Concurrent opens left one schema."},
    )
    assert status == 201
    assert len(service.list_projects()["projects"]) == 1


_PRESERVED_PROJECT = (
    "prj_aaaabbbbcccc",
    "pilot-lab",
    "Preserved study",
    "Keep both saved plans.",
    3,
    "2026-12-08T08:00:00+00:00",
    "2026-12-08T08:05:00+00:00",
    None,
)
_PRESERVED_PLANS = (
    (
        "pln_111111111111",
        "prj_aaaabbbbcccc",
        "pilot-lab",
        "ready",
        "0.2.1",
        4,
        '{"intent":"screening","label":"first"}',
        '{"status":"ready","run_sheet":[{"run_id":"R01"}]}',
        "2026-12-08T08:01:00+00:00",
    ),
    (
        "pln_222222222222",
        "prj_aaaabbbbcccc",
        "pilot-lab",
        "ready",
        "0.2.1",
        5,
        '{"intent":"screening","label":"second"}',
        '{"status":"ready","run_sheet":[{"run_id":"R01"}]}',
        "2026-12-08T08:02:00+00:00",
    ),
)


def _write_populated_legacy(
    workspace,
    *,
    version: int | None,
    idempotency: bool,
) -> Path:
    workspace.mkdir()
    database = workspace / "sator.sqlite"
    connection = sqlite3.connect(database)
    if version is not None:
        connection.execute("CREATE TABLE schema_meta (version INTEGER NOT NULL)")
        connection.execute("INSERT INTO schema_meta (version) VALUES (?)", (version,))
    connection.execute(
        """
        CREATE TABLE projects (
            project_id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            title TEXT NOT NULL,
            decision TEXT NOT NULL,
            revision INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            expires_at TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE plans (
            plan_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            status TEXT NOT NULL,
            software_version TEXT NOT NULL,
            seed INTEGER,
            design_json TEXT NOT NULL,
            plan_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE runs (
            project_id TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            run_order INTEGER NOT NULL,
            role TEXT NOT NULL,
            replicate_group TEXT NOT NULL,
            replicate_index INTEGER NOT NULL,
            replicate_count INTEGER NOT NULL,
            settings_json TEXT NOT NULL,
            units_json TEXT NOT NULL,
            coded_json TEXT NOT NULL,
            measure TEXT,
            outcome_unit TEXT,
            bookable INTEGER NOT NULL,
            PRIMARY KEY (project_id, plan_id, run_id)
        )
        """
    )
    if idempotency:
        connection.execute(
            """
            CREATE TABLE idempotency (
                owner_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (owner_id, idempotency_key)
            )
            """
        )
    connection.execute(
        """
        INSERT INTO projects (
            project_id, owner_id, title, decision, revision, created_at, updated_at, expires_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        _PRESERVED_PROJECT,
    )
    connection.executemany(
        """
        INSERT INTO plans (
            plan_id, project_id, owner_id, status, software_version, seed,
            design_json, plan_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        _PRESERVED_PLANS,
    )
    connection.commit()
    connection.close()
    return database


def _user_catalog(database: Path) -> dict:
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    objects = [
        (row["type"], row["name"], row["sql"])
        for row in connection.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE name NOT LIKE 'sqlite_%'
            ORDER BY type, name
            """
        )
    ]
    rows = {}
    for kind, name, _sql in objects:
        if kind != "table":
            continue
        rows[name] = [tuple(record) for record in connection.execute(f'SELECT * FROM "{name}" ORDER BY rowid')]
    version = None
    if "schema_meta" in rows and rows["schema_meta"]:
        version = rows["schema_meta"][0][0]
    connection.close()
    return {"objects": objects, "rows": rows, "version": version}


def _assert_preserved(database: Path, before: dict) -> None:
    after = _user_catalog(database)
    assert after == before
    assert [row[0] for row in after["rows"]["projects"]] == ["prj_aaaabbbbcccc"]
    assert [row[0] for row in after["rows"]["plans"]] == ["pln_111111111111", "pln_222222222222"]
    assert after["rows"]["plans"][0][6] == '{"intent":"screening","label":"first"}'
    assert after["rows"]["plans"][1][6] == '{"intent":"screening","label":"second"}'


def test_populated_v1_without_idempotency_is_preserved(tmp_path, monkeypatch):
    workspace = tmp_path / "missing-idempotency"
    database = _write_populated_legacy(workspace, version=1, idempotency=False)
    before = _user_catalog(database)
    _configure(monkeypatch, workspace)
    with _client() as client:
        response = client.get("/v1/projects", headers=AUTH)
    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "unsupported project schema"
    _assert_preserved(database, before)
    with _client() as client:
        again = client.get("/v1/projects", headers=AUTH)
    assert again.status_code == 503, again.text
    _assert_preserved(database, before)


def test_populated_workspace_without_version_is_preserved(tmp_path, monkeypatch):
    workspace = tmp_path / "missing-version"
    database = _write_populated_legacy(workspace, version=None, idempotency=True)
    before = _user_catalog(database)
    _configure(monkeypatch, workspace)
    with _client() as client:
        response = client.get("/v1/projects", headers=AUTH)
    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "unsupported project schema"
    _assert_preserved(database, before)
    with _client() as client:
        again = client.get("/v1/projects", headers=AUTH)
    assert again.status_code == 503, again.text
    _assert_preserved(database, before)


def test_intact_v1_workspace_migrates_through_the_route(tmp_path, monkeypatch):
    workspace = tmp_path / "intact-v1"
    database = _write_populated_legacy(workspace, version=1, idempotency=True)
    before = _user_catalog(database)
    _configure(monkeypatch, workspace)
    with _client() as client:
        response = client.get("/v1/projects", headers=AUTH)
    assert response.status_code == 200, response.text
    listed = response.json()["projects"]
    assert [row["project_id"] for row in listed] == ["prj_aaaabbbbcccc"]
    assert listed[0]["title"] == "Preserved study"
    assert listed[0]["revision"] == 3
    after = _user_catalog(database)
    assert [row[:-1] for row in after["rows"]["projects"]] == before["rows"]["projects"]
    assert after["rows"]["projects"][0][-1] == "lc_prj_aaaabbbbcccc"
    assert [row[:9] for row in after["rows"]["plans"]] == before["rows"]["plans"]
    assert [row[-1] for row in after["rows"]["plans"]] == [1, 2]
    assert {name for kind, name, _sql in after["objects"] if kind == "table"} == {
        "schema_meta",
        "projects",
        "plans",
        "runs",
        "idempotency",
        "observations",
        "forecasts",
        "proposals",
    }
    assert after["rows"]["observations"] == []
    assert after["rows"]["forecasts"] == []
    assert after["version"] == 8
    with _client() as client:
        reopened = client.get("/v1/projects", headers=AUTH)
    assert reopened.status_code == 200, reopened.text
    assert [row["project_id"] for row in reopened.json()["projects"]] == ["prj_aaaabbbbcccc"]


def test_populated_v2_gains_observations_without_dropping_rows(tmp_path, monkeypatch):
    workspace = tmp_path / "intact-v2"
    database = _write_populated_legacy(workspace, version=2, idempotency=True)
    connection = sqlite3.connect(database)
    connection.execute("ALTER TABLE plans ADD COLUMN created_revision INTEGER")
    connection.execute("UPDATE plans SET created_revision = 1 WHERE plan_id = 'pln_111111111111'")
    connection.execute("UPDATE plans SET created_revision = 2 WHERE plan_id = 'pln_222222222222'")
    connection.commit()
    connection.close()
    before = _user_catalog(database)
    _configure(monkeypatch, workspace)
    with _client() as client:
        response = client.get("/v1/projects", headers=AUTH)
    assert response.status_code == 200, response.text
    assert [row["project_id"] for row in response.json()["projects"]] == ["prj_aaaabbbbcccc"]
    after = _user_catalog(database)
    assert [row[:-1] for row in after["rows"]["projects"]] == before["rows"]["projects"]
    assert after["rows"]["projects"][0][-1] == "lc_prj_aaaabbbbcccc"
    assert after["rows"]["plans"] == before["rows"]["plans"]
    assert "observations" not in before["rows"]
    assert after["rows"]["observations"] == []
    assert after["rows"]["forecasts"] == []
    assert after["version"] == 8
    with _client() as client:
        reopened = client.get("/v1/projects", headers=AUTH)
    assert reopened.status_code == 200, reopened.text
    assert _user_catalog(database)["rows"]["plans"] == before["rows"]["plans"]


def test_populated_v4_workspace_keeps_its_acknowledgement(tmp_path, monkeypatch):
    workspace = tmp_path / "intact-v4"
    workspace.mkdir()
    database = workspace / "sator.sqlite"
    request = {"title": "Preserved study", "decision": "Keep both saved plans."}
    acknowledgement = {
        "project_id": "prj_aaaabbbbcccc",
        "revision": 2,
        "owner_id": "pilot-lab",
        "title": "Preserved study",
        "decision": "Keep both saved plans.",
    }
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE schema_meta (version INTEGER NOT NULL);
        INSERT INTO schema_meta (version) VALUES (4);
        CREATE TABLE projects (
            project_id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            title TEXT NOT NULL,
            decision TEXT NOT NULL,
            revision INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            expires_at TEXT
        );
        CREATE TABLE plans (
            plan_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            status TEXT NOT NULL,
            software_version TEXT NOT NULL,
            seed INTEGER,
            design_json TEXT NOT NULL,
            plan_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            created_revision INTEGER NOT NULL
        );
        CREATE TABLE runs (
            project_id TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            run_order INTEGER NOT NULL,
            role TEXT NOT NULL,
            replicate_group TEXT NOT NULL,
            replicate_index INTEGER NOT NULL,
            replicate_count INTEGER NOT NULL,
            settings_json TEXT NOT NULL,
            units_json TEXT NOT NULL,
            coded_json TEXT NOT NULL,
            measure TEXT,
            outcome_unit TEXT,
            bookable INTEGER NOT NULL,
            schedule_json TEXT,
            PRIMARY KEY (project_id, plan_id, run_id)
        );
        CREATE TABLE observations (
            observation_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            measured_name TEXT NOT NULL,
            measured_value REAL NOT NULL,
            units TEXT NOT NULL,
            measured_at TEXT NOT NULL,
            source TEXT NOT NULL,
            actual_settings_json TEXT NOT NULL,
            planned_settings_json TEXT NOT NULL,
            created_revision INTEGER NOT NULL
        );
        CREATE TABLE idempotency (
            owner_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            status_code INTEGER NOT NULL,
            response_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (owner_id, idempotency_key)
        );
        """
    )
    connection.execute(
        """
        INSERT INTO projects (
            project_id, owner_id, title, decision, revision, created_at, updated_at, expires_at
        ) VALUES (?, ?, ?, ?, 2, ?, ?, ?)
        """,
        (
            "prj_aaaabbbbcccc",
            "pilot-lab",
            "Preserved study",
            "Keep both saved plans.",
            "2026-12-08T08:00:00+00:00",
            "2026-12-08T08:05:00+00:00",
            "2099-01-01T00:00:00+00:00",
        ),
    )
    connection.execute(
        """
        INSERT INTO idempotency (
            owner_id, idempotency_key, fingerprint, status_code, response_json, created_at
        ) VALUES (?, ?, ?, 201, ?, ?)
        """,
        (
            "pilot-lab",
            "v4-create",
            request_fingerprint("POST", "/v1/projects", request),
            canonical_json(acknowledgement),
            "2026-12-08T08:00:00+00:00",
        ),
    )
    connection.commit()
    connection.close()
    _configure(monkeypatch, workspace)
    with _client() as client:
        listed = client.get("/v1/projects", headers=AUTH)
        assert listed.status_code == 200, listed.text
        assert listed.json()["projects"][0]["title"] == "Preserved study"
        replayed = client.post(
            "/v1/projects",
            json=request,
            headers={**AUTH, "Idempotency-Key": "v4-create"},
        )
        assert replayed.status_code == 201, replayed.text
        assert replayed.json() == acknowledgement
    stored = sqlite3.connect(database)
    version = stored.execute("SELECT version FROM schema_meta").fetchone()[0]
    lifecycle = stored.execute("SELECT lifecycle_id FROM projects").fetchone()[0]
    bound = stored.execute("SELECT project_id, lifecycle_id, response_json FROM idempotency").fetchone()
    stored.close()
    assert version == 8
    assert lifecycle == "lc_prj_aaaabbbbcccc"
    assert bound[0] == "prj_aaaabbbbcccc"
    assert bound[1] == lifecycle
    assert "Preserved study" in bound[2]


def _direct_plan(service, project_id, design, model, revision, key):
    body = {"expected_revision": revision, "design": design}
    return service.save_plan(
        project_id,
        expected_revision=revision,
        design=design,
        design_model=model,
        idempotency_key=key,
        method="POST",
        path=f"/v1/projects/{project_id}/plans",
        body=body,
    )
