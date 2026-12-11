"""Export a study and recover it in another workspace without the lab file."""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Thread

import httpx
from fastapi.testclient import TestClient

from sator_os_engine.client import SatorClient
from sator_os_engine.projects import bundle as bundle_module
from sator_os_engine.settings import get_settings

AUTH = {"x-api-key": "pilot-key"}
_SOURCE = "lab-notebook:NB-14 panel log is stored outside this workspace"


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


def _forget() -> None:
    import sator_os_engine.api.deps as deps

    if deps._executor is not None:
        deps._executor.shutdown(wait=True)
    deps._executor = None
    deps._job_store = None
    deps._idem_store = None
    deps._limiter = None
    get_settings.cache_clear()


def _app(*, raise_server_exceptions: bool = True) -> TestClient:
    from sator_os_engine.api.app import create_app
    from sator_os_engine.settings import Settings

    return TestClient(create_app(Settings()), raise_server_exceptions=raise_server_exceptions)


def _reading(plan: dict, run: dict, *, revision: int, value: float, when: str) -> dict:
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
        "source": _SOURCE,
    }


def _catalog(workspace: Path) -> tuple[list[tuple], list[str], list[tuple]]:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        projects = connection.execute("SELECT project_id, revision, title FROM projects ORDER BY project_id").fetchall()
        plans = [row[0] for row in connection.execute("SELECT plan_id FROM plans ORDER BY plan_id")]
        observations = connection.execute(
            "SELECT observation_id, measured_value, source FROM observations ORDER BY observation_id"
        ).fetchall()
    finally:
        connection.close()
    return projects, plans, observations


def _exported_study(tmp_path, monkeypatch):
    workspace = tmp_path / "origin"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        created = client.post(
            "/v1/projects",
            json={"title": "Portable panel screen", "decision": "Keep the study when the lab file is elsewhere."},
            headers={**AUTH, "Idempotency-Key": "bundle-create"},
        )
        assert created.status_code == 201, created.text
        project_id = created.json()["project_id"]
        saved = client.post(
            f"/v1/projects/{project_id}/plans",
            json={"expected_revision": 1, "design": _two_factor()},
            headers={**AUTH, "Idempotency-Key": "bundle-plan"},
        )
        assert saved.status_code == 201, saved.text
        plan = saved.json()
        pending = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        assert pending.status_code == 200, pending.text
        first = pending.json()["runs"][0]
        initial = client.post(
            f"/v1/projects/{project_id}/observations",
            json=_reading(plan, first, revision=2, value=12.5, when="2026-12-08T08:00:00+00:00"),
            headers={**AUTH, "Idempotency-Key": "bundle-obs"},
        )
        assert initial.status_code == 201, initial.text
        repeat = client.post(
            f"/v1/projects/{project_id}/observations",
            json=_reading(plan, first, revision=3, value=12.8, when="2026-12-08T09:00:00+00:00"),
            headers={**AUTH, "Idempotency-Key": "bundle-repeat"},
        )
        assert repeat.status_code == 201, repeat.text
        opened = client.get(f"/v1/projects/{project_id}", headers=AUTH)
        ledger = client.get(f"/v1/projects/{project_id}/observations", headers=AUTH)
        remaining = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
        http = httpx.Client(transport=_Transport(client), base_url="http://sator.test", headers=AUTH)
        with SatorClient("http://sator.test", "pilot-key", http=http) as sator:
            exported = sator.export_study(project_id, idempotency_key="bundle-export")
            replayed = sator.export_study(project_id, idempotency_key="bundle-export")
    assert replayed == exported
    directory = workspace / exported["bundle_directory"]
    assert directory.resolve().is_relative_to(workspace.resolve())
    assert len(list(workspace.joinpath("exports").iterdir())) == 1
    assert exported["external_sources"] == [{"reference": _SOURCE, "included": False}]
    assert not Path(_SOURCE).exists()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bundle_version"] == 1
    assert [member["name"] for member in manifest["members"]] == [
        "project.json",
        "plans.json",
        "runs.json",
        "observations.json",
        "forecasts.json",
        "proposals.json",
    ]
    return workspace, exported, opened.json(), ledger.json(), remaining.json()


def _copy_bundle(origin: Path, exported: dict, destination: Path) -> None:
    relative = Path(exported["bundle_directory"])
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(origin / relative, target)


def _resident(client: TestClient) -> dict:
    response = client.post(
        "/v1/projects",
        json={"title": "Resident study", "decision": "This row must survive a refused import."},
        headers={**AUTH, "Idempotency-Key": "resident"},
    )
    assert response.status_code == 201, response.text
    return response.json()


class _Transport(httpx.BaseTransport):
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


def test_imported_study_matches_and_accepts_another_observation(tmp_path, monkeypatch):
    origin, exported, opened, ledger, pending = _exported_study(tmp_path, monkeypatch)
    _forget()
    destination = tmp_path / "recovery"
    destination.mkdir()
    _copy_bundle(origin, exported, destination)
    _configure(monkeypatch, destination)
    with _app() as client:
        http = httpx.Client(transport=_Transport(client), base_url="http://sator.test", headers=AUTH)
        with SatorClient("http://sator.test", "pilot-key", http=http) as sator:
            imported = sator.import_study(exported["bundle_directory"], idempotency_key="bundle-import")
            replayed = sator.import_study(exported["bundle_directory"], idempotency_key="bundle-import")
        assert replayed == imported
        assert imported["project_id"] == opened["project_id"]
        recovered = client.get(f"/v1/projects/{imported['project_id']}", headers=AUTH)
        assert recovered.status_code == 200, recovered.text
        again = recovered.json()
        assert again["revision"] == opened["revision"]
        assert again["plans"][0]["plan_id"] == opened["plans"][0]["plan_id"]
        assert again["plans"][0]["design"] == opened["plans"][0]["design"]
        assert again["plans"][0]["plan"] == opened["plans"][0]["plan"]
        recovered_pending = client.get(
            f"/v1/projects/{imported['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        )
        assert recovered_pending.status_code == 200, recovered_pending.text
        assert recovered_pending.json()["runs"] == pending["runs"]
        assert [row["replicate_group"] for row in recovered_pending.json()["runs"]] == [
            row["replicate_group"] for row in pending["runs"]
        ]
        recovered_ledger = client.get(f"/v1/projects/{imported['project_id']}/observations", headers=AUTH)
        assert recovered_ledger.status_code == 200, recovered_ledger.text
        assert recovered_ledger.json()["observations"] == ledger["observations"]
        assert {row["source"] for row in recovered_ledger.json()["observations"]} == {_SOURCE}
        nxt = recovered_pending.json()["runs"][0]
        further = client.post(
            f"/v1/projects/{imported['project_id']}/observations",
            json=_reading(
                again["plans"][0],
                nxt,
                revision=again["revision"],
                value=13.0,
                when="2026-12-08T10:00:00+00:00",
            ),
            headers={**AUTH, "Idempotency-Key": "bundle-next"},
        )
        assert further.status_code == 201, further.text
        after = client.get(
            f"/v1/projects/{imported['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        )
        assert nxt["run_id"] not in {row["run_id"] for row in after.json()["runs"]}
        collided = client.post(
            "/v1/imports",
            json={"bundle_directory": exported["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "bundle-import-again"},
        )
        assert collided.status_code == 409, collided.text
        assert collided.json()["detail"]["reason"] == "project collision"
    assert _catalog(destination)[0][0][0] == opened["project_id"]


def test_existing_project_collision_keeps_the_original_rows(tmp_path, monkeypatch):
    origin, exported, opened, ledger, _pending = _exported_study(tmp_path, monkeypatch)
    before = _catalog(origin)
    with _app() as client:
        refused = client.post(
            "/v1/imports",
            json={"bundle_directory": exported["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "bundle-same-workspace"},
        )
        assert refused.status_code == 409, refused.text
        assert refused.json()["detail"]["project_id"] == opened["project_id"]
        listed = client.get(f"/v1/projects/{opened['project_id']}/observations", headers=AUTH)
        assert listed.status_code == 200, listed.text
        assert listed.json()["observations"] == ledger["observations"]
    assert _catalog(origin) == before


def test_damaged_checksum_unsupported_version_and_unsafe_path_keep_existing_rows(tmp_path, monkeypatch):
    origin, exported, opened, _ledger, _pending = _exported_study(tmp_path, monkeypatch)
    _forget()
    destination = tmp_path / "occupied"
    destination.mkdir()
    _copy_bundle(origin, exported, destination)
    _configure(monkeypatch, destination)
    with _app() as client:
        resident = _resident(client)
        before = _catalog(destination)
        plans = destination / exported["bundle_directory"] / "plans.json"
        plans.write_bytes(plans.read_bytes().replace(b"screening", b"screeninX", 1))
        damaged = client.post(
            "/v1/imports",
            json={"bundle_directory": exported["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "bundle-damaged"},
        )
        assert damaged.status_code == 422, damaged.text
        assert damaged.json()["detail"] == "bundle checksum mismatch"
        assert _catalog(destination) == before

        manifest_path = destination / exported["bundle_directory"] / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["bundle_version"] = 99
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        plans.write_bytes((origin / exported["bundle_directory"] / "plans.json").read_bytes())
        unsupported = client.post(
            "/v1/imports",
            json={"bundle_directory": exported["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "bundle-version"},
        )
        assert unsupported.status_code == 422, unsupported.text
        assert unsupported.json()["detail"] == "unsupported bundle version"
        assert _catalog(destination) == before

        manifest = json.loads((origin / exported["bundle_directory"] / "manifest.json").read_text(encoding="utf-8"))
        manifest["members"][0]["name"] = "../sator.sqlite"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        unsafe = client.post(
            "/v1/imports",
            json={"bundle_directory": exported["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "bundle-unsafe-member"},
        )
        assert unsafe.status_code == 422, unsafe.text
        assert unsafe.json()["detail"] == "unsafe bundle member"
        assert _catalog(destination) == before

        escaped = client.post(
            "/v1/imports",
            json={"bundle_directory": "../outside"},
            headers={**AUTH, "Idempotency-Key": "bundle-unsafe-path"},
        )
        assert escaped.status_code == 422, escaped.text
        assert escaped.json()["detail"] == "unsafe bundle path"
        assert _catalog(destination) == before
        missing = client.get(f"/v1/projects/{opened['project_id']}", headers=AUTH)
        assert missing.status_code == 404, missing.text
        still = client.get(f"/v1/projects/{resident['project_id']}", headers=AUTH)
        assert still.status_code == 200, still.text
        assert still.json()["revision"] == 1


def test_interrupted_import_rolls_back_the_resident_workspace(tmp_path, monkeypatch):
    origin, exported, opened, _ledger, _pending = _exported_study(tmp_path, monkeypatch)
    _forget()
    destination = tmp_path / "interrupted"
    destination.mkdir()
    _copy_bundle(origin, exported, destination)
    _configure(monkeypatch, destination)

    def fail(stage: str) -> None:
        assert stage == "project-inserted"
        raise RuntimeError("interrupted import")

    monkeypatch.setattr(bundle_module, "import_barrier", fail)
    with _app(raise_server_exceptions=False) as client:
        resident = _resident(client)
        before = _catalog(destination)
        refused = client.post(
            "/v1/imports",
            json={"bundle_directory": exported["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "bundle-interrupt"},
        )
        assert refused.status_code == 500, refused.text
        assert _catalog(destination) == before
        hidden = client.get(f"/v1/projects/{opened['project_id']}", headers=AUTH)
        assert hidden.status_code == 404, hidden.text
        still = client.get(f"/v1/projects/{resident['project_id']}", headers=AUTH)
        assert still.status_code == 200, still.text


def test_bound_import_replays_after_the_transfer_folder_is_archived(tmp_path, monkeypatch):
    origin, exported, opened, _ledger, _pending = _exported_study(tmp_path, monkeypatch)
    _forget()
    destination = tmp_path / "recovery"
    destination.mkdir()
    _copy_bundle(origin, exported, destination)
    _configure(monkeypatch, destination)
    body = {"bundle_directory": exported["bundle_directory"]}
    with _app() as client:
        first = client.post("/v1/imports", json=body, headers={**AUTH, "Idempotency-Key": "bundle-import"})
        assert first.status_code == 201, first.text
        replayed = client.post("/v1/imports", json=body, headers={**AUTH, "Idempotency-Key": "bundle-import"})
        assert replayed.status_code == 201, replayed.text
        assert replayed.json() == first.json()
        before = _catalog(destination)
        shutil.move(destination / exported["bundle_directory"], destination / "archived-transfer")
        archived = client.post("/v1/imports", json=body, headers={**AUTH, "Idempotency-Key": "bundle-import"})
        assert archived.status_code == 201, archived.text
        assert archived.json() == first.json()
        changed = client.post(
            "/v1/imports",
            json={"bundle_directory": "exports/other-transfer"},
            headers={**AUTH, "Idempotency-Key": "bundle-import"},
        )
        assert changed.status_code == 409, changed.text
        assert changed.json()["detail"]["reason"] == "idempotency conflict"
        missing = client.post(
            "/v1/imports",
            json={"bundle_directory": "exports/not-there"},
            headers={**AUTH, "Idempotency-Key": "bundle-new"},
        )
        assert missing.status_code == 422, missing.text
        assert missing.json()["detail"] == "bundle is incomplete"
        assert _catalog(destination) == before
    _forget()
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "import-replay.log"
    proc = _start_server(destination, port, log_path)
    try:
        _wait_ready(proc, base, log_path)
        with SatorClient(base, "pilot-key", timeout=30.0) as client:
            restarted = client.import_study(exported["bundle_directory"], idempotency_key="bundle-import")
        assert restarted == first.json()
        assert _catalog(destination) == before
    finally:
        _stop_server(proc)
    assert opened["project_id"] == first.json()["project_id"]


def test_concurrent_import_rechecks_the_bound_key(tmp_path, monkeypatch):
    origin, exported, _opened, _ledger, _pending = _exported_study(tmp_path, monkeypatch)
    _forget()
    destination = tmp_path / "concurrent"
    destination.mkdir()
    _copy_bundle(origin, exported, destination)
    _configure(monkeypatch, destination)
    holding = Event()
    release = Event()

    def hold(stage: str) -> None:
        assert stage == "project-inserted"
        holding.set()
        assert release.wait(10)

    monkeypatch.setattr(bundle_module, "import_barrier", hold)
    from sator_os_engine.projects.service import ProjectService

    service = ProjectService(destination, "pilot-lab")
    results: list[tuple[int, dict]] = []

    def once() -> None:
        results.append(
            service.import_study(
                exported["bundle_directory"],
                idempotency_key="bundle-race",
                method="POST",
                path="/v1/imports",
                body={"bundle_directory": exported["bundle_directory"]},
            )
        )

    first = Thread(target=once)
    second = Thread(target=once)
    first.start()
    assert holding.wait(10)
    second.start()
    time.sleep(0.2)
    release.set()
    first.join(10)
    second.join(10)
    assert len(results) == 2
    assert results[0] == results[1]
    assert results[0][0] == 201
    assert len(_catalog(destination)[0]) == 1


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
