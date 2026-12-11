"""Propose the next settings for a saved study without starting a physical run."""

from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from sator_os_engine.client import SatorClient
from sator_os_engine.settings import Settings, get_settings

AUTH = {"x-api-key": "pilot-key"}
_ROOT = Path(__file__).resolve().parents[2]


def _design() -> dict:
    return {
        "intent": "screening",
        "n": 4,
        "seed": 4,
        "centre_replicates": 0,
        "reserve": 0,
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


def _port() -> int:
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


def test_proposal_is_recovered_after_restart_and_does_not_start_a_run(tmp_path, monkeypatch):
    workspace = tmp_path / "proposal"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as app:
        created = app.post(
            "/v1/projects",
            json={"title": "Panel screen", "decision": "Which factor moves panel strength enough to matter?"},
            headers={**AUTH, "Idempotency-Key": "proposal-create"},
        )
        assert created.status_code == 201, created.text
        project = created.json()
        saved = app.post(
            f"/v1/projects/{project['project_id']}/plans",
            json={"expected_revision": project["revision"], "design": _design()},
            headers={**AUTH, "Idempotency-Key": "proposal-plan"},
        )
        assert saved.status_code == 201, saved.text
        plan = saved.json()
        pending = app.get(f"/v1/projects/{project['project_id']}/runs", params={"status": "pending"}, headers=AUTH)
        assert pending.status_code == 200, pending.text
        runs = pending.json()["runs"]
        assert len(runs) >= 2
        held = runs[-1]
        revision = plan["revision"]
        for index, run in enumerate(runs[:-1]):
            recorded = app.post(
                f"/v1/projects/{project['project_id']}/observations",
                json={
                    "expected_revision": revision,
                    "plan_id": run["plan_id"],
                    "run_id": run["run_id"],
                    "actual_settings": run["settings"],
                    "measured_name": "panel strength",
                    "measured_value": 20.0 + index,
                    "units": "MPa",
                    "measured_at": "2026-12-09T12:00:00+00:00",
                    "source": "lab-book",
                },
                headers={**AUTH, "Idempotency-Key": f"proposal-obs-{run['run_id']}"},
            )
            assert recorded.status_code == 201, recorded.text
            revision = recorded.json()["revision"]
        before = app.get(f"/v1/projects/{project['project_id']}/runs", params={"status": "pending"}, headers=AUTH)
        assert [row["run_id"] for row in before.json()["runs"]] == [held["run_id"]]
        refused = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": {}},
            headers={**AUTH, "Idempotency-Key": "proposal-batch"},
        )
        assert refused.status_code == 422, refused.text
        body = {"expected_revision": revision, "objectives": {"panel strength": {"goal": "maximize"}}}
        first = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": "proposal-batch"},
        )
        assert first.status_code == 201, first.text
        proposal = first.json()
        assert proposal["status"] == "proposed"
        assert proposal["started"] is False and proposal["pending"] is False
        assert proposal["pending_run_ids"] == [held["run_id"]]
        assert proposal["measured_count"] == len(runs) - 1
        candidate = proposal["candidates"][0]
        assert candidate["run_id"] == "S01"
        assert candidate["started"] is False and candidate["pending"] is False
        assert set(candidate["settings"]) == {"gap_mm", "temp_c"}
        assert "price" not in proposal
        after = app.get(f"/v1/projects/{project['project_id']}/runs", params={"status": "pending"}, headers=AUTH)
        assert [row["run_id"] for row in after.json()["runs"]] == [held["run_id"]]
        replay = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": "proposal-batch"},
        )
        assert replay.status_code == 201, replay.text
        assert replay.json() == proposal
        stale = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": body["objectives"]},
            headers={**AUTH, "Idempotency-Key": "proposal-stale"},
        )
        assert stale.status_code == 409, stale.text
        assert stale.json()["detail"]["reason"] == "revision conflict"
        conflict = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={
                "expected_revision": proposal["revision"],
                "objectives": {"panel strength": {"goal": "minimize"}},
            },
            headers={**AUTH, "Idempotency-Key": "proposal-batch"},
        )
        assert conflict.status_code == 409, conflict.text
        assert conflict.json()["detail"]["reason"] == "idempotency conflict"

    port = _port()
    base = f"http://127.0.0.1:{port}"
    log_path = workspace / "server.log"
    proc = _start_server(workspace, port, log_path)
    try:
        _wait_ready(proc, base, log_path)
        with SatorClient(base, "pilot-key", timeout=30.0) as restarted:
            listed = restarted.list_proposals(project["project_id"])
            replayed = restarted.propose_follow_up(
                project["project_id"],
                body,
                idempotency_key="proposal-batch",
            )
            pending_again = restarted.pending_runs(project["project_id"])
        assert listed["proposals"] == [proposal]
        assert replayed == proposal
        assert [row["run_id"] for row in pending_again["runs"]] == [held["run_id"]]
    finally:
        _stop_server(proc)
    connection = sqlite3.connect(workspace / "sator.sqlite")
    count = connection.execute("SELECT COUNT(*) FROM proposals").fetchone()[0]
    bookable = connection.execute("SELECT run_id FROM runs WHERE run_id = 'S01'").fetchone()
    connection.close()
    assert count == 1
    assert bookable is None
    print(
        "proposal_ok"
        f" project {project['project_id']}"
        f" plan {plan['plan_id']}"
        f" proposal {proposal['proposal_id']}"
        f" candidate {candidate['candidate_id']}"
        f" held {held['run_id']}"
        f" revision {proposal['revision']}"
        f" settings {candidate['settings']}"
    )
