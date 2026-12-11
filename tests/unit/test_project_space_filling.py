"""Save a constrained space-filling batch only when every run is legal and distinct."""

from __future__ import annotations

import os
import shutil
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
_LEGAL = {
    (0.35, 0.65),
    (0.40, 0.60),
    (0.45, 0.55),
    (0.50, 0.50),
    (0.55, 0.45),
    (0.60, 0.40),
    (0.65, 0.35),
}
_SUM = [{"indices": [0, 1], "target_sum": 1.0}]
_RATIO = [{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}]


def _factors(step: float) -> dict:
    return {
        "intent": "space_filling",
        "n": 4,
        "seed": 11,
        "measure": "panel strength",
        "outcome_unit": "MPa",
        "sum_constraints": _SUM,
        "ratio_constraints": _RATIO,
        "max_nonzero": 2,
        "min_dose": 0.02,
        "search_space": {
            "parameters": [
                {"name": "resin", "type": "float", "min": 0.0, "max": 1.0, "resolution": step, "unit": "fraction"},
                {"name": "filler", "type": "float", "min": 0.0, "max": 1.0, "resolution": step, "unit": "fraction"},
            ]
        },
    }


def _pair(settings: dict) -> tuple[float, float]:
    return (round(float(settings["resin"]), 2), round(float(settings["filler"]), 2))


def _configure(monkeypatch, workspace: Path) -> None:
    monkeypatch.setenv("SATOR_API_KEY", "pilot-key")
    monkeypatch.setenv("SATOR_DEPLOYMENT_OWNER", "pilot-lab")
    monkeypatch.setenv("SATOR_WORKSPACE_DIR", str(workspace))
    get_settings.cache_clear()


def _app() -> TestClient:
    from sator_os_engine.api.app import create_app

    return TestClient(create_app(Settings()))


def _count(workspace: Path, table: str) -> int:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        return int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        connection.close()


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


def test_constrained_first_batch_is_complete_or_unbooked(tmp_path, monkeypatch):
    workspace = tmp_path / "batch"
    workspace.mkdir()
    _configure(monkeypatch, workspace)

    def _marked(candidate: dict, **flags: object):
        body = {
            "candidate": candidate,
            "objectives": [1.0],
            "replicate": 1,
            "control": False,
        }
        body.update(flags)
        return {"predictions": [body]}

    with _app() as app:
        refused = app.post("/v1/design", json=_factors(0.1), headers=AUTH)
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"] == {
            "reason": "cannot provide 4 distinct legal runs",
            "requested": 4,
            "available": 3,
            "exhaustive": True,
        }
        assert "candidates" not in refused.json()
        created = app.post(
            "/v1/projects",
            json={"title": "Mixture batch", "decision": "Which legal fraction should the first batch run?"},
            headers={**AUTH, "Idempotency-Key": "fill-create"},
        )
        assert created.status_code == 201, created.text
        project = created.json()
        blocked = app.post(
            f"/v1/projects/{project['project_id']}/plans",
            json={"expected_revision": project["revision"], "design": _factors(0.1)},
            headers={**AUTH, "Idempotency-Key": "fill-plan"},
        )
        assert blocked.status_code == 422, blocked.text
        assert blocked.json()["detail"]["available"] == 3
        assert _count(workspace, "plans") == 0
        assert _count(workspace, "runs") == 0
        opened = app.get(f"/v1/projects/{project['project_id']}", headers=AUTH)
        assert opened.json()["revision"] == project["revision"]
        designed = app.post("/v1/design", json=_factors(0.05), headers=AUTH)
        assert designed.status_code == 200, designed.text
        assert set(designed.json()) == {"candidates", "X", "diagnostics"}
        designed_pairs = [_pair(row) for row in designed.json()["candidates"]]
        assert len(designed_pairs) == len(set(designed_pairs)) == 4
        assert set(designed_pairs) <= _LEGAL
        saved = app.post(
            f"/v1/projects/{project['project_id']}/plans",
            json={"expected_revision": project["revision"], "design": _factors(0.05)},
            headers={**AUTH, "Idempotency-Key": "fill-plan"},
        )
        assert saved.status_code == 201, saved.text
        plan = saved.json()
        assert plan["status"] == "ready"
        assert plan["pending_run_ids"] == ["R01", "R02", "R03", "R04"]
        pending = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        saved_pairs = [_pair(row["settings"]) for row in pending]
        assert saved_pairs == [_pair(row["settings"]) for row in plan["plan"]["run_sheet"]]
        assert set(saved_pairs) <= _LEGAL and len(set(saved_pairs)) == 4
        assert pending[0]["measure"] == "panel strength"
        assert pending[0]["outcome_unit"] == "MPa"
        first = pending[0]
        recorded = app.post(
            f"/v1/projects/{project['project_id']}/observations",
            json={
                "expected_revision": plan["revision"],
                "plan_id": plan["plan_id"],
                "run_id": first["run_id"],
                "actual_settings": first["settings"],
                "measured_name": "panel strength",
                "measured_value": 12.0,
                "units": "MPa",
                "measured_at": "2026-12-09T18:30:00+00:00",
                "source": "lab-book",
            },
            headers={**AUTH, "Idempotency-Key": "fill-obs"},
        )
        assert recorded.status_code == 201, recorded.text
        revision = recorded.json()["revision"]
        queue = [row["run_id"] for row in pending if row["run_id"] != first["run_id"]]

        def _reject(prediction: dict, key: str) -> dict:
            monkeypatch.setattr(
                "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
                lambda *args, **kwargs: prediction,
            )
            response = app.post(
                f"/v1/projects/{project['project_id']}/proposals",
                json={"expected_revision": revision, "objectives": {"panel strength": {"goal": "maximize"}}},
                headers={**AUTH, "Idempotency-Key": key},
            )
            assert response.status_code == 422, response.text
            assert _count(workspace, "proposals") == 0
            current = app.get(
                f"/v1/projects/{project['project_id']}/runs",
                params={"status": "pending"},
                headers=AUTH,
            ).json()
            assert current["revision"] == revision
            assert [row["run_id"] for row in current["runs"]] == queue
            proposals = app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH)
            assert proposals.status_code == 200, proposals.text
            assert proposals.json()["proposals"] == []
            return response.json()["detail"]

        infeasible = _reject(
            _marked({"resin": 0.4, "filler": 0.6}, candidate_feasible=False),
            "fill-infeasible",
        )
        assert infeasible["reason"] == "optimizer returned an infeasible candidate"
        assert infeasible["violations"][0]["violations"] == ["candidate_feasible is false"]
        occupied_only = _reject(_marked(dict(first["settings"])), "fill-occupied")
        assert occupied_only == {
            "reason": "optimizer returned an occupied setting",
            "settings": [dict(first["settings"])],
        }
        physical = _reject(_marked({"resin": 0.9, "filler": 0.1}), "fill-ratio")
        assert physical["reason"] == "optimizer returned an infeasible candidate"
        assert any("maximum" in item for item in physical["violations"][0]["violations"])
        overlap = _reject(
            _marked(dict(first["settings"]), candidate_feasible=False),
            "fill-both",
        )
        assert overlap["reason"] == "optimizer returned an infeasible candidate"
        assert overlap["violations"][0]["violations"] == ["candidate_feasible is false"]
        assert overlap["violations"][0]["settings"] == dict(first["settings"])
        planned = _reject(
            _marked({"resin": 0.5, "filler": 0.5}, planned_replicate=True),
            "fill-replicate",
        )
        assert planned["reason"] == "optimizer returned a planned replicate"
        off_grid = _reject(_marked({"resin": 0.47, "filler": 0.53}), "fill-off-grid")
        assert "off the resolution grid" in off_grid["violations"][0]["violations"][0]
        exported = app.post(
            f"/v1/projects/{project['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "fill-export"},
        )
        assert exported.status_code == 201, exported.text
        bundle = exported.json()
        outstanding = ["R02", "R03", "R04"]

    port = _port()
    base = f"http://127.0.0.1:{port}"
    log_path = workspace / "server.log"
    proc = _start_server(workspace, port, log_path)
    try:
        _wait_ready(proc, base, log_path)
        with SatorClient(base, "pilot-key", timeout=30.0) as restarted:
            recovered = restarted.pending_runs(project["project_id"])
        assert [row["run_id"] for row in recovered["runs"]] == outstanding
        assert [_pair(row["settings"]) for row in recovered["runs"]] == saved_pairs[1:]
    finally:
        _stop_server(proc)

    destination = tmp_path / "imported"
    destination.mkdir()
    relative = Path(bundle["bundle_directory"])
    shutil.copytree(workspace / relative, destination / relative)
    _configure(monkeypatch, destination)
    with _app() as app:
        imported = app.post(
            "/v1/imports",
            json={"bundle_directory": bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "fill-import"},
        )
        assert imported.status_code == 201, imported.text
        pending = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert [row["run_id"] for row in pending] == outstanding
        assert [_pair(row["settings"]) for row in pending] == saved_pairs[1:]
        assert app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH).json()["proposals"] == []
    print(f"batch_ok project {project['project_id']} plan {plan['plan_id']} runs {saved_pairs} held {outstanding}")
