"""Persist a shared-oven split-plot sheet and address panels by their own ids."""

from __future__ import annotations

import os
import socket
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


def _oven(**overrides) -> dict:
    payload = {
        "intent": "split_plot",
        "n": 16,
        "seed": 7,
        "search_space": {
            "parameters": [
                {
                    "name": "wet_film_thickness_um",
                    "type": "float",
                    "min": 40,
                    "max": 120,
                    "resolution": 1,
                    "unit": "µm",
                },
                {
                    "name": "chamber_temperature_c",
                    "type": "float",
                    "min": 40,
                    "max": 80,
                    "resolution": 1,
                    "unit": "°C",
                },
                {
                    "name": "relative_humidity_pct",
                    "type": "float",
                    "min": 30,
                    "max": 70,
                    "resolution": 1,
                    "unit": "%",
                },
            ]
        },
        "cycle_factor": "chamber_temperature_c",
        "panel_factor": "wet_film_thickness_um",
        "block": "day",
        "days": 4,
        "cycles_per_day": 2,
        "reserve_days": 1,
        "hold_fixed": ["relative_humidity_pct"],
        "measure": "drying time to the touch-dry endpoint",
        "outcome_unit": "min",
        "practical_margin": 2.0,
        "improvement": "decrease",
    }
    payload.update(overrides)
    return payload


def _configure(monkeypatch, workspace):
    monkeypatch.setenv("SATOR_API_KEY", "pilot-key")
    monkeypatch.setenv("SATOR_DEPLOYMENT_OWNER", "pilot-lab")
    monkeypatch.setenv("SATOR_WORKSPACE_DIR", str(workspace))
    get_settings.cache_clear()


def _app():
    from sator_os_engine.api.app import create_app

    return TestClient(create_app(Settings()))


def _create(client: TestClient, key: str) -> dict:
    response = client.post(
        "/v1/projects",
        json={"title": "Shared oven", "decision": "Does the hotter cycle dry the film sooner?"},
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


def test_shared_oven_panels_stay_distinct_across_plans(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    design = _oven()
    with _app() as client:
        screened = client.post("/v1/design", json=design, headers=AUTH)
        assert screened.status_code == 200, screened.text
        project = _create(client, "oven-create")
        saved = _save(client, project["project_id"], design, 1, "oven-plan")
        assert saved.status_code == 201, saved.text
        body = saved.json()
        assert body["status"] == "ready"
        assert body["plan"] == screened.json()
        assert body["run_ids"] == [f"P{index:02d}" for index in range(1, 13)]
        assert body["pending_run_ids"] == body["run_ids"]
        assert [row["panel_id"] for row in body["plan"]["reserved_sheet"]] == ["P13", "P14", "P15", "P16"]
        pending = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert [row["run_id"] for row in pending] == body["run_ids"]
        assert {row["plan_id"] for row in pending} == {body["plan_id"]}
        by_id = {row["run_id"]: row for row in pending}
        for original in body["plan"]["run_sheet"]:
            recovered = by_id[original["panel_id"]]
            assert recovered["day_id"] == original["day_id"]
            assert recovered["cycle_id"] == original["cycle_id"]
            assert recovered["panel_id"] == original["panel_id"]
            assert recovered["stage"] == original["stage"]
            assert recovered["settings"] == original["settings"]
        target = by_id["P03"]
        actual = dict(target["settings"])
        actual["wet_film_thickness_um"] = target["settings"]["wet_film_thickness_um"] + 1
        observation = {
            "expected_revision": body["revision"],
            "plan_id": body["plan_id"],
            "run_id": "P03",
            "actual_settings": actual,
            "measured_name": "drying time to the touch-dry endpoint",
            "measured_value": 18.0,
            "units": "min",
            "measured_at": "2026-12-08T11:00:00+02:00",
            "source": "oven log",
        }
        first = client.post(
            f"/v1/projects/{project['project_id']}/observations",
            json=observation,
            headers={**AUTH, "Idempotency-Key": "oven-obs"},
        )
        assert first.status_code == 201, first.text
        replay = client.post(
            f"/v1/projects/{project['project_id']}/observations",
            json=observation,
            headers={**AUTH, "Idempotency-Key": "oven-obs"},
        )
        assert replay.status_code == 201, replay.text
        assert replay.json() == first.json()
        remaining = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert [row["run_id"] for row in remaining if row["plan_id"] == body["plan_id"]] == [
            panel for panel in body["run_ids"] if panel != "P03"
        ]
        second = _save(client, project["project_id"], design, first.json()["revision"], "oven-plan-2")
        assert second.status_code == 201, second.text
        assert second.json()["plan_id"] != body["plan_id"]
        assert "P03" in second.json()["pending_run_ids"]
        both = client.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert {row["plan_id"] for row in both if row["run_id"] == "P03"} == {second.json()["plan_id"]}
        blocked = _oven(cycles_per_day=1)
        refused = _save(client, project["project_id"], blocked, second.json()["revision"], "oven-blocked")
        assert refused.status_code == 201, refused.text
        assert refused.json()["status"] == "needs_blocking"
        assert refused.json()["pending_run_ids"] == []
        assert refused.json()["plan"]["run_sheet"] == []


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start(workspace: Path, port: int, log_path: Path) -> subprocess.Popen:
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


def _stop(proc: subprocess.Popen | None) -> None:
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


def _wait(proc: subprocess.Popen, base: str, log_path: Path) -> None:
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


def test_shared_oven_reopens_after_process_restart(tmp_path):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    first_log = tmp_path / "server-a.log"
    second_log = tmp_path / "server-b.log"
    first = _start(workspace, port, first_log)
    second = None
    try:
        _wait(first, base, first_log)
        with SatorClient(base, "pilot-key", timeout=30.0) as client:
            created = client.create_project(
                "Shared oven",
                "Does the hotter cycle dry the film sooner?",
                idempotency_key="restart-oven-create",
            )
            saved = client.save_plan(
                created["project_id"], _oven(), expected_revision=1, idempotency_key="restart-oven-plan"
            )
            assert saved["run_ids"] == [f"P{index:02d}" for index in range(1, 13)]
            assert [row["panel_id"] for row in saved["plan"]["reserved_sheet"]] == ["P13", "P14", "P15", "P16"]
        _stop(first)
        first = None
        second = _start(workspace, port, second_log)
        _wait(second, base, second_log)
        with SatorClient(base, "pilot-key", timeout=30.0) as client:
            opened = client.open_project(created["project_id"])
            assert opened["plans"][0]["plan"]["run_sheet"][0]["day_id"]
            pending = client.pending_runs(created["project_id"])["runs"]
            assert [row["run_id"] for row in pending] == saved["run_ids"]
            original = {row["panel_id"]: row for row in saved["plan"]["run_sheet"]}
            for row in pending:
                source = original[row["panel_id"]]
                assert row["day_id"] == source["day_id"]
                assert row["cycle_id"] == source["cycle_id"]
                assert row["stage"] == source["stage"]
                assert row["settings"] == source["settings"]
    finally:
        _stop(first)
        _stop(second)
