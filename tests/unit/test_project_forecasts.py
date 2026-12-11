"""Seal one forecast to a booked run and read it back after restart."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock, Thread

import httpx
from fastapi.testclient import TestClient

from sator_os_engine.client import SatorClient
from sator_os_engine.projects.errors import ProjectError
from sator_os_engine.projects.service import ProjectService
from sator_os_engine.settings import Settings, get_settings

AUTH = {"x-api-key": "pilot-key"}
_ROOT = Path(__file__).resolve().parents[2]
_INGREDIENTS = (
    ("Blast Furnace Slag", 0.0),
    ("Fly Ash", 0.0),
    ("Superplasticizer", 1.5),
    ("Coarse Aggregate", 1100.0),
    ("Fine Aggregate", 760.0),
)


def _two_factor(seed: int = 4) -> dict:
    return {
        "intent": "screening",
        "n": 8,
        "seed": seed,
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


def _digest(body: dict) -> str:
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _context() -> dict:
    return {
        "fixed_ingredients": [{"name": name, "value": value, "unit": "kg/m3"} for name, value in _INGREDIENTS],
        "day7_break": {"value": 21.0, "unit": "MPa"},
    }


def _forecast(plan_id: str, run: dict, revision: int, value: float = 42.5) -> dict:
    return {
        "expected_revision": revision,
        "plan_id": plan_id,
        "run_id": run["run_id"],
        "booked_settings": dict(run["settings"]),
        "context": _context(),
        "content": {
            "value": value,
            "unit": run["outcome_unit"],
            "method": "gp",
            "method_version": "1",
            "training_identity": "synthetic-fit",
            "cutoff": "day-7 break",
            "decision": None,
        },
    }


def _reading(plan_id: str, run: dict, revision: int, **extra: object) -> dict:
    body = {
        "expected_revision": revision,
        "plan_id": plan_id,
        "run_id": run["run_id"],
        "actual_settings": dict(run["settings"]),
        "measured_name": "panel strength",
        "measured_value": 40.0,
        "units": run["outcome_unit"],
        "measured_at": "2026-12-08T17:00:00+00:00",
        "source": "lab-book",
    }
    body.update(extra)
    return body


def _create(client: TestClient) -> dict:
    response = client.post(
        "/v1/projects",
        json={"title": "Two-factor panel screen", "decision": "Which factor moves panel strength enough to matter?"},
        headers={**AUTH, "Idempotency-Key": "forecast-create"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _save(client: TestClient, project_id: str, revision: int, key: str, seed: int = 4) -> dict:
    response = client.post(
        f"/v1/projects/{project_id}/plans",
        json={"expected_revision": revision, "design": _two_factor(seed)},
        headers={**AUTH, "Idempotency-Key": key},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _run(client: TestClient, project_id: str, plan_id: str, run_id: str) -> dict:
    pending = client.get(f"/v1/projects/{project_id}/runs", params={"status": "pending"}, headers=AUTH)
    assert pending.status_code == 200, pending.text
    return next(row for row in pending.json()["runs"] if row["plan_id"] == plan_id and row["run_id"] == run_id)


def _post_forecast(client: TestClient, project_id: str, body: dict, key: str) -> httpx.Response:
    return client.post(
        f"/v1/projects/{project_id}/forecasts",
        json=body,
        headers={**AUTH, "Idempotency-Key": key},
    )


def _clock(monkeypatch, stamp: str) -> dict[str, str]:
    state = {"now": stamp}
    monkeypatch.setattr("sator_os_engine.projects.service._now", lambda: state["now"])
    return state


def _advance(state: dict[str, str], days: int) -> None:
    state["now"] = (datetime.fromisoformat(state["now"]) + timedelta(days=days)).isoformat()


def test_freeze_replays_and_rejects_a_different_forecast(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        project = _create(client)
        plan = _save(client, project["project_id"], 1, "forecast-plan")
        run = _run(client, project["project_id"], plan["plan_id"], "R01")
        body = _forecast(plan["plan_id"], run, plan["revision"])
        mismatched = _forecast(plan["plan_id"], run, plan["revision"])
        mismatched["booked_settings"] = dict(run["settings"])
        mismatched["booked_settings"]["gap_mm"] = run["settings"]["gap_mm"] + 0.1
        rejected = _post_forecast(client, project["project_id"], mismatched, "forecast-mismatch")
        assert rejected.status_code == 422, rejected.text
        sealed = _post_forecast(client, project["project_id"], body, "forecast-mismatch")
        assert sealed.status_code == 201, sealed.text
        forecast = sealed.json()
        assert forecast["forecast_id"].startswith("fct_")
        assert forecast["digest"] == _digest(forecast["sealed"])
        assert forecast["commit_seq"] == forecast["revision"] == plan["revision"] + 1
        assert forecast["booked_settings"] == run["settings"]
        assert forecast["context"] == body["context"]
        assert forecast["content"] == body["content"]
        assert forecast["outcome"] == {"measure": "panel strength", "unit": "MPa"}
        assert forecast["frozen_at"]
        replay = _post_forecast(client, project["project_id"], body, "forecast-mismatch")
        assert replay.status_code == 201, replay.text
        assert replay.json() == forecast
        listed = client.get(f"/v1/projects/{project['project_id']}/forecasts", headers=AUTH)
        assert listed.status_code == 200, listed.text
        assert listed.json()["forecasts"] == [forecast]
        replacement = _forecast(plan["plan_id"], run, forecast["revision"], value=50.0)
        conflict = _post_forecast(client, project["project_id"], replacement, "forecast-replace")
        assert conflict.status_code == 409, conflict.text
        assert conflict.json()["detail"]["reason"] == "forecast conflict"
        assert conflict.json()["detail"]["forecast_id"] == forecast["forecast_id"]
        changed = dict(body)
        changed["content"] = dict(body["content"])
        changed["content"]["value"] = 51.0
        idempotent = _post_forecast(client, project["project_id"], changed, "forecast-mismatch")
        assert idempotent.status_code == 409, idempotent.text
        assert idempotent.json()["detail"]["reason"] == "idempotency conflict"
        again = client.get(f"/v1/projects/{project['project_id']}/forecasts", headers=AUTH)
        assert again.json()["forecasts"] == [forecast]


def test_filters_distinguish_two_plans_that_share_r01(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        project = _create(client)
        first = _save(client, project["project_id"], 1, "plan-a", seed=4)
        second = _save(client, project["project_id"], first["revision"], "plan-b", seed=5)
        left = _run(client, project["project_id"], first["plan_id"], "R01")
        right = _run(client, project["project_id"], second["plan_id"], "R01")
        other = _run(client, project["project_id"], first["plan_id"], "R02")
        sealed_left = _post_forecast(
            client, project["project_id"], _forecast(first["plan_id"], left, second["revision"], 42.5), "freeze-a"
        )
        assert sealed_left.status_code == 201, sealed_left.text
        sealed_right = _post_forecast(
            client,
            project["project_id"],
            _forecast(second["plan_id"], right, sealed_left.json()["revision"], 28.0),
            "freeze-b",
        )
        assert sealed_right.status_code == 201, sealed_right.text
        observed = client.post(
            f"/v1/projects/{project['project_id']}/observations",
            json=_reading(first["plan_id"], other, sealed_right.json()["revision"]),
            headers={**AUTH, "Idempotency-Key": "obs-r02"},
        )
        assert observed.status_code == 201, observed.text
        project_id = project["project_id"]

        def names(params: dict) -> list[tuple[str, str]]:
            response = client.get(f"/v1/projects/{project_id}/forecasts", params=params, headers=AUTH)
            assert response.status_code == 200, response.text
            return [(row["plan_id"], row["run_id"]) for row in response.json()["forecasts"]]

        assert names({"plan_id": first["plan_id"]}) == [(first["plan_id"], "R01")]
        assert names({"run_id": "R01"}) == [(first["plan_id"], "R01"), (second["plan_id"], "R01")]
        assert names({"plan_id": second["plan_id"], "run_id": "R01"}) == [(second["plan_id"], "R01")]
        assert names({"plan_id": first["plan_id"], "run_id": "R02"}) == []
        ledger = client.get(f"/v1/projects/{project_id}/observations", headers=AUTH)
        assert [row["run_id"] for row in ledger.json()["observations"]] == ["R02"]
        assert ledger.json()["observations"][0]["measured_value"] == 40.0


def test_observation_after_freeze_orders_the_commits(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    clock = _clock(monkeypatch, "2026-12-08T18:00:00+00:00")
    with _app() as client:
        project = _create(client)
        plan = _save(client, project["project_id"], 1, "order-plan")
        run = _run(client, project["project_id"], plan["plan_id"], "R01")
        sealed = _post_forecast(
            client, project["project_id"], _forecast(plan["plan_id"], run, plan["revision"]), "order-freeze"
        )
        assert sealed.status_code == 201, sealed.text
        recorded = client.post(
            f"/v1/projects/{project['project_id']}/observations",
            json=_reading(plan["plan_id"], run, sealed.json()["revision"]),
            headers={**AUTH, "Idempotency-Key": "order-obs"},
        )
        assert recorded.status_code == 201, recorded.text
        assert sealed.json()["frozen_at"] == recorded.json()["recorded_at"] == clock["now"]
        assert sealed.json()["commit_seq"] < recorded.json()["commit_seq"]
        late = _post_forecast(
            client,
            project["project_id"],
            _forecast(plan["plan_id"], run, recorded.json()["revision"], value=9.0),
            "order-late",
        )
        assert late.status_code == 409, late.text
        assert late.json()["detail"]["reason"] == "forecast after measurement"
        listed = client.get(f"/v1/projects/{project['project_id']}/forecasts", headers=AUTH)
        assert listed.json()["forecasts"] == [sealed.json()]
        ledger = client.get(f"/v1/projects/{project['project_id']}/observations", headers=AUTH)
        assert ledger.json()["observations"][0]["observation_id"] == recorded.json()["observation_id"]


def test_two_factor_booking_carries_five_confirmed_ingredients(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        project = _create(client)
        plan = _save(client, project["project_id"], 1, "evidence-plan")
        run = _run(client, project["project_id"], plan["plan_id"], "R01")
        supplemental = [
            {"name": name, "value": value, "unit": "kg/m3", "source": "batch ticket"} for name, value in _INGREDIENTS
        ]
        body = _reading(plan["plan_id"], run, plan["revision"], supplemental=supplemental)
        recorded = client.post(
            f"/v1/projects/{project['project_id']}/observations",
            json=body,
            headers={**AUTH, "Idempotency-Key": "evidence-obs"},
        )
        assert recorded.status_code == 201, recorded.text
        saved = recorded.json()
        assert set(saved["actual_settings"]) == set(run["settings"])
        assert saved["supplemental"] == supplemental
        assert "Blast Furnace Slag" not in saved["actual_settings"]
        listed = client.get(f"/v1/projects/{project['project_id']}/observations", headers=AUTH)
        assert listed.json()["observations"][0]["supplemental"] == supplemental


def test_partial_observation_keeps_the_missing_factor_unset(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        project = _create(client)
        plan = _save(client, project["project_id"], 1, "partial-plan")
        run = _run(client, project["project_id"], plan["plan_id"], "R01")
        incomplete = _reading(plan["plan_id"], run, plan["revision"])
        incomplete["actual_settings"] = {"gap_mm": run["settings"]["gap_mm"]}
        refused = client.post(
            f"/v1/projects/{project['project_id']}/observations",
            json=incomplete,
            headers={**AUTH, "Idempotency-Key": "partial-refused"},
        )
        assert refused.status_code == 422, refused.text
        incomplete["missing_settings"] = ["temp_c"]
        recorded = client.post(
            f"/v1/projects/{project['project_id']}/observations",
            json=incomplete,
            headers={**AUTH, "Idempotency-Key": "partial-refused"},
        )
        assert recorded.status_code == 201, recorded.text
        saved = recorded.json()
        assert saved["actual_settings"] == {"gap_mm": run["settings"]["gap_mm"]}
        assert "temp_c" not in saved["actual_settings"]
        assert saved["missing_settings"] == ["temp_c"]
        assert saved["planned_settings"]["temp_c"] == run["settings"]["temp_c"]
        assert saved["measured_value"] == 40.0
        assert saved["source"] == "lab-book"
        listed = client.get(f"/v1/projects/{project['project_id']}/observations", headers=AUTH)
        assert listed.json()["observations"][0]["missing_settings"] == ["temp_c"]
        assert "temp_c" not in listed.json()["observations"][0]["actual_settings"]


def test_concurrent_freeze_and_observation_leave_one_follow_up(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        project = _create(client)
        plan = _save(client, project["project_id"], 1, "race-plan")
        run = _run(client, project["project_id"], plan["plan_id"], "R01")
        project_id = project["project_id"]
        plan_id = plan["plan_id"]
    service = ProjectService(workspace, "pilot-lab")
    forecast_body = _forecast(plan_id, run, 2)
    observation_body = _reading(plan_id, run, 2)
    outcomes: list[tuple[str, tuple]] = []
    guard = Lock()

    def freeze() -> None:
        try:
            result = (
                "ok",
                service.freeze_forecast(
                    project_id,
                    expected_revision=2,
                    plan_id=plan_id,
                    run_id="R01",
                    booked_settings=forecast_body["booked_settings"],
                    context=forecast_body["context"],
                    content=forecast_body["content"],
                    idempotency_key="race-freeze",
                    method="POST",
                    path=f"/v1/projects/{project_id}/forecasts",
                    body=forecast_body,
                ),
            )
        except ProjectError as exc:
            result = ("err", exc.status_code, exc.detail)
        with guard:
            outcomes.append(("freeze", result))

    def observe() -> None:
        try:
            result = (
                "ok",
                service.record_observation(
                    project_id,
                    expected_revision=2,
                    plan_id=plan_id,
                    run_id="R01",
                    actual_settings=observation_body["actual_settings"],
                    measured_name=observation_body["measured_name"],
                    measured_value=observation_body["measured_value"],
                    units=observation_body["units"],
                    measured_at=observation_body["measured_at"],
                    source=observation_body["source"],
                    idempotency_key="race-obs",
                    method="POST",
                    path=f"/v1/projects/{project_id}/observations",
                    body=observation_body,
                ),
            )
        except ProjectError as exc:
            result = ("err", exc.status_code, exc.detail)
        with guard:
            outcomes.append(("observe", result))

    threads = [Thread(target=freeze), Thread(target=observe)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wins = [item for item in outcomes if item[1][0] == "ok"]
    losses = [item for item in outcomes if item[1][0] == "err"]
    assert len(wins) == 1
    assert len(losses) == 1
    assert losses[0][1][1] == 409
    reason = losses[0][1][2]["reason"]
    if wins[0][0] == "freeze":
        assert reason == "revision conflict"
        current = losses[0][1][2]["current_revision"]
        status, saved = service.record_observation(
            project_id,
            expected_revision=current,
            plan_id=plan_id,
            run_id="R01",
            actual_settings=observation_body["actual_settings"],
            measured_name=observation_body["measured_name"],
            measured_value=observation_body["measured_value"],
            units=observation_body["units"],
            measured_at=observation_body["measured_at"],
            source=observation_body["source"],
            idempotency_key="race-obs-retry",
            method="POST",
            path=f"/v1/projects/{project_id}/observations",
            body={**observation_body, "expected_revision": current},
        )
        assert status == 201
        assert wins[0][1][1][1]["commit_seq"] < saved["commit_seq"]
    else:
        assert reason == "forecast after measurement"
        current = wins[0][1][1][1]["revision"]
        try:
            service.freeze_forecast(
                project_id,
                expected_revision=current,
                plan_id=plan_id,
                run_id="R01",
                booked_settings=forecast_body["booked_settings"],
                context=forecast_body["context"],
                content=forecast_body["content"],
                idempotency_key="race-freeze-retry",
                method="POST",
                path=f"/v1/projects/{project_id}/forecasts",
                body={**forecast_body, "expected_revision": current},
            )
        except ProjectError as exc:
            assert exc.status_code == 409
            assert exc.detail["reason"] == "forecast after measurement"
        else:
            raise AssertionError("a freeze after the winning observation was stored")
        assert service.list_forecasts(project_id)["forecasts"] == []
        assert len(service.list_observations(project_id)["observations"]) == 1


def test_expired_study_drops_its_forecast(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    state = _clock(monkeypatch, "2026-12-08T08:00:00+00:00")
    with _app() as client:
        project = _create(client)
        plan = _save(client, project["project_id"], 1, "expire-plan")
        run = _run(client, project["project_id"], plan["plan_id"], "R01")
        body = _forecast(plan["plan_id"], run, plan["revision"])
        sealed = _post_forecast(client, project["project_id"], body, "expire-freeze")
        assert sealed.status_code == 201, sealed.text
        _advance(state, 31)
        opened = client.get(f"/v1/projects/{project['project_id']}", headers=AUTH)
        assert opened.status_code == 404, opened.text
        listed = client.get(f"/v1/projects/{project['project_id']}/forecasts", headers=AUTH)
        assert listed.status_code == 404, listed.text
        replay = _post_forecast(client, project["project_id"], body, "expire-freeze")
        assert replay.status_code == 404, replay.text
    connection = sqlite3.connect(workspace / "sator.sqlite")
    forecast_count = connection.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
    stored = connection.execute(
        "SELECT status_code, response_json FROM idempotency WHERE idempotency_key = 'expire-freeze'"
    ).fetchone()
    connection.close()
    assert forecast_count == 0
    assert stored[0] == 409
    assert stored[1] == "{}"


def test_export_restores_a_forecast_and_an_old_bundle_imports_without_one(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        project = _create(client)
        plan = _save(client, project["project_id"], 1, "bundle-plan")
        run = _run(client, project["project_id"], plan["plan_id"], "R01")
        neighbour = _run(client, project["project_id"], plan["plan_id"], "R02")
        sealed = _post_forecast(
            client, project["project_id"], _forecast(plan["plan_id"], run, plan["revision"]), "bundle-freeze"
        )
        assert sealed.status_code == 201, sealed.text
        observed = client.post(
            f"/v1/projects/{project['project_id']}/observations",
            json=_reading(plan["plan_id"], neighbour, sealed.json()["revision"]),
            headers={**AUTH, "Idempotency-Key": "bundle-obs"},
        )
        assert observed.status_code == 201, observed.text
        exported = client.post(
            f"/v1/projects/{project['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "bundle-export"},
        )
        assert exported.status_code == 201, exported.text
        original = client.get(f"/v1/projects/{project['project_id']}/forecasts", headers=AUTH).json()["forecasts"]
    restored = tmp_path / "restored"
    restored.mkdir()
    relative = Path(exported.json()["bundle_directory"])
    shutil.copytree(workspace / relative, restored / relative)
    _configure(monkeypatch, restored)
    with _app() as client:
        imported = client.post(
            "/v1/imports",
            json={"bundle_directory": exported.json()["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "bundle-import"},
        )
        assert imported.status_code == 201, imported.text
        recovered = client.get(f"/v1/projects/{project['project_id']}/forecasts", headers=AUTH)
        assert recovered.status_code == 200, recovered.text
        assert recovered.json()["forecasts"] == original
    bare = tmp_path / "bare"
    bare.mkdir()
    _configure(monkeypatch, bare)
    with _app() as client:
        created = client.post(
            "/v1/projects",
            json={"title": "Older study", "decision": "This bundle predates forecasts."},
            headers={**AUTH, "Idempotency-Key": "legacy-create"},
        )
        assert created.status_code == 201, created.text
        saved = _save(client, created.json()["project_id"], 1, "legacy-plan")
        target = _run(client, created.json()["project_id"], saved["plan_id"], "R01")
        recorded = client.post(
            f"/v1/projects/{created.json()['project_id']}/observations",
            json=_reading(saved["plan_id"], target, saved["revision"]),
            headers={**AUTH, "Idempotency-Key": "legacy-obs"},
        )
        assert recorded.status_code == 201, recorded.text
        exported_bare = client.post(
            f"/v1/projects/{created.json()['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "legacy-export"},
        )
        assert exported_bare.status_code == 201, exported_bare.text
        bare_relative = Path(exported_bare.json()["bundle_directory"])
        manifest_path = bare / bare_relative / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["members"] = [
            member for member in manifest["members"] if member["name"] not in {"forecasts.json", "proposals.json"}
        ]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        (bare / bare_relative / "forecasts.json").unlink()
        proposals_path = bare / bare_relative / "proposals.json"
        if proposals_path.exists():
            proposals_path.unlink()
    destination = tmp_path / "legacy-home"
    destination.mkdir()
    shutil.copytree(bare / bare_relative, destination / bare_relative)
    _configure(monkeypatch, destination)
    with _app() as client:
        imported = client.post(
            "/v1/imports",
            json={"bundle_directory": exported_bare.json()["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "legacy-import"},
        )
        assert imported.status_code == 201, imported.text
        forecasts = client.get(f"/v1/projects/{created.json()['project_id']}/forecasts", headers=AUTH)
        assert forecasts.status_code == 200, forecasts.text
        assert forecasts.json()["forecasts"] == []
        ledger = client.get(f"/v1/projects/{created.json()['project_id']}/observations", headers=AUTH)
        assert ledger.json()["observations"][0]["observation_id"] == recorded.json()["observation_id"]


def _content(run: dict, value: object, **extra: object) -> dict:
    body = {
        "value": value,
        "unit": run["outcome_unit"],
        "method": "gp",
        "method_version": "1",
        "training_identity": "synthetic-fit",
        "cutoff": "day-7 break",
    }
    body.update(extra)
    return body


def test_reader_recomputes_the_digest_after_restart(tmp_path):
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
                idempotency_key="digest-create",
            )
            saved = client.save_plan(
                created["project_id"], _two_factor(), expected_revision=1, idempotency_key="digest-plan"
            )
            pending = client.pending_runs(created["project_id"])["runs"]
            first_run = next(row for row in pending if row["run_id"] == "R01")
            second_run = next(row for row in pending if row["run_id"] == "R02")
            omitted = _forecast(saved["plan_id"], first_run, saved["revision"], value=42)
            del omitted["content"]["decision"]
            explicit = _forecast(saved["plan_id"], second_run, saved["revision"] + 1, value=42.0)
            explicit["content"]["decision"] = None
            omitted_ack = client.freeze_forecast(created["project_id"], omitted, idempotency_key="digest-omit")
            explicit_ack = client.freeze_forecast(created["project_id"], explicit, idempotency_key="digest-null")
            assert explicit_ack["digest"] == _digest(explicit_ack["sealed"])
            assert explicit_ack["sealed"]["content"]["decision"] is None
        _stop_server(first)
        first = None
        second = _start_server(workspace, port, second_log)
        _wait_ready(second, base, second_log)
        with SatorClient(base, "pilot-key", timeout=30.0) as client:
            replay = client.freeze_forecast(created["project_id"], omitted, idempotency_key="digest-omit")
            assert replay == omitted_ack
            listed = client.list_forecasts(created["project_id"])
        by_run = {row["run_id"]: row for row in listed["forecasts"]}
        omitted_row = by_run["R01"]
        explicit_row = by_run["R02"]
        assert omitted_row["sealed"]["content"] == _content(first_run, 42)
        assert "decision" not in omitted_row["sealed"]["content"]
        assert explicit_row["sealed"]["content"]["decision"] is None
        assert omitted_row["digest"] == _digest(omitted_row["sealed"])
        assert explicit_row["digest"] == _digest(explicit_row["sealed"])
        assert omitted_row["digest"] != explicit_row["digest"]
        for row, run in ((omitted_row, first_run), (explicit_row, second_run)):
            sealed = row["sealed"]
            assert sealed["version"] == 1
            assert sealed["project_id"] == created["project_id"]
            assert sealed["plan_id"] == saved["plan_id"]
            assert sealed["run_id"] == run["run_id"]
            assert sealed["outcome"] == {"measure": "panel strength", "unit": "MPa"}
            assert sealed["booked_settings"] == run["settings"]
        assert omitted_row["sealed"]["content"]["value"] == 42
        assert explicit_row["sealed"]["content"]["value"] == 42.0
        assert isinstance(omitted_row["sealed"]["content"]["value"], int)
        assert isinstance(explicit_row["sealed"]["content"]["value"], float)
    finally:
        _stop_server(first)
        _stop_server(second)


def test_an_older_forecast_does_not_pretend_its_digest_can_be_rebuilt(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as client:
        project = _create(client)
        plan = _save(client, project["project_id"], 1, "legacy-plan")
        run = _run(client, project["project_id"], plan["plan_id"], "R01")
        request = _forecast(plan["plan_id"], run, plan["revision"])
        del request["content"]["decision"]
        stored_content = dict(request["content"])
        stored_content["decision"] = None
        digest = _digest(request)
        connection = sqlite3.connect(workspace / "sator.sqlite")
        connection.execute(
            """
            INSERT INTO forecasts (
                forecast_id, project_id, plan_id, run_id, owner_id, commit_seq, frozen_at, digest,
                booked_settings_json, context_json, content_json, outcome_measure, outcome_unit, sealed_json
            ) VALUES (?, ?, ?, ?, 'pilot-lab', 3, '2026-12-08T18:00:00+00:00', ?, ?, ?, ?, 'panel strength', 'MPa', NULL)
            """,
            (
                "fct_legacydigest",
                project["project_id"],
                plan["plan_id"],
                "R01",
                digest,
                json.dumps(run["settings"], sort_keys=True, separators=(",", ":")),
                json.dumps(request["context"], sort_keys=True, separators=(",", ":")),
                json.dumps(stored_content, sort_keys=True, separators=(",", ":")),
            ),
        )
        connection.commit()
        connection.close()
        listed = client.get(f"/v1/projects/{project['project_id']}/forecasts", headers=AUTH)
        assert listed.status_code == 200, listed.text
        row = listed.json()["forecasts"][0]
        assert row["forecast_id"] == "fct_legacydigest"
        assert "sealed" not in row
        assert row["digest"] == digest
        assert row["content"]["decision"] is None
        rebuilt = {
            "version": 1,
            "project_id": row["project_id"],
            "plan_id": row["plan_id"],
            "run_id": row["run_id"],
            "outcome": row["outcome"],
            "booked_settings": row["booked_settings"],
            "context": row["context"],
            "content": row["content"],
        }
        assert _digest(rebuilt) != row["digest"]
        current = _post_forecast(client, project["project_id"], _forecast(plan["plan_id"], run, 2), "legacy-live")
        assert current.status_code == 409, current.text
        assert current.json()["detail"]["reason"] == "forecast conflict"
        assert current.json()["detail"]["forecast_id"] == "fct_legacydigest"
        exported = client.post(
            f"/v1/projects/{project['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "legacy-forecast-export"},
        )
        assert exported.status_code == 201, exported.text
    copied = tmp_path / "older-bundle"
    copied.mkdir()
    relative = Path(exported.json()["bundle_directory"])
    shutil.copytree(workspace / relative, copied / relative)
    forecasts_path = copied / relative / "forecasts.json"
    rows = json.loads(forecasts_path.read_text(encoding="utf-8"))
    for item in rows:
        item.pop("sealed", None)
    raw = (json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    forecasts_path.write_bytes(raw)
    manifest_path = copied / relative / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for member in manifest["members"]:
        if member["name"] == "forecasts.json":
            member["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _configure(monkeypatch, copied)
    with _app() as client:
        imported = client.post(
            "/v1/imports",
            json={"bundle_directory": exported.json()["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "legacy-forecast-import"},
        )
        assert imported.status_code == 201, imported.text
        recovered = client.get(f"/v1/projects/{project['project_id']}/forecasts", headers=AUTH)
        assert recovered.status_code == 200, recovered.text
        restored = recovered.json()["forecasts"][0]
        assert "sealed" not in restored
        assert restored["digest"] == digest
        assert restored["content"]["value"] == stored_content["value"]


def test_forecast_survives_process_restart(tmp_path):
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
                created["project_id"], _two_factor(), expected_revision=1, idempotency_key="restart-plan"
            )
            pending = client.pending_runs(created["project_id"])["runs"]
            run = next(row for row in pending if row["run_id"] == "R01")
            body = _forecast(saved["plan_id"], run, saved["revision"])
            sealed = client.freeze_forecast(created["project_id"], body, idempotency_key="restart-freeze")
        _stop_server(first)
        first = None
        second = _start_server(workspace, port, second_log)
        _wait_ready(second, base, second_log)
        with SatorClient(base, "pilot-key", timeout=30.0) as client:
            replay = client.freeze_forecast(created["project_id"], body, idempotency_key="restart-freeze")
            assert replay == sealed
            listed = client.list_forecasts(created["project_id"], plan_id=saved["plan_id"], run_id="R01")
            assert listed["forecasts"] == [sealed]
            assert listed["forecasts"][0]["digest"] == _digest(listed["forecasts"][0]["sealed"])
            assert listed["forecasts"][0]["content"]["value"] == 42.5
            assert listed["forecasts"][0]["context"]["fixed_ingredients"][4]["name"] == "Fine Aggregate"
    finally:
        _stop_server(first)
        _stop_server(second)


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
