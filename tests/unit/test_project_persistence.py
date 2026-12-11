"""Reopen a saved screening study and replay a single observation write."""

from __future__ import annotations

import re
from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from sator_os_engine.settings import Settings, get_settings

_PROJECT_ID = re.compile(r"^prj_[0-9a-f]{12}$")
_PLAN_ID = re.compile(r"^pln_[0-9a-f]{12}$")
_OBS_ID = re.compile(r"^obs_[0-9a-f]{12}$")


def _two_factor_design() -> dict:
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
                {
                    "name": "gap_mm",
                    "type": "float",
                    "min": 0.0,
                    "max": 0.4,
                    "resolution": 0.1,
                    "unit": "mm",
                },
                {
                    "name": "temp_c",
                    "type": "float",
                    "min": 20.0,
                    "max": 40.0,
                    "resolution": 1.0,
                    "unit": "°C",
                },
            ]
        },
    }


def _session(monkeypatch, workspace):
    monkeypatch.setenv("SATOR_API_KEY", "pilot-key")
    monkeypatch.setenv("SATOR_DEPLOYMENT_OWNER", "pilot-lab")
    monkeypatch.setenv("SATOR_WORKSPACE_DIR", str(workspace))
    get_settings.cache_clear()

    def open_client():
        return TestClient(create_app())

    return open_client


def create_app():
    from sator_os_engine.api.app import create_app as _create_app

    return _create_app(Settings())


def test_second_client_recovers_the_sheet_and_one_retry(tmp_path, monkeypatch):
    workspace = tmp_path / "lab"
    workspace.mkdir()
    open_client = _session(monkeypatch, workspace)
    design = _two_factor_design()
    auth = {"x-api-key": "pilot-key"}

    with open_client() as first:
        screened = first.post("/v1/design", json=design, headers=auth)
        assert screened.status_code == 200, screened.text
        reference = screened.json()
        assert reference["status"] == "ready"
        sheet = reference["run_sheet"]
        assert [row["run_id"] for row in sheet] == ["R01", "R02", "R03", "R04", "R05", "R06"]
        assert reference["manager"]["budget"] == 8
        assert reference["manager"]["committed"] == 6
        assert reference["reserved_slots"]
        assert all(slot["run_id"] is None for slot in reference["reserved_slots"])

        created = first.post(
            "/v1/projects",
            json={
                "title": "Two-factor panel screen",
                "decision": "Which of gap and temperature moves panel strength enough to matter?",
            },
            headers={**auth, "Idempotency-Key": "s1-create"},
        )
        assert created.status_code == 201, created.text
        project = created.json()
        project_id = project["project_id"]
        assert _PROJECT_ID.match(project_id)
        assert project["revision"] == 1
        assert project["owner_id"] == "pilot-lab"
        created_at = datetime.fromisoformat(project["created_at"])
        expires_at = datetime.fromisoformat(project["expires_at"])
        assert expires_at - created_at == timedelta(days=30)

        saved = first.post(
            f"/v1/projects/{project_id}/plans",
            json={"expected_revision": 1, "design": design},
            headers={**auth, "Idempotency-Key": "s1-plan"},
        )
        assert saved.status_code == 201, saved.text
        plan_body = saved.json()
        plan_id = plan_body["plan_id"]
        assert _PLAN_ID.match(plan_id)
        assert plan_body["revision"] == 2
        assert plan_body["status"] == "ready"
        assert plan_body["plan"] == reference
        assert plan_body["run_ids"] == [row["run_id"] for row in sheet]
        assert plan_body["pending_run_ids"] == plan_body["run_ids"]

    with open_client() as second:
        opened = second.get(f"/v1/projects/{project_id}", headers=auth)
        assert opened.status_code == 200, opened.text
        reopened = opened.json()
        assert reopened["revision"] == 2
        assert reopened["decision"].startswith("Which of gap")
        assert reopened["pending_summary"]["pending_runs"] == len(sheet)
        assert reopened["plans"][0]["plan_id"] == plan_id

        pending = second.get(
            f"/v1/projects/{project_id}/runs",
            params={"status": "pending"},
            headers=auth,
        )
        assert pending.status_code == 200, pending.text
        runs = pending.json()["runs"]
        assert [row["run_id"] for row in runs] == [row["run_id"] for row in sheet]
        assert {row["plan_id"] for row in runs} == {plan_id}
        by_id = {row["run_id"]: row for row in runs}
        for original in sheet:
            recovered = by_id[original["run_id"]]
            assert recovered["settings"] == original["settings"]
            assert recovered["units"] == original["units"]
            assert recovered["replicate_group"] == original["replicate_group"]
            assert recovered["replicate_index"] == original["replicate_index"]
            assert recovered["physical_run_id"] == f"{plan_id}:{original['run_id']}"
            assert recovered["status"] == "pending"
        assert all(slot["run_id"] not in by_id for slot in reference["reserved_slots"])

        target = next(row for row in runs if row["role"] == "centre")
        actual = dict(target["settings"])
        actual["temp_c"] = target["settings"]["temp_c"] + 1.0
        observation = {
            "expected_revision": 2,
            "plan_id": plan_id,
            "run_id": target["run_id"],
            "actual_settings": actual,
            "measured_name": "panel strength",
            "measured_value": 12.5,
            "units": "MPa",
            "measured_at": "2026-12-08T08:30:00+00:00",
            "source": "bench notebook p.4",
        }
        headers = {**auth, "Idempotency-Key": "s1-obs"}
        first_write = second.post(
            f"/v1/projects/{project_id}/observations",
            json=observation,
            headers=headers,
        )
        assert first_write.status_code == 201, first_write.text
        recorded = first_write.json()
        assert _OBS_ID.match(recorded["observation_id"])
        assert recorded["revision"] == 3
        assert recorded["planned_settings"] == target["settings"]
        assert recorded["actual_settings"] == actual
        replay = second.post(
            f"/v1/projects/{project_id}/observations",
            json=observation,
            headers=headers,
        )
        assert replay.status_code == 201, replay.text
        assert replay.json() == recorded

    with open_client() as third:
        reopened = third.get(f"/v1/projects/{project_id}", headers=auth)
        assert reopened.status_code == 200, reopened.text
        assert reopened.json()["revision"] == 3
        pending = third.get(
            f"/v1/projects/{project_id}/runs",
            params={"status": "pending"},
            headers=auth,
        )
        assert pending.status_code == 200, pending.text
        remaining = pending.json()["runs"]
        assert target["run_id"] not in {row["run_id"] for row in remaining}
        assert len(remaining) == len(sheet) - 1
        readings = third.get(f"/v1/projects/{project_id}/observations", headers=auth)
        assert readings.status_code == 200, readings.text
        observations = readings.json()["observations"]
        assert len(observations) == 1
        assert observations[0]["observation_id"] == recorded["observation_id"]
        assert observations[0]["run_id"] == target["run_id"]
        assert observations[0]["plan_id"] == plan_id
