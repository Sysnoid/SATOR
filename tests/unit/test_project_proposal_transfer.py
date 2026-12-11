"""Forward optimizer evidence and transfer one constrained study to a new workspace."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from sator_os_engine.settings import Settings, get_settings

AUTH = {"x-api-key": "pilot-key"}


def _design() -> dict:
    return {
        "intent": "space_filling",
        "n": 4,
        "seed": 11,
        "measure": "panel strength",
        "outcome_unit": "MPa",
        "sum_constraints": [{"indices": [0, 1], "target_sum": 1.0}],
        "ratio_constraints": [{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
        "max_nonzero": 2,
        "min_dose": 0.02,
        "search_space": {
            "parameters": [
                {"name": "resin", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.05, "unit": "fraction"},
                {"name": "filler", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.05, "unit": "fraction"},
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


def _proposals(workspace: Path) -> int:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        return int(connection.execute("SELECT COUNT(*) FROM proposals").fetchone()[0])
    finally:
        connection.close()


def _report(status: str, *, enumerated: bool, free: int | None, feasible: int | None, occupied: int) -> dict:
    return {
        "predictions": [],
        "diagnostics": {
            "physical_occupancy": {
                "status": status,
                "grid_enumerated": enumerated,
                "feasible_grid": feasible,
                "free_feasible": free,
                "occupied": occupied,
                "returned_new": 0,
            }
        },
    }


def test_proposal_refusals_and_study_transfer(tmp_path, monkeypatch):
    workspace = tmp_path / "study"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as app:
        created = app.post(
            "/v1/projects",
            json={"title": "Transfer batch", "decision": "Which remaining fraction should run next?"},
            headers={**AUTH, "Idempotency-Key": "xfer-create"},
        )
        assert created.status_code == 201, created.text
        project = created.json()
        saved = app.post(
            f"/v1/projects/{project['project_id']}/plans",
            json={"expected_revision": project["revision"], "design": _design()},
            headers={**AUTH, "Idempotency-Key": "xfer-plan"},
        )
        assert saved.status_code == 201, saved.text
        plan = saved.json()
        pending = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        revision = plan["revision"]
        for index, run in enumerate(pending[:3], start=1):
            recorded = app.post(
                f"/v1/projects/{project['project_id']}/observations",
                json={
                    "expected_revision": revision,
                    "plan_id": plan["plan_id"],
                    "run_id": run["run_id"],
                    "actual_settings": run["settings"],
                    "measured_name": "panel strength",
                    "measured_value": 10 + index,
                    "units": "MPa",
                    "measured_at": "2026-12-09T18:30:00+00:00",
                    "source": "lab-book",
                },
                headers={**AUTH, "Idempotency-Key": f"xfer-obs-{index}"},
            )
            assert recorded.status_code == 201, recorded.text
            revision = recorded.json()["revision"]
        held = pending[3]
        body = {"expected_revision": revision, "objectives": {"panel strength": {"goal": "maximize"}}}

        def _refuse(result: object, key: str) -> dict:
            def _run(*args, **kwargs):
                if isinstance(result, Exception):
                    raise result
                return result

            monkeypatch.setattr("sator_os_engine.core.optimizer.mobo_engine.run_optimization", _run)
            response = app.post(
                f"/v1/projects/{project['project_id']}/proposals",
                json=body,
                headers={**AUTH, "Idempotency-Key": key},
            )
            assert response.status_code == 422, response.text
            current = app.get(
                f"/v1/projects/{project['project_id']}/runs",
                params={"status": "pending"},
                headers=AUTH,
            ).json()
            assert current["revision"] == revision
            assert [row["run_id"] for row in current["runs"]] == [held["run_id"]]
            assert app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH).json()["proposals"] == []
            assert _proposals(workspace) == 0
            return response.json()["detail"]

        exhausted = _refuse(
            _report("exhausted", enumerated=True, free=0, feasible=7, occupied=7),
            "xfer-exhausted",
        )
        assert exhausted == {
            "reason": "saved region is exhausted",
            "exhaustive": True,
            "available": 0,
            "feasible": 7,
            "occupied": 7,
        }
        search = _refuse(
            _report("unresolved", enumerated=False, free=None, feasible=None, occupied=4),
            "xfer-search",
        )
        assert search == {"reason": "search did not find a legal run", "exhaustive": False, "found": 0}
        assert "available" not in search
        solver = _refuse(RuntimeError("Optimization failed: InfeasibilityError"), "xfer-solver")
        assert solver == {"reason": "optimizer could not search the saved region", "failure": "solver"}

        def _draft(*args, **kwargs):
            return {"predictions": [{"candidate": {"resin": 0.65, "filler": 0.35}, "objectives": [1.0]}]}

        monkeypatch.setattr("sator_os_engine.core.optimizer.mobo_engine.run_optimization", _draft)
        proposed = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": "xfer-proposal"},
        )
        assert proposed.status_code == 201, proposed.text
        proposal = proposed.json()
        replay = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": "xfer-proposal"},
        )
        assert replay.status_code == 201, replay.text
        assert replay.json()["proposal_id"] == proposal["proposal_id"]
        assert replay.json()["candidates"][0]["candidate_id"] == proposal["candidates"][0]["candidate_id"]
        conflict = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": {"panel strength": {"goal": "minimize"}}},
            headers={**AUTH, "Idempotency-Key": "xfer-proposal"},
        )
        assert conflict.status_code == 409, conflict.text
        assert conflict.json()["detail"]["reason"] == "idempotency conflict"
        pending_after = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert [row["run_id"] for row in pending_after] == [held["run_id"]]
        assert proposal["candidates"][0]["pending"] is False
        observations = app.get(f"/v1/projects/{project['project_id']}/observations", headers=AUTH).json()[
            "observations"
        ]
        exported = app.post(
            f"/v1/projects/{project['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "xfer-export"},
        )
        assert exported.status_code == 201, exported.text
        bundle = exported.json()

    destination = tmp_path / "imported"
    destination.mkdir()
    relative = Path(bundle["bundle_directory"])
    shutil.copytree(workspace / relative, destination / relative)
    _configure(monkeypatch, destination)
    with _app() as app:
        imported = app.post(
            "/v1/imports",
            json={"bundle_directory": bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "xfer-import"},
        )
        assert imported.status_code == 201, imported.text
        recovered = app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH).json()["proposals"]
        assert recovered[0]["proposal_id"] == proposal["proposal_id"]
        assert recovered[0]["candidates"][0]["candidate_id"] == proposal["candidates"][0]["candidate_id"]
        assert recovered[0]["candidates"][0]["settings"] == {"resin": 0.65, "filler": 0.35}
        assert recovered[0]["pending_run_ids"] == [held["run_id"]]
        runs = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert len(runs) == 1
        assert runs[0]["run_id"] == held["run_id"]
        assert runs[0]["settings"] == held["settings"]
        assert runs[0]["outcome_unit"] == "MPa"
        assert runs[0]["measure"] == "panel strength"
        imported_observations = app.get(
            f"/v1/projects/{project['project_id']}/observations",
            headers=AUTH,
        ).json()["observations"]
        assert sorted((row["run_id"], row["units"], row["measured_value"]) for row in imported_observations) == sorted(
            (row["run_id"], row["units"], row["measured_value"]) for row in observations
        )
        assert sorted(row["measured_value"] for row in imported_observations) == [11, 12, 13]
    print(
        "transfer_ok "
        + json.dumps(
            {
                "project_id": project["project_id"],
                "plan_id": plan["plan_id"],
                "proposal_id": proposal["proposal_id"],
                "candidate_id": proposal["candidates"][0]["candidate_id"],
                "held": {"run_id": held["run_id"], "settings": held["settings"]},
                "exhausted": exhausted,
                "search": search,
                "solver": solver,
            },
            sort_keys=True,
        )
    )
