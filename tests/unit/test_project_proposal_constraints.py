"""Carry a saved feasible region into a proposal and reject an infeasible recipe."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sator_os_engine.projects.errors import ProjectError
from sator_os_engine.projects.proposals import (
    build_problem,
    measurement_deviations,
    proposal_candidates,
)
from sator_os_engine.settings import Settings, get_settings

AUTH = {"x-api-key": "pilot-key"}
_SUM = [{"indices": [0, 1], "target_sum": 1.0}]
_RATIO = [{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}]


def _mixture(**extra: object) -> dict:
    design = {
        "search_space": {
            "parameters": [
                {"name": "resin", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.1},
                {"name": "filler", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.1},
            ]
        },
        "sum_constraints": _SUM,
        "ratio_constraints": _RATIO,
        "max_nonzero": 2,
        "min_dose": 0.02,
    }
    design.update(extra)
    return design


def _observation(settings: dict, run_id: str = "R01") -> dict:
    return {
        "run_id": run_id,
        "measured_name": "panel strength",
        "measured_value": 12.0,
        "actual_settings": settings,
    }


def _problem(**extra: object):
    return build_problem(
        design=_mixture(**extra),
        seed=4,
        observations=[_observation({"resin": 0.4, "filler": 0.6})],
        pending=[],
        objectives={"panel strength": {"goal": "maximize"}},
        optimization_config=None,
    )


def test_saved_sum_and_ratio_reach_the_optimizer_request():
    problem = _problem()
    assert problem.optimization_config.sum_constraints == _SUM
    assert problem.optimization_config.ratio_constraints == _RATIO
    assert problem.optimization_config.ingredient_rules == {"max_nonzero": 2, "min_dose": 0.02}


def test_hold_fixed_keeps_the_factor_at_its_centre():
    problem = _problem(hold_fixed=["filler"])
    assert {"indices": [1], "target_sum": 0.5} in problem.optimization_config.sum_constraints
    filler = problem.search_space["parameters"][1]
    assert filler["min"] == 0.0 and filler["max"] == 1.0


def test_forbidden_corners_are_named_unsupported():
    with pytest.raises(ProjectError) as caught:
        _problem(forbidden=[{"resin": 0.0, "filler": 1.0}])
    assert caught.value.status_code == 422
    assert caught.value.detail["unsupported"] == ["forbidden"]


def test_conflicting_override_names_the_saved_field():
    with pytest.raises(ProjectError) as caught:
        build_problem(
            design=_mixture(),
            seed=4,
            observations=[_observation({"resin": 0.4, "filler": 0.6})],
            pending=[],
            objectives={"panel strength": {"goal": "maximize"}},
            optimization_config={"sum_constraints": [{"indices": [0, 1], "target_sum": 2.0}]},
        )
    assert caught.value.detail["reason"] == "constraint override conflicts with the saved plan"
    assert caught.value.detail["conflicts"] == ["sum_constraints"]


def test_infeasible_prediction_is_not_a_draft_candidate():
    problem = _problem()
    with pytest.raises(ProjectError) as caught:
        proposal_candidates(
            [
                {
                    "candidate": {"resin": 0.8, "filler": 0.8},
                    "objectives": [1.0],
                    "replicate": 1,
                    "control": False,
                }
            ],
            problem,
        )
    assert caught.value.detail["reason"] == "optimizer returned an infeasible candidate"
    deviations = measurement_deviations(problem, [_observation({"resin": 0.4, "filler": 0.6}, "R02")])
    assert deviations == []
    flagged = measurement_deviations(
        problem,
        [_observation({"resin": 0.8, "filler": 0.8}, "R02")],
    )
    assert flagged[0]["run_id"] == "R02"
    assert flagged[0]["violations"]


def _configure(monkeypatch, workspace: Path) -> None:
    monkeypatch.setenv("SATOR_API_KEY", "pilot-key")
    monkeypatch.setenv("SATOR_DEPLOYMENT_OWNER", "pilot-lab")
    monkeypatch.setenv("SATOR_WORKSPACE_DIR", str(workspace))
    get_settings.cache_clear()


def _app() -> TestClient:
    from sator_os_engine.api.app import create_app

    return TestClient(create_app(Settings()))


def _screen() -> dict:
    design = _mixture()
    design.pop("sum_constraints")
    design.pop("ratio_constraints")
    design.pop("max_nonzero")
    design.pop("min_dose")
    design.update(
        {
            "intent": "screening",
            "n": 4,
            "seed": 4,
            "centre_replicates": 0,
            "reserve": 0,
            "measure": "panel strength",
            "outcome_unit": "MPa",
        }
    )
    for parameter in design["search_space"]["parameters"]:
        parameter["unit"] = "fraction"
    return design


def _count(workspace: Path) -> int:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        return int(connection.execute("SELECT COUNT(*) FROM proposals").fetchone()[0])
    finally:
        connection.close()


def _install_restrictions(workspace: Path) -> None:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        raw = connection.execute("SELECT design_json FROM plans").fetchone()[0]
        design = json.loads(raw)
        design["sum_constraints"] = _SUM
        design["ratio_constraints"] = _RATIO
        design["max_nonzero"] = 2
        design["min_dose"] = 0.02
        connection.execute("UPDATE plans SET design_json = ?", (json.dumps(design),))
        connection.commit()
    finally:
        connection.close()


def _set_forbidden(workspace: Path, forbidden: list | None) -> None:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        raw = connection.execute("SELECT design_json FROM plans").fetchone()[0]
        design = json.loads(raw)
        if forbidden is None:
            design.pop("forbidden", None)
        else:
            design["forbidden"] = forbidden
        connection.execute("UPDATE plans SET design_json = ?", (json.dumps(design),))
        connection.commit()
    finally:
        connection.close()


def test_proposal_route_rejects_an_infeasible_recipe_and_round_trips(tmp_path, monkeypatch):
    workspace = tmp_path / "constrained"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    import sator_os_engine.core.optimizer.mobo_engine as engine

    real = engine.run_optimization
    seen: dict = {}

    def _infeasible(req, device="cpu", cuda_device=None, explain_rows=None):
        seen["req"] = req
        return {
            "predictions": [
                {
                    "candidate": {"resin": 0.8, "filler": 0.8},
                    "objectives": [1.0],
                    "replicate": 1,
                    "control": False,
                }
            ]
        }

    monkeypatch.setattr("sator_os_engine.core.optimizer.mobo_engine.run_optimization", _infeasible)
    with _app() as app:
        created = app.post(
            "/v1/projects",
            json={"title": "Mixture screen", "decision": "Which fraction raises panel strength?"},
            headers={**AUTH, "Idempotency-Key": "mix-create"},
        )
        assert created.status_code == 201, created.text
        project = created.json()
        saved = app.post(
            f"/v1/projects/{project['project_id']}/plans",
            json={"expected_revision": project["revision"], "design": _screen()},
            headers={**AUTH, "Idempotency-Key": "mix-plan"},
        )
        assert saved.status_code == 201, saved.text
        plan = saved.json()
        assert plan["status"] == "ready", plan
        runs = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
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
                    "measured_value": 10.0 + index,
                    "units": "MPa",
                    "measured_at": "2026-12-09T18:00:00+00:00",
                    "source": "lab-book",
                },
                headers={**AUTH, "Idempotency-Key": f"mix-obs-{run['run_id']}"},
            )
            assert recorded.status_code == 201, recorded.text
            revision = recorded.json()["revision"]
        _install_restrictions(workspace)
        body = {"expected_revision": revision, "objectives": {"panel strength": {"goal": "maximize"}}}
        refused = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": "mix-infeasible"},
        )
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"]["reason"] == "optimizer returned an infeasible candidate"
        assert seen["req"].optimization_config.sum_constraints == _SUM
        assert seen["req"].optimization_config.ratio_constraints == _RATIO
        assert seen["req"].optimization_config.ingredient_rules == {"max_nonzero": 2, "min_dose": 0.02}
        assert _count(workspace) == 0
        pending = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()
        assert pending["revision"] == revision
        assert [row["run_id"] for row in pending["runs"]] == [held["run_id"]]

        def _record(req, device="cpu", cuda_device=None, explain_rows=None):
            seen["real"] = req
            return real(req, device, cuda_device=cuda_device, explain_rows=explain_rows)

        monkeypatch.setattr("sator_os_engine.core.optimizer.mobo_engine.run_optimization", _record)
        live = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": "mix-live"},
        )
        assert seen["real"].optimization_config.sum_constraints == _SUM
        assert seen["real"].optimization_config.ratio_constraints == _RATIO
        if live.status_code == 422:
            assert live.json()["detail"]["reason"] == "optimizer could not search the saved region"
            assert _count(workspace) == 0
            assert (
                app.get(
                    f"/v1/projects/{project['project_id']}/runs",
                    params={"status": "pending"},
                    headers=AUTH,
                ).json()["revision"]
                == revision
            )

            def _feasible(req, device="cpu", cuda_device=None, explain_rows=None):
                return {
                    "predictions": [
                        {
                            "candidate": {"resin": 0.4, "filler": 0.6},
                            "objectives": [1.0],
                            "replicate": 1,
                            "control": False,
                        }
                    ]
                }

            monkeypatch.setattr(
                "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
                _feasible,
            )
            first = app.post(
                f"/v1/projects/{project['project_id']}/proposals",
                json=body,
                headers={**AUTH, "Idempotency-Key": "mix-proposal"},
            )
        else:
            first = live
        assert first.status_code == 201, first.text
        proposal = first.json()
        stored_key = "mix-proposal" if live.status_code == 422 else "mix-live"
        assert proposal["status"] == "proposed"
        assert proposal["started"] is False and proposal["pending"] is False
        assert proposal["pending_run_ids"] == [held["run_id"]]
        assert proposal["measured_deviations"]
        candidate = proposal["candidates"][0]
        assert candidate["run_id"] == "S01"
        assert candidate["started"] is False and candidate["pending"] is False
        from sator_os_engine.core.optimizer.project import is_feasible

        ordered = [candidate["settings"]["resin"], candidate["settings"]["filler"]]
        assert is_feasible(ordered, [(0.0, 1.0), (0.0, 1.0)], _SUM, _RATIO)
        assert seen["real"].optimization_config.sum_constraints == _SUM
        replay = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": stored_key},
        )
        assert replay.status_code == 201, replay.text
        assert replay.json()["proposal_id"] == proposal["proposal_id"]
        override = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={
                "expected_revision": proposal["revision"],
                "objectives": body["objectives"],
                "optimization_config": {"sum_constraints": [{"indices": [0, 1], "target_sum": 2.0}]},
            },
            headers={**AUTH, "Idempotency-Key": "mix-override"},
        )
        assert override.status_code == 422, override.text
        assert override.json()["detail"]["conflicts"] == ["sum_constraints"]
        _set_forbidden(workspace, [{"resin": 0.0, "filler": 1.0}])
        blocked = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": proposal["revision"], "objectives": body["objectives"]},
            headers={**AUTH, "Idempotency-Key": "mix-forbidden"},
        )
        assert blocked.status_code == 422, blocked.text
        assert blocked.json()["detail"]["unsupported"] == ["forbidden"]
        assert _count(workspace) == 1
        _set_forbidden(workspace, None)
        exported = app.post(
            f"/v1/projects/{project['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "mix-export"},
        )
        assert exported.status_code == 201, exported.text
        bundle = exported.json()

    recovered = tmp_path / "recovered"
    recovered.mkdir()
    relative = Path(bundle["bundle_directory"])
    shutil.copytree(workspace / relative, recovered / relative)
    _configure(monkeypatch, recovered)
    with _app() as app:
        imported = app.post(
            "/v1/imports",
            json={"bundle_directory": bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "mix-import"},
        )
        assert imported.status_code == 201, imported.text
        listed = app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH)
        assert listed.status_code == 200, listed.text
        assert listed.json()["proposals"] == [proposal]
        pending = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert [row["run_id"] for row in pending] == [held["run_id"]]
        assert "S01" not in {row["run_id"] for row in pending}

    older = tmp_path / "older"
    older.mkdir()
    shutil.copytree(workspace / relative, older / relative)
    manifest_path = older / relative / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["members"] = [member for member in manifest["members"] if member["name"] != "proposals.json"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (older / relative / "proposals.json").unlink()
    _configure(monkeypatch, older)
    with _app() as app:
        imported = app.post(
            "/v1/imports",
            json={"bundle_directory": bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "mix-older"},
        )
        assert imported.status_code == 201, imported.text
        listed = app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH)
        assert listed.json()["proposals"] == []
        pending = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert [row["run_id"] for row in pending] == [held["run_id"]]
    print(
        "constraints_ok"
        f" proposal {proposal['proposal_id']}"
        f" candidate {candidate['candidate_id']}"
        f" settings {candidate['settings']}"
        f" deviations {proposal['measured_deviations']}"
        f" held {held['run_id']}"
        f" revision {proposal['revision']}"
    )
