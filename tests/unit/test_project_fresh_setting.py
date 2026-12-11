"""A saved project asks for an untried setting when nothing is pending."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sator_os_engine.projects.proposals import build_problem
from sator_os_engine.settings import Settings, get_settings

AUTH = {"x-api-key": "pilot-key"}
_GRID = (0.0, 1.0, 2.0)


def _dose(n: int) -> dict:
    return {
        "intent": "space_filling",
        "n": n,
        "seed": 11,
        "measure": "assay",
        "outcome_unit": "mol",
        "search_space": {
            "parameters": [{"name": "dose", "type": "float", "min": 0.0, "max": 2.0, "resolution": 1.0, "unit": "mol"}]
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


def test_saved_project_marks_the_fresh_setting_request():
    problem = build_problem(
        design=_dose(3),
        seed=11,
        observations=[
            {"measured_name": "assay", "measured_value": 1.0, "actual_settings": {"dose": 0.0}},
        ],
        pending=[],
        objectives={"assay": {"goal": "maximize"}},
        optimization_config=None,
    )
    assert problem.dataset["fresh_setting"] is True
    assert "pending_X" not in problem.dataset
    assert problem.dataset["X"] == [[0.0]]
    assert problem.dataset["Y"] == [[1.0]]


def _measure(
    app: TestClient, project_id: str, plan_id: str, revision: int, runs: list, actuals: list[float], prefix: str
) -> int:
    for index, (run, actual) in enumerate(zip(runs, actuals, strict=True), start=1):
        recorded = app.post(
            f"/v1/projects/{project_id}/observations",
            json={
                "expected_revision": revision,
                "plan_id": plan_id,
                "run_id": run["run_id"],
                "actual_settings": {"dose": actual},
                "measured_name": "assay",
                "measured_value": 10.0 + actual,
                "units": "mol",
                "measured_at": "2026-12-09T18:30:00+00:00",
                "source": "lab-book",
            },
            headers={**AUTH, "Idempotency-Key": f"{prefix}-obs-{index}"},
        )
        assert recorded.status_code == 201, recorded.text
        revision = recorded.json()["revision"]
    return revision


def _open_plan(app: TestClient, title: str, decision: str, n: int, prefix: str) -> tuple[dict, dict, list]:
    created = app.post(
        "/v1/projects",
        json={"title": title, "decision": decision},
        headers={**AUTH, "Idempotency-Key": f"{prefix}-create"},
    )
    assert created.status_code == 201, created.text
    project = created.json()
    saved = app.post(
        f"/v1/projects/{project['project_id']}/plans",
        json={"expected_revision": project["revision"], "design": _dose(n)},
        headers={**AUTH, "Idempotency-Key": f"{prefix}-plan"},
    )
    assert saved.status_code == 201, saved.text
    plan = saved.json()
    runs = app.get(
        f"/v1/projects/{project['project_id']}/runs",
        params={"status": "pending"},
        headers=AUTH,
    ).json()["runs"]
    return project, plan, runs


def _study_state(app: TestClient, workspace: Path, project_id: str) -> dict:
    current = app.get(f"/v1/projects/{project_id}", headers=AUTH).json()
    pending = app.get(
        f"/v1/projects/{project_id}/runs",
        params={"status": "pending"},
        headers=AUTH,
    ).json()["runs"]
    proposals = app.get(f"/v1/projects/{project_id}/proposals", headers=AUTH).json()["proposals"]
    return {
        "revision": current["revision"],
        "pending": [row["run_id"] for row in pending],
        "proposals": [row["proposal_id"] for row in proposals],
        "stored": _proposals(workspace),
    }


def _engine(result: dict):
    def _run(*args, **kwargs):
        return result

    return _run


def test_occupied_engine_result_is_refused_and_a_free_prediction_is_kept(tmp_path, monkeypatch):
    workspace = tmp_path / "doses"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as app:
        project, plan, runs = _open_plan(app, "Three doses", "Which dose is still untried?", 2, "dose")
        assert len(runs) == 2
        planned = [float(row["settings"]["dose"]) for row in runs]
        actuals = [0.0, 2.0]
        revision = _measure(app, project["project_id"], plan["plan_id"], plan["revision"], runs, actuals, "dose")
        body = {"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}}
        occupied_dose = actuals[1]
        monkeypatch.setattr(
            "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
            _engine(
                {
                    "predictions": [
                        {
                            "candidate": {"dose": occupied_dose},
                            "objectives": [10.0 + occupied_dose],
                            "candidate_feasible": True,
                        }
                    ]
                }
            ),
        )
        before = _study_state(app, workspace, project["project_id"])
        refused = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": "dose-occupied"},
        )
        assert refused.status_code == 422, refused.text
        refused_occupied = refused.json()["detail"]
        assert refused_occupied == {
            "reason": "optimizer returned an occupied setting",
            "settings": [{"dose": occupied_dose}],
        }
        assert _study_state(app, workspace, project["project_id"]) == before
        retried = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json=body,
            headers={**AUTH, "Idempotency-Key": "dose-occupied"},
        )
        assert retried.status_code == 422, retried.text
        assert retried.json()["detail"] == refused_occupied
        assert _study_state(app, workspace, project["project_id"]) == before

        monkeypatch.setattr(
            "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
            _engine({"predictions": [{"candidate": {"dose": 1.0}, "objectives": [11.0], "candidate_feasible": True}]}),
        )
        proposed = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "dose-free"},
        )
        assert proposed.status_code == 201, proposed.text
        proposal = proposed.json()
        assert proposal["candidates"][0]["settings"]["dose"] == 1.0
        assert proposal["candidates"][0]["predicted_objectives"] == [11.0]
        assert proposal["candidates"][0]["pending"] is False
        assert proposal["pending_run_ids"] == []
        replay = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "dose-free"},
        )
        assert replay.status_code == 201, replay.text
        assert replay.json()["proposal_id"] == proposal["proposal_id"]
        assert replay.json()["candidates"][0]["candidate_id"] == proposal["candidates"][0]["candidate_id"]
        partial_observations = app.get(
            f"/v1/projects/{project['project_id']}/observations",
            headers=AUTH,
        ).json()["observations"]
        partial_export = app.post(
            f"/v1/projects/{project['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "dose-export"},
        )
        assert partial_export.status_code == 201, partial_export.text

        full = app.post(
            "/v1/projects",
            json={"title": "Full doses", "decision": "Is any dose left?"},
            headers={**AUTH, "Idempotency-Key": "full-create"},
        )
        assert full.status_code == 201, full.text
        full_project = full.json()
        full_plan = app.post(
            f"/v1/projects/{full_project['project_id']}/plans",
            json={"expected_revision": full_project["revision"], "design": _dose(3)},
            headers={**AUTH, "Idempotency-Key": "full-plan"},
        )
        assert full_plan.status_code == 201, full_plan.text
        full_saved = full_plan.json()
        runs = app.get(
            f"/v1/projects/{full_project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert {float(row["settings"]["dose"]) for row in runs} == set(_GRID)
        revision = full_saved["revision"]
        for index, run in enumerate(runs, start=1):
            recorded = app.post(
                f"/v1/projects/{full_project['project_id']}/observations",
                json={
                    "expected_revision": revision,
                    "plan_id": full_saved["plan_id"],
                    "run_id": run["run_id"],
                    "actual_settings": run["settings"],
                    "measured_name": "assay",
                    "measured_value": float(index),
                    "units": "mol",
                    "measured_at": "2026-12-09T18:30:00+00:00",
                    "source": "lab-book",
                },
                headers={**AUTH, "Idempotency-Key": f"full-obs-{index}"},
            )
            assert recorded.status_code == 201, recorded.text
            revision = recorded.json()["revision"]
        request = {"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}}

        def _state() -> dict:
            current = app.get(f"/v1/projects/{full_project['project_id']}", headers=AUTH).json()
            pending_now = app.get(
                f"/v1/projects/{full_project['project_id']}/runs",
                params={"status": "pending"},
                headers=AUTH,
            ).json()["runs"]
            proposals = app.get(
                f"/v1/projects/{full_project['project_id']}/proposals",
                headers=AUTH,
            ).json()["proposals"]
            return {
                "revision": current["revision"],
                "pending": [row["run_id"] for row in pending_now],
                "proposals": [row["proposal_id"] for row in proposals],
                "stored": _proposals(workspace),
            }

        monkeypatch.setattr(
            "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
            _engine(
                {
                    "predictions": [],
                    "diagnostics": {
                        "physical_occupancy": {
                            "status": "exhausted",
                            "grid_enumerated": True,
                            "feasible_grid": 3,
                            "free_feasible": 0,
                            "occupied": 3,
                            "returned_new": 0,
                        }
                    },
                }
            ),
        )
        before = _state()
        refused = app.post(
            f"/v1/projects/{full_project['project_id']}/proposals",
            json=request,
            headers={**AUTH, "Idempotency-Key": "full-proposal"},
        )
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"] == {
            "reason": "saved region is exhausted",
            "exhaustive": True,
            "available": 0,
            "feasible": 3,
            "occupied": 3,
        }
        assert _state() == before
        retried = app.post(
            f"/v1/projects/{full_project['project_id']}/proposals",
            json=request,
            headers={**AUTH, "Idempotency-Key": "full-proposal"},
        )
        assert retried.status_code == 422, retried.text
        assert retried.json()["detail"] == refused.json()["detail"]
        assert _state() == before
        observations = app.get(
            f"/v1/projects/{full_project['project_id']}/observations",
            headers=AUTH,
        ).json()["observations"]
        exported = app.post(
            f"/v1/projects/{full_project['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "full-export"},
        )
        assert exported.status_code == 201, exported.text
        bundle = exported.json()

    destination = tmp_path / "restored"
    destination.mkdir()
    relative = Path(bundle["bundle_directory"])
    shutil.copytree(workspace / relative, destination / relative)
    _configure(monkeypatch, destination)
    with _app() as app:
        imported = app.post(
            "/v1/imports",
            json={"bundle_directory": bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "full-import"},
        )
        assert imported.status_code == 201, imported.text
        restored = app.get(f"/v1/projects/{full_project['project_id']}", headers=AUTH).json()
        again = app.post(
            f"/v1/projects/{full_project['project_id']}/proposals",
            json={"expected_revision": restored["revision"], "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "full-restored"},
        )
        assert again.status_code == 422, again.text
        assert again.json()["detail"]["exhaustive"] is True
        assert again.json()["detail"]["available"] == 0
        assert (
            app.get(
                f"/v1/projects/{full_project['project_id']}/proposals",
                headers=AUTH,
            ).json()["proposals"]
            == []
        )
        restored_runs = app.get(
            f"/v1/projects/{full_project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert restored_runs == []
        restored_observations = app.get(
            f"/v1/projects/{full_project['project_id']}/observations",
            headers=AUTH,
        ).json()["observations"]
        assert sorted((row["run_id"], row["units"], row["measured_value"]) for row in restored_observations) == sorted(
            (row["run_id"], row["units"], row["measured_value"]) for row in observations
        )
        partial_bundle = partial_export.json()
        partial_relative = Path(partial_bundle["bundle_directory"])
        shutil.copytree(workspace / partial_relative, destination / partial_relative)
        partial_imported = app.post(
            "/v1/imports",
            json={"bundle_directory": partial_bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "dose-import"},
        )
        assert partial_imported.status_code == 201, partial_imported.text
        restored_proposals = app.get(
            f"/v1/projects/{project['project_id']}/proposals",
            headers=AUTH,
        ).json()["proposals"]
        assert restored_proposals[0]["proposal_id"] == proposal["proposal_id"]
        assert restored_proposals[0]["candidates"][0]["candidate_id"] == proposal["candidates"][0]["candidate_id"]
        assert restored_proposals[0]["candidates"][0]["settings"]["dose"] == 1.0
        assert restored_proposals[0]["candidates"][0]["predicted_objectives"] == [11.0]
        restored_partial = app.get(
            f"/v1/projects/{project['project_id']}/observations",
            headers=AUTH,
        ).json()["observations"]
        assert sorted((row["run_id"], row["units"], row["measured_value"]) for row in restored_partial) == sorted(
            (row["run_id"], row["units"], row["measured_value"]) for row in partial_observations
        )
    problem = build_problem(
        design=_dose(2),
        seed=11,
        observations=[
            {"measured_name": "assay", "measured_value": 10.0, "actual_settings": {"dose": 0.0}},
            {"measured_name": "assay", "measured_value": 12.0, "actual_settings": {"dose": 2.0}},
        ],
        pending=[],
        objectives={"assay": {"goal": "maximize"}},
        optimization_config=None,
    )
    print(
        "fresh_ok "
        + json.dumps(
            {
                "planned": planned,
                "measured": actuals,
                "occupied_refusal": refused_occupied,
                "proposal_id": proposal["proposal_id"],
                "candidate_id": proposal["candidates"][0]["candidate_id"],
                "free_dose": 1.0,
                "predicted_objectives": [11.0],
                "exhausted": refused.json()["detail"],
                "dataset": problem.dataset,
            },
            sort_keys=True,
        )
    )


def test_integrated_engine_returns_the_free_dose_and_its_prediction(tmp_path, monkeypatch):
    pytest.importorskip("sator_os_engine.core.optimizer.occupancy")
    workspace = tmp_path / "integrated"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as app:
        project, plan, runs = _open_plan(app, "Integrated doses", "Which dose is free?", 2, "live")
        assert len(runs) == 2
        revision = _measure(app, project["project_id"], plan["plan_id"], plan["revision"], runs, [0.0, 2.0], "live")
        proposed = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "live-free"},
        )
        assert proposed.status_code == 201, proposed.text
        proposal = proposed.json()
        candidate = proposal["candidates"][0]
        assert candidate["settings"]["dose"] == 1.0
        assert len(candidate["predicted_objectives"]) == 1
        assert math.isfinite(candidate["predicted_objectives"][0])
        assert candidate["pending"] is False
        replay = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "live-free"},
        )
        assert replay.json()["proposal_id"] == proposal["proposal_id"]
        assert replay.json()["candidates"][0]["candidate_id"] == candidate["candidate_id"]

        full_project, full_plan, full_runs = _open_plan(app, "Integrated full", "Is the grid full?", 3, "live-full")
        assert {float(row["settings"]["dose"]) for row in full_runs} == set(_GRID)
        full_revision = _measure(
            app,
            full_project["project_id"],
            full_plan["plan_id"],
            full_plan["revision"],
            full_runs,
            [0.0, 1.0, 2.0],
            "live-full",
        )
        before = _study_state(app, workspace, full_project["project_id"])
        refused = app.post(
            f"/v1/projects/{full_project['project_id']}/proposals",
            json={"expected_revision": full_revision, "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "live-full-proposal"},
        )
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"]["reason"] == "saved region is exhausted"
        assert refused.json()["detail"]["exhaustive"] is True
        assert refused.json()["detail"]["available"] == 0
        assert _study_state(app, workspace, full_project["project_id"]) == before
        retried = app.post(
            f"/v1/projects/{full_project['project_id']}/proposals",
            json={"expected_revision": full_revision, "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "live-full-proposal"},
        )
        assert retried.status_code == 422, retried.text
        assert retried.json()["detail"] == refused.json()["detail"]
        assert _study_state(app, workspace, full_project["project_id"]) == before
    print(
        "integrated_ok "
        + json.dumps(
            {
                "dose": candidate["settings"]["dose"],
                "predicted_objectives": candidate["predicted_objectives"],
                "proposal_id": proposal["proposal_id"],
                "candidate_id": candidate["candidate_id"],
                "exhausted": refused.json()["detail"],
            },
            sort_keys=True,
        )
    )


def _member(directory: Path, name: str) -> tuple[dict | list, bytes]:
    path = directory / name
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), raw


def _rewrite(directory: Path, name: str, value: object) -> None:
    encoded = (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    (directory / name).write_bytes(encoded)
    manifest, _raw = _member(directory, "manifest.json")
    for item in manifest["members"]:
        if item["name"] == name:
            item["sha256"] = hashlib.sha256(encoded).hexdigest()
    encoded_manifest = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    (directory / "manifest.json").write_bytes(encoded_manifest)


def test_incomplete_prediction_is_refused_and_an_older_draft_still_reads(tmp_path, monkeypatch):
    workspace = tmp_path / "predictions"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as app:
        project, plan, runs = _open_plan(app, "Predicted dose", "What does the model say?", 2, "pred")
        revision = _measure(app, project["project_id"], plan["plan_id"], plan["revision"], runs, [0.0, 2.0], "pred")
        body = {"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}}
        route = f"/v1/projects/{project['project_id']}/proposals"
        before = _study_state(app, workspace, project["project_id"])
        cases = {
            "missing": ({"candidate": {"dose": 1.0}, "candidate_feasible": True}, None),
            "empty": ({"candidate": {"dose": 1.0}, "objectives": [], "candidate_feasible": True}, 0),
            "length": ({"candidate": {"dose": 1.0}, "objectives": [11.0, 12.0], "candidate_feasible": True}, 2),
            "nan": ({"candidate": {"dose": 1.0}, "objectives": [float("nan")], "candidate_feasible": True}, 1),
            "inf": ({"candidate": {"dose": 1.0}, "objectives": [float("inf")], "candidate_feasible": True}, 1),
            "neginf": ({"candidate": {"dose": 1.0}, "objectives": [float("-inf")], "candidate_feasible": True}, 1),
        }
        details = {}
        for name, (prediction, found) in cases.items():
            monkeypatch.setattr(
                "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
                _engine({"predictions": [prediction]}),
            )
            refused = app.post(route, json=body, headers={**AUTH, "Idempotency-Key": f"pred-{name}"})
            assert refused.status_code == 422, refused.text
            detail = {
                "reason": "optimizer returned an incomplete prediction",
                "settings": {"dose": 1.0},
                "expected": 1,
                "found": found,
                "finite": name == "length",
            }
            assert refused.json()["detail"] == detail
            retried = app.post(route, json=body, headers={**AUTH, "Idempotency-Key": f"pred-{name}"})
            assert retried.status_code == 422, retried.text
            assert retried.json()["detail"] == detail
            assert _study_state(app, workspace, project["project_id"]) == before
            details[name] = detail

        monkeypatch.setattr(
            "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
            _engine({"predictions": [{"candidate": {"dose": 1.0}, "objectives": [11.0], "candidate_feasible": True}]}),
        )
        proposed = app.post(route, json=body, headers={**AUTH, "Idempotency-Key": "pred-free"})
        assert proposed.status_code == 201, proposed.text
        proposal = proposed.json()
        assert proposal["candidates"][0]["settings"]["dose"] == 1.0
        assert proposal["candidates"][0]["predicted_objectives"] == [11.0]
        replay = app.post(route, json=body, headers={**AUTH, "Idempotency-Key": "pred-free"})
        assert replay.json()["proposal_id"] == proposal["proposal_id"]
        assert replay.json()["candidates"][0]["predicted_objectives"] == [11.0]
        exported = app.post(
            f"/v1/projects/{project['project_id']}/exports",
            json={},
            headers={**AUTH, "Idempotency-Key": "pred-export"},
        )
        assert exported.status_code == 201, exported.text
        bundle = exported.json()

    relative = Path(bundle["bundle_directory"])
    kept = tmp_path / "kept"
    blank = tmp_path / "blank"
    kept.mkdir()
    blank.mkdir()
    shutil.copytree(workspace / relative, kept / relative)
    shutil.copytree(workspace / relative, blank / relative)
    rows, _raw = _member(blank / relative, "proposals.json")
    rows[0]["response"]["candidates"][0]["predicted_objectives"] = []
    _rewrite(blank / relative, "proposals.json", rows)

    _configure(monkeypatch, kept)
    with _app() as app:
        imported = app.post(
            "/v1/imports",
            json={"bundle_directory": bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "pred-import"},
        )
        assert imported.status_code == 201, imported.text
        restored = app.get(route, headers=AUTH).json()["proposals"]
        assert restored[0]["proposal_id"] == proposal["proposal_id"]
        assert restored[0]["candidates"][0]["settings"]["dose"] == 1.0
        assert restored[0]["candidates"][0]["predicted_objectives"] == [11.0]

    _configure(monkeypatch, blank)
    with _app() as app:
        imported = app.post(
            "/v1/imports",
            json={"bundle_directory": bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "pred-old"},
        )
        assert imported.status_code == 201, imported.text
        older = app.get(route, headers=AUTH).json()["proposals"]
        assert older[0]["proposal_id"] == proposal["proposal_id"]
        assert older[0]["candidates"][0]["settings"]["dose"] == 1.0
        assert older[0]["candidates"][0]["predicted_objectives"] == []
    print(
        "prediction_ok "
        + json.dumps(
            {
                "proposal_id": proposal["proposal_id"],
                "candidate_id": proposal["candidates"][0]["candidate_id"],
                "dose": 1.0,
                "predicted_objectives": [11.0],
                "older_predicted_objectives": [],
                "refusals": details,
            },
            sort_keys=True,
        )
    )
