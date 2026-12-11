"""A declared step stays distinct down to 1e-9, and a short search is not a proof."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from sator_os_engine.settings import Settings, get_settings

AUTH = {"x-api-key": "pilot-key"}
_FINE = (0.0, 1e-9, 2e-9, 3e-9)


def _dose(low: float, high: float, *, n: int = 4) -> dict:
    return {
        "intent": "space_filling",
        "n": n,
        "seed": 11,
        "measure": "assay",
        "outcome_unit": "mol",
        "search_space": {
            "parameters": [
                {
                    "name": "dose",
                    "type": "float",
                    "min": low,
                    "max": high,
                    "resolution": 1e-9,
                    "unit": "mol",
                }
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


def _plans(workspace: Path) -> int:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        return int(connection.execute("SELECT COUNT(*) FROM plans").fetchone()[0])
    finally:
        connection.close()


def _values(candidates: list[dict]) -> list[float]:
    return sorted(float(row["dose"]) for row in candidates)


def test_fine_grid_identity_and_capacity_reports(tmp_path, monkeypatch):
    workspace = tmp_path / "grid"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as app:
        first = app.post("/v1/design", json=_dose(0.0, 3e-9), headers=AUTH)
        second = app.post("/v1/design", json=_dose(0.0, 3e-9), headers=AUTH)
        assert first.status_code == 200, first.text
        assert second.json() == first.json()
        assert _values(first.json()["candidates"]) == sorted(_FINE)
        assert [row[0] for row in first.json()["X"]] == [row["dose"] for row in first.json()["candidates"]]

        origin = app.post("/v1/design", json=_dose(1e-9, 4e-9), headers=AUTH)
        assert origin.status_code == 200, origin.text
        assert _values(origin.json()["candidates"]) == sorted((1e-9, 2e-9, 3e-9, 4e-9))

        upper = app.post("/v1/design", json=_dose(0.0, 3.5e-9), headers=AUTH)
        assert upper.status_code == 200, upper.text
        assert _values(upper.json()["candidates"]) == sorted(_FINE)
        past = app.post("/v1/design", json=_dose(0.0, 3.5e-9, n=5), headers=AUTH)
        assert past.status_code == 422, past.text
        assert past.json()["detail"] == {
            "reason": "cannot provide 5 distinct legal runs",
            "requested": 5,
            "available": 4,
            "exhaustive": True,
        }

        created = app.post(
            "/v1/projects",
            json={"title": "Fine dose", "decision": "Which 1e-9 step should the first batch run?"},
            headers={**AUTH, "Idempotency-Key": "grid-create"},
        )
        assert created.status_code == 201, created.text
        project = created.json()
        saved = app.post(
            f"/v1/projects/{project['project_id']}/plans",
            json={"expected_revision": project["revision"], "design": _dose(0.0, 3e-9)},
            headers={**AUTH, "Idempotency-Key": "grid-plan"},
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
        assert [row["settings"]["dose"] for row in pending] == [row["dose"] for row in first.json()["candidates"]]
        revision = plan["revision"]

        shortage = app.post("/v1/design", json=_dose(0.0, 2e-9), headers=AUTH)
        assert shortage.status_code == 422, shortage.text
        blocked = app.post(
            f"/v1/projects/{project['project_id']}/plans",
            json={"expected_revision": revision, "design": _dose(0.0, 2e-9)},
            headers={**AUTH, "Idempotency-Key": "grid-short"},
        )
        assert blocked.status_code == 422, blocked.text
        assert (
            blocked.json()["detail"]
            == shortage.json()["detail"]
            == {
                "reason": "cannot provide 4 distinct legal runs",
                "requested": 4,
                "available": 3,
                "exhaustive": True,
            }
        )
        assert _plans(workspace) == 1
        assert app.get(f"/v1/projects/{project['project_id']}", headers=AUTH).json()["revision"] == revision

        search_body = {
            "intent": "space_filling",
            "n": 4,
            "seed": 11,
            "search_space": {
                "parameters": [
                    {"name": "a", "type": "float", "min": 0.0, "max": 0.1},
                    {"name": "b", "type": "float", "min": 0.0, "max": 0.1},
                ]
            },
            "sum_constraints": [{"indices": [0, 1], "target_sum": 1.0}],
        }
        search = app.post("/v1/design", json=search_body, headers=AUTH)
        assert search.status_code == 422, search.text
        missed = app.post(
            f"/v1/projects/{project['project_id']}/plans",
            json={"expected_revision": revision, "design": search_body},
            headers={**AUTH, "Idempotency-Key": "grid-search"},
        )
        assert missed.status_code == 422, missed.text
        assert missed.json()["detail"] == search.json()["detail"]
        assert "available" not in search.json()["detail"]
        assert _plans(workspace) == 1
        assert app.get(f"/v1/projects/{project['project_id']}", headers=AUTH).json()["revision"] == revision
        print(
            "grid_ok "
            + json.dumps(
                {
                    "project_id": project["project_id"],
                    "plan_id": plan["plan_id"],
                    "candidates": first.json()["candidates"],
                    "shortage": shortage.json(),
                    "search": search.json(),
                },
                sort_keys=True,
            )
        )
