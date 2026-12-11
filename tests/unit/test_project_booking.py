"""An explicit booking turns one stored candidate into one pending run."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sqlite3
from pathlib import Path

from sator_os_engine.client import SatorClient

_spec = importlib.util.spec_from_file_location(
    "project_fresh_setting_helpers",
    Path(__file__).with_name("test_project_fresh_setting.py"),
)
assert _spec is not None and _spec.loader is not None
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
AUTH = _helpers.AUTH
_app = _helpers._app
_configure = _helpers._configure
_engine = _helpers._engine
_measure = _helpers._measure
_open_plan = _helpers._open_plan
_study_state = _helpers._study_state
_server_spec = importlib.util.spec_from_file_location(
    "project_proposal_restart",
    Path(__file__).with_name("test_project_proposals.py"),
)
assert _server_spec is not None and _server_spec.loader is not None
_server = importlib.util.module_from_spec(_server_spec)
_server_spec.loader.exec_module(_server)


def _runs(workspace: Path) -> int:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        return int(connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
    finally:
        connection.close()


def _rewrite_proposal(workspace: Path, proposal_id: str, body: dict) -> None:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        connection.execute(
            "UPDATE proposals SET response_json = ? WHERE proposal_id = ?",
            (json.dumps(body), proposal_id),
        )
        connection.commit()
    finally:
        connection.close()


def _stored_proposal(workspace: Path, proposal_id: str) -> dict:
    connection = sqlite3.connect(workspace / "sator.sqlite")
    try:
        raw = connection.execute(
            "SELECT response_json FROM proposals WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()[0]
    finally:
        connection.close()
    return json.loads(raw)


def test_booking_creates_one_pending_run_and_the_observation_survives_import(tmp_path, monkeypatch):
    workspace = tmp_path / "booking"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as app:
        project, plan, runs = _open_plan(app, "Book a dose", "Which dose should run?", 2, "book")
        revision = _measure(app, project["project_id"], plan["plan_id"], plan["revision"], runs, [0.0, 2.0], "book")
        monkeypatch.setattr(
            "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
            _engine({"predictions": [{"candidate": {"dose": 1.0}, "objectives": [11.0], "candidate_feasible": True}]}),
        )
        proposed = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "book-proposal"},
        )
        assert proposed.status_code == 201, proposed.text
        proposal = proposed.json()
        candidate = proposal["candidates"][0]
        assert candidate["pending"] is False
        assert "booked_run_id" not in candidate
        assert (
            app.get(
                f"/v1/projects/{project['project_id']}/runs",
                params={"status": "pending"},
                headers=AUTH,
            ).json()["runs"]
            == []
        )
        revision = proposal["revision"]
        stored = _stored_proposal(workspace, proposal["proposal_id"])
        stored["candidates"].append(
            {
                "candidate_id": "cnd_measured",
                "run_id": "S02",
                "settings": {"dose": 0.0},
                "predicted_objectives": [10.0],
                "started": False,
                "pending": False,
            }
        )
        _rewrite_proposal(workspace, proposal["proposal_id"], stored)
        route = f"/v1/projects/{project['project_id']}/proposals/{proposal['proposal_id']}/bookings"
        before = _study_state(app, workspace, project["project_id"])
        runs_before = _runs(workspace)
        occupied = app.post(
            route,
            json={"expected_revision": revision, "candidate_id": "cnd_measured"},
            headers={**AUTH, "Idempotency-Key": "book-occupied"},
        )
        assert occupied.status_code == 422, occupied.text
        assert occupied.json()["detail"] == {"reason": "saved setting is occupied", "settings": {"dose": 0.0}}
        missing = app.post(
            route,
            json={"expected_revision": revision, "candidate_id": "cnd_missing"},
            headers={**AUTH, "Idempotency-Key": "book-missing"},
        )
        assert missing.status_code == 404, missing.text
        assert missing.json()["detail"] == "candidate not found"
        other = app.post(
            "/v1/projects",
            json={"title": "Other study", "decision": "Leave the first study alone."},
            headers={**AUTH, "Idempotency-Key": "book-other"},
        )
        assert other.status_code == 201, other.text
        foreign = app.post(
            f"/v1/projects/{other.json()['project_id']}/proposals/{proposal['proposal_id']}/bookings",
            json={"expected_revision": other.json()["revision"], "candidate_id": candidate["candidate_id"]},
            headers={**AUTH, "Idempotency-Key": "book-foreign"},
        )
        assert foreign.status_code == 404, foreign.text
        assert foreign.json()["detail"] == "proposal not found"
        assert _study_state(app, workspace, project["project_id"]) == before
        assert _runs(workspace) == runs_before

        booking = {"expected_revision": revision, "candidate_id": candidate["candidate_id"]}
        booked = app.post(route, json=booking, headers={**AUTH, "Idempotency-Key": "book-run"})
        assert booked.status_code == 201, booked.text
        saved = booked.json()
        assert saved["run_id"] not in {row["run_id"] for row in runs}
        assert saved["pending"] is True
        assert saved["settings"] == {"dose": 1.0}
        assert saved["units"] == {"dose": "mol"}
        assert saved["predicted_objectives"] == [11.0]
        assert saved["plan_id"] == plan["plan_id"]
        pending = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert [row["run_id"] for row in pending] == [saved["run_id"]]
        assert pending[0]["settings"] == {"dose": 1.0}
        assert pending[0]["units"] == {"dose": "mol"}
        listed = app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH).json()["proposals"]
        linked = next(row for row in listed[0]["candidates"] if row["candidate_id"] == candidate["candidate_id"])
        assert linked["booked_run_id"] == saved["run_id"]
        assert linked["pending"] is True
        assert linked["predicted_objectives"] == [11.0]
        replay = app.post(route, json=booking, headers={**AUTH, "Idempotency-Key": "book-run"})
        assert replay.status_code == 201, replay.text
        assert replay.json()["run_id"] == saved["run_id"]
        assert replay.json()["revision"] == saved["revision"]
        stale = app.post(
            route,
            json=booking,
            headers={**AUTH, "Idempotency-Key": "book-stale"},
        )
        assert stale.status_code == 409, stale.text
        assert stale.json()["detail"] == {
            "reason": "revision conflict",
            "current_revision": saved["revision"],
            "expected_revision": revision,
        }
        again = app.post(
            route,
            json={"expected_revision": saved["revision"], "candidate_id": candidate["candidate_id"]},
            headers={**AUTH, "Idempotency-Key": "book-again"},
        )
        assert again.status_code == 409, again.text
        assert again.json()["detail"] == {
            "reason": "candidate already booked",
            "candidate_id": candidate["candidate_id"],
            "run_id": saved["run_id"],
        }
        conflict = app.post(
            route,
            json={"expected_revision": saved["revision"], "candidate_id": "cnd_measured"},
            headers={**AUTH, "Idempotency-Key": "book-run"},
        )
        assert conflict.status_code == 409, conflict.text
        assert conflict.json()["detail"]["reason"] == "idempotency conflict"
        assert _runs(workspace) == runs_before + 1
        observed = app.post(
            f"/v1/projects/{project['project_id']}/observations",
            json={
                "expected_revision": saved["revision"],
                "plan_id": plan["plan_id"],
                "run_id": saved["run_id"],
                "actual_settings": {"dose": 1.0},
                "measured_name": "assay",
                "measured_value": 11.0,
                "units": "mol",
                "measured_at": "2026-12-10T00:40:00+00:00",
                "source": "lab-book",
            },
            headers={**AUTH, "Idempotency-Key": "book-observe"},
        )
        assert observed.status_code == 201, observed.text
        assert (
            app.get(
                f"/v1/projects/{project['project_id']}/runs",
                params={"status": "pending"},
                headers=AUTH,
            ).json()["runs"]
            == []
        )
        observations = app.get(
            f"/v1/projects/{project['project_id']}/observations",
            headers=AUTH,
        ).json()["observations"]
        reading = next(row for row in observations if row["run_id"] == saved["run_id"])
        assert reading["measured_value"] == 11.0
        assert reading["units"] == "mol"
        current = app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH).json()["proposals"]
        measured = next(row for row in current[0]["candidates"] if row["candidate_id"] == candidate["candidate_id"])
        assert measured["pending"] is False
        assert measured["booked_run_id"] == saved["run_id"]
        assert measured["predicted_objectives"] == [11.0]
        acknowledged = app.post(route, json=booking, headers={**AUTH, "Idempotency-Key": "book-run"})
        assert acknowledged.status_code == 201, acknowledged.text
        assert acknowledged.json()["run_id"] == saved["run_id"]
        assert acknowledged.json()["revision"] == saved["revision"]
        assert acknowledged.json()["pending"] is True
        assert acknowledged.json()["predicted_objectives"] == [11.0]

    port = _server._port()
    base = f"http://127.0.0.1:{port}"
    log_path = workspace / "server.log"
    proc = _server._start_server(workspace, port, log_path)
    try:
        _server._wait_ready(proc, base, log_path)
        with SatorClient(base, "pilot-key", timeout=30.0) as restarted:
            reread = restarted.list_proposals(project["project_id"])
            pending_again = restarted.pending_runs(project["project_id"])
            replayed = restarted.book_candidate(
                project["project_id"],
                proposal["proposal_id"],
                booking,
                idempotency_key="book-run",
            )
            bundle = restarted.export_study(project["project_id"], idempotency_key="book-export")
    finally:
        _server._stop_server(proc)
    restarted_candidate = next(
        row for row in reread["proposals"][0]["candidates"] if row["candidate_id"] == candidate["candidate_id"]
    )
    assert restarted_candidate["pending"] is False
    assert restarted_candidate["booked_run_id"] == saved["run_id"]
    assert restarted_candidate["predicted_objectives"] == [11.0]
    assert pending_again["runs"] == []
    assert replayed["pending"] is True
    assert replayed["run_id"] == saved["run_id"]
    assert replayed["revision"] == saved["revision"]
    assert replayed["candidate_id"] == candidate["candidate_id"]

    destination = tmp_path / "imported"
    destination.mkdir()
    relative = Path(bundle["bundle_directory"])
    shutil.copytree(workspace / relative, destination / relative)
    _configure(monkeypatch, destination)
    with _app() as app:
        imported = app.post(
            "/v1/imports",
            json={"bundle_directory": bundle["bundle_directory"]},
            headers={**AUTH, "Idempotency-Key": "book-import"},
        )
        assert imported.status_code == 201, imported.text
        restored = app.get(f"/v1/projects/{project['project_id']}/proposals", headers=AUTH).json()["proposals"]
        restored_candidate = next(
            row for row in restored[0]["candidates"] if row["candidate_id"] == candidate["candidate_id"]
        )
        restored_observations = app.get(
            f"/v1/projects/{project['project_id']}/observations",
            headers=AUTH,
        ).json()["observations"]
        restored_reading = next(row for row in restored_observations if row["run_id"] == saved["run_id"])
        assert restored_candidate["booked_run_id"] == saved["run_id"]
        assert restored_candidate["pending"] is False
        assert restored_candidate["predicted_objectives"] == [11.0]
        assert (
            app.get(
                f"/v1/projects/{project['project_id']}/runs",
                params={"status": "pending"},
                headers=AUTH,
            ).json()["runs"]
            == []
        )
        assert restored_reading["run_id"] == restored_candidate["booked_run_id"]
        assert restored_reading["measured_value"] == 11.0
    print(
        "booking_ok "
        + json.dumps(
            {
                "project_id": project["project_id"],
                "plan_id": plan["plan_id"],
                "proposal_id": proposal["proposal_id"],
                "candidate_id": candidate["candidate_id"],
                "run_id": saved["run_id"],
                "revision": saved["revision"],
                "predicted_objectives": [11.0],
                "observation_run_id": reading["run_id"],
                "read_pending": measured["pending"],
                "acknowledgement_pending": acknowledged.json()["pending"],
                "restart_pending": restarted_candidate["pending"],
                "restart_acknowledgement_pending": replayed["pending"],
                "imported_pending": restored_candidate["pending"],
            },
            sort_keys=True,
        )
    )


def test_concurrent_bookings_store_one_run(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    workspace = tmp_path / "race"
    workspace.mkdir()
    _configure(monkeypatch, workspace)
    with _app() as app:
        project, plan, runs = _open_plan(app, "Race a dose", "Book one of two requests.", 2, "race")
        revision = _measure(app, project["project_id"], plan["plan_id"], plan["revision"], runs, [0.0, 2.0], "race")
        monkeypatch.setattr(
            "sator_os_engine.core.optimizer.mobo_engine.run_optimization",
            _engine({"predictions": [{"candidate": {"dose": 1.0}, "objectives": [11.0], "candidate_feasible": True}]}),
        )
        proposed = app.post(
            f"/v1/projects/{project['project_id']}/proposals",
            json={"expected_revision": revision, "objectives": {"assay": {"goal": "maximize"}}},
            headers={**AUTH, "Idempotency-Key": "race-proposal"},
        )
        assert proposed.status_code == 201, proposed.text
        proposal = proposed.json()
        candidate_id = proposal["candidates"][0]["candidate_id"]
        route = f"/v1/projects/{project['project_id']}/proposals/{proposal['proposal_id']}/bookings"
        booking = {"expected_revision": proposal["revision"], "candidate_id": candidate_id}
        runs_before = _runs(workspace)

        def post(key: str) -> tuple[int, dict]:
            response = app.post(route, json=booking, headers={**AUTH, "Idempotency-Key": key})
            return response.status_code, response.json()

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(post, ("race-a", "race-b")))
        codes = sorted(item[0] for item in outcomes)
        assert codes == [201, 409], outcomes
        assert _runs(workspace) == runs_before + 1
        winner = next(body for code, body in outcomes if code == 201)
        pending = app.get(
            f"/v1/projects/{project['project_id']}/runs",
            params={"status": "pending"},
            headers=AUTH,
        ).json()["runs"]
        assert [row["run_id"] for row in pending] == [winner["run_id"]]
        foreign = app.post(
            "/v1/projects",
            json={"title": "Foreign", "decision": "Do not book the first study."},
            headers={**AUTH, "Idempotency-Key": "race-other"},
        )
        assert foreign.status_code == 201, foreign.text
        refused = app.post(
            f"/v1/projects/{foreign.json()['project_id']}/proposals/{proposal['proposal_id']}/bookings",
            json={"expected_revision": foreign.json()["revision"], "candidate_id": candidate_id},
            headers={**AUTH, "Idempotency-Key": "race-foreign"},
        )
        assert refused.status_code == 404, refused.text
        stale = app.post(
            route,
            json=booking,
            headers={**AUTH, "Idempotency-Key": "race-stale"},
        )
        assert stale.status_code == 409, stale.text
        assert stale.json()["detail"]["reason"] == "revision conflict"
        assert _runs(workspace) == runs_before + 1
    print("race_ok " + json.dumps({"run_id": winner["run_id"], "codes": codes}, sort_keys=True))
