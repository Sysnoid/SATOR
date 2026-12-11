"""The optimize job replaces an occupied dose from the listed grid."""

from __future__ import annotations

import os
import time

from fastapi.testclient import TestClient

from sator_os_engine.api.app import create_app
from sator_os_engine.settings import Settings, get_settings

_PARAMETER = {"name": "dose", "type": "float", "min": 0.0, "max": 4.0, "resolution": 1.0}
_MEASURED = [[1.0], [2.0], [3.0]]


def _payload(*, batch_size: int, pending: list[list[float]] | None = None) -> dict:
    dataset: dict = {"X": _MEASURED, "Y": [[1.0], [0.0], [0.2]], "fresh_setting": True}
    if pending is not None:
        dataset["pending_X"] = pending
    return {
        "dataset": dataset,
        "search_space": {"parameters": [_PARAMETER]},
        "objectives": {"response": {"goal": "max"}},
        "optimization_config": {
            "acquisition": "qlogei",
            "batch_size": batch_size,
            "seed": 5,
            "advanced": {"num_restarts": 1, "raw_samples": 4, "acq_maxiter": 2},
        },
    }


def _result(client: TestClient, body: dict) -> dict:
    submitted = client.post("/v1/optimize", json=body, headers={"x-api-key": "test-key"})
    assert submitted.status_code == 202, submitted.text
    job_id = submitted.json()["job_id"]
    started = time.perf_counter()
    last: dict = {}
    # The spawned worker completed this request in 57.8 s. The previous 24 s
    # poll observed it still RUNNING, with no error.
    for _ in range(600):
        response = client.get(f"/v1/jobs/{job_id}/result", headers={"x-api-key": "test-key"})
        payload = response.json()
        if response.status_code == 200 and "predictions" in payload:
            return payload
        last = payload if isinstance(payload, dict) else {"body": payload}
        if last.get("status") in {"FAILED", "CANCELLED"}:
            break
        time.sleep(0.2)
    elapsed = time.perf_counter() - started
    raise AssertionError(
        f"optimize job {job_id} not complete after {elapsed:.1f}s; "
        f"status={last.get('status')} error={last.get('error')}"
    )


def _doses(result: dict) -> list[float]:
    return [float(row["candidate"]["dose"]) for row in result["predictions"] if not row.get("planned_replicate")]


def test_route_replaces_the_occupied_dose_and_honors_the_accepted_prefix():
    os.environ["SATOR_API_KEY"] = "test-key"
    get_settings.cache_clear()
    with TestClient(create_app(Settings())) as client:
        first = _result(client, _payload(batch_size=2))
        repeated = _result(client, _payload(batch_size=2))
        chosen = _doses(first)
        assert chosen == _doses(repeated) == [0.0, 4.0]
        assert all(row["candidate_feasible"] is True for row in first["predictions"])
        occupancy = first["diagnostics"]["physical_occupancy"]
        assert occupancy["replacement_rank"] == "qlogei"
        assert occupancy["status"] == "alternative"
        assert occupancy["grid_enumerated"] is True
        assert occupancy["feasible_grid"] == 5
        assert occupancy["occupied"] == 3
        assert occupancy["free_feasible"] == 2
        assert occupancy["collisions_removed"] == 2
        assert occupancy["returned_new"] == 2
        held = _result(client, _payload(batch_size=1, pending=[[chosen[0]]]))
    held_occupancy = held["diagnostics"]["physical_occupancy"]
    assert _doses(held) == [chosen[1]]
    assert held["predictions"][0]["candidate_feasible"] is True
    assert held_occupancy["replacement_rank"] == "qlogei"
    assert held_occupancy["status"] == "alternative"
    assert held_occupancy["occupied"] == 4
    assert held_occupancy["free_feasible"] == 1
    assert held_occupancy["returned_new"] == 1
