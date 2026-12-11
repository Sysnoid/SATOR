"""Thirty-day study retention, independent of the in-memory job TTL."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta
from pathlib import Path

from ..core.models.project import measured_instant
from .errors import ProjectError

RETENTION_DAYS = 30


def is_due(expires_at: str | None, now: str) -> bool:
    if expires_at is None:
        return False
    return measured_instant(expires_at) <= measured_instant(now)


def later_expiry(current: str | None, now: str, extension: str | None = None) -> str:
    """The later of the inactivity window, the stored expiry, and an outstanding-run date."""
    chosen = _shift(now, RETENTION_DAYS)
    for option in (current, extension):
        if option and measured_instant(option) > measured_instant(chosen):
            chosen = option
    return chosen


def delete_project_rows(connection, project_id: str) -> None:
    """Remove the study and forget stored acknowledgements from that lifecycle."""
    connection.execute(
        """
        UPDATE idempotency
        SET response_json = '{}', status_code = 409
        WHERE project_id = ?
        """,
        (project_id,),
    )
    connection.execute("DELETE FROM proposals WHERE project_id = ?", (project_id,))
    connection.execute("DELETE FROM forecasts WHERE project_id = ?", (project_id,))
    connection.execute("DELETE FROM observations WHERE project_id = ?", (project_id,))
    connection.execute("DELETE FROM runs WHERE project_id = ?", (project_id,))
    connection.execute("DELETE FROM plans WHERE project_id = ?", (project_id,))
    connection.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))


def managed_dir(workspace: Path, project_id: str) -> Path:
    if not project_id or "/" in project_id or "\\" in project_id or project_id in {".", ".."}:
        raise ProjectError(422, "bundle is incomplete")
    path = (workspace / "projects" / project_id).resolve()
    root = (workspace / "projects").resolve()
    if not path.is_relative_to(root):
        raise ProjectError(422, "bundle is incomplete")
    return path


def ensure_managed_dir(workspace: Path, project_id: str) -> None:
    path = managed_dir(workspace, project_id)
    path.mkdir(parents=True, exist_ok=True)
    marker = path / "study.txt"
    if not marker.exists():
        marker.write_text(project_id + "\n", encoding="utf-8")


def discard_managed_dir(workspace: Path, project_id: str) -> None:
    path = managed_dir(workspace, project_id)
    if path.exists():
        shutil.rmtree(path)


def _shift(stamp: str, days: int) -> str:
    return (datetime.fromisoformat(stamp) + timedelta(days=days)).isoformat()
