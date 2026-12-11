"""SQLite workspace for one deployment's studies."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from ..core.models.project import measured_instant
from .errors import ProjectError

SCHEMA_VERSION = 8
_V1_TABLES = frozenset({"schema_meta", "projects", "plans", "runs", "idempotency"})
_CORE_TABLES = _V1_TABLES | {"observations"}
_REQUIRED_TABLES = _CORE_TABLES | {"forecasts", "proposals"}
_OWNED_INDEXES = frozenset(
    {
        "projects_owner",
        "plans_project_order",
        "observations_project_order",
        "forecasts_project_order",
        "proposals_project_order",
    }
)
_DROP_ORDER = ("proposals", "forecasts", "observations", "runs", "plans", "idempotency", "projects", "schema_meta")

_FORECASTS_TABLE = """
    CREATE TABLE forecasts (
        forecast_id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        plan_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        commit_seq INTEGER NOT NULL,
        frozen_at TEXT NOT NULL,
        digest TEXT NOT NULL,
        booked_settings_json TEXT NOT NULL,
        context_json TEXT NOT NULL,
        content_json TEXT NOT NULL,
        outcome_measure TEXT,
        outcome_unit TEXT,
        sealed_json TEXT,
        UNIQUE (project_id, plan_id, run_id),
        FOREIGN KEY (project_id, plan_id, run_id) REFERENCES runs (project_id, plan_id, run_id)
    )
    """

_STATEMENTS = (
    """
    CREATE TABLE schema_meta (
        version INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE projects (
        project_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        title TEXT NOT NULL,
        decision TEXT NOT NULL,
        revision INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        expires_at TEXT,
        lifecycle_id TEXT
    )
    """,
    "CREATE INDEX projects_owner ON projects (owner_id, updated_at, project_id)",
    """
    CREATE TABLE plans (
        plan_id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        status TEXT NOT NULL,
        software_version TEXT NOT NULL,
        seed INTEGER,
        design_json TEXT NOT NULL,
        plan_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        created_revision INTEGER NOT NULL,
        FOREIGN KEY (project_id) REFERENCES projects (project_id)
    )
    """,
    "CREATE INDEX plans_project_order ON plans (project_id, created_revision, plan_id)",
    """
    CREATE TABLE runs (
        project_id TEXT NOT NULL,
        plan_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        run_order INTEGER NOT NULL,
        role TEXT NOT NULL,
        replicate_group TEXT NOT NULL,
        replicate_index INTEGER NOT NULL,
        replicate_count INTEGER NOT NULL,
        settings_json TEXT NOT NULL,
        units_json TEXT NOT NULL,
        coded_json TEXT NOT NULL,
        measure TEXT,
        outcome_unit TEXT,
        bookable INTEGER NOT NULL,
        schedule_json TEXT,
        PRIMARY KEY (project_id, plan_id, run_id),
        FOREIGN KEY (plan_id) REFERENCES plans (plan_id)
    )
    """,
    """
    CREATE TABLE idempotency (
        owner_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        response_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        project_id TEXT,
        lifecycle_id TEXT,
        PRIMARY KEY (owner_id, idempotency_key)
    )
    """,
    """
    CREATE TABLE observations (
        observation_id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        plan_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        measured_name TEXT NOT NULL,
        measured_value REAL NOT NULL,
        units TEXT NOT NULL,
        measured_at TEXT NOT NULL,
        source TEXT NOT NULL,
        actual_settings_json TEXT NOT NULL,
        planned_settings_json TEXT NOT NULL,
        created_revision INTEGER NOT NULL,
        supplemental_json TEXT,
        missing_settings_json TEXT,
        recorded_at TEXT,
        FOREIGN KEY (project_id, plan_id, run_id) REFERENCES runs (project_id, plan_id, run_id)
    )
    """,
    "CREATE INDEX observations_project_order ON observations (project_id, measured_at, observation_id)",
    _FORECASTS_TABLE,
    "CREATE INDEX forecasts_project_order ON forecasts (project_id, commit_seq, forecast_id)",
    """
    CREATE TABLE proposals (
        proposal_id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        plan_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        commit_seq INTEGER NOT NULL,
        proposed_at TEXT NOT NULL,
        response_json TEXT NOT NULL,
        FOREIGN KEY (project_id) REFERENCES projects (project_id)
    )
    """,
    "CREATE INDEX proposals_project_order ON proposals (project_id, commit_seq, proposal_id)",
    "INSERT INTO schema_meta (version) VALUES (8)",
)


class Immediate:
    """One write transaction. Call ``cancel`` to roll back a read-only replay."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self._commit = True

    def __enter__(self) -> Immediate:
        self.connection.execute("BEGIN IMMEDIATE")
        return self

    def cancel(self) -> None:
        self._commit = False

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if exc_type is not None or not self._commit:
            self.connection.execute("ROLLBACK")
        else:
            self.connection.execute("COMMIT")
        return False


def open_workspace(workspace: Path) -> sqlite3.Connection:
    if workspace.exists() and not workspace.is_dir():
        raise ProjectError(503, "project workspace is unavailable")
    if not workspace.exists():
        if not workspace.parent.exists():
            raise ProjectError(503, "project workspace is unavailable")
        try:
            workspace.mkdir()
        except FileExistsError:
            if not workspace.is_dir():
                raise ProjectError(503, "project workspace is unavailable") from None
        except OSError as exc:
            raise ProjectError(503, "project workspace is unavailable") from exc
    database = workspace / "sator.sqlite"
    deadline = time.monotonic() + 5.0
    while True:
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(database, isolation_level=None, timeout=5.0)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout = 5000")
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            _ensure_schema(connection)
        except sqlite3.OperationalError as exc:
            if connection is not None:
                connection.close()
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
            continue
        except Exception:
            if connection is not None:
                connection.close()
            raise
        else:
            return connection


@contextmanager
def workspace_connection(workspace: Path) -> Iterator[sqlite3.Connection]:
    connection = open_workspace(workspace)
    try:
        yield connection
    finally:
        connection.close()


@contextmanager
def read_snapshot(workspace: Path) -> Iterator[sqlite3.Connection]:
    """One SQLite snapshot for every statement in the read."""
    with workspace_connection(workspace) as connection:
        connection.execute("BEGIN")
        try:
            yield connection
        finally:
            with suppress(sqlite3.Error):
                connection.execute("ROLLBACK")


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.execute("BEGIN IMMEDIATE")
    try:
        if _is_current(connection):
            connection.execute("COMMIT")
            return
        version = _schema_version(connection)
        names = _table_names(connection)
        if version == 1 and names >= _V1_TABLES and "observations" not in names:
            _migrate_v1(connection)
            _migrate_v2(connection)
            _migrate_v3(connection)
            _migrate_v4(connection)
            connection.execute("COMMIT")
            return
        if (
            version == 2
            and names >= _V1_TABLES
            and "observations" not in names
            and "created_revision" in _column_names(connection, "plans")
        ):
            _migrate_v2(connection)
            _migrate_v3(connection)
            _migrate_v4(connection)
            connection.execute("COMMIT")
            return
        if (
            version == 3
            and names >= _CORE_TABLES
            and "planned_settings_json" in _column_names(connection, "observations")
            and "schedule_json" not in _column_names(connection, "runs")
        ):
            _migrate_v3(connection)
            _migrate_v4(connection)
            connection.execute("COMMIT")
            return
        if (
            version == 4
            and names >= _CORE_TABLES
            and "schedule_json" in _column_names(connection, "runs")
            and "lifecycle_id" not in _column_names(connection, "projects")
        ):
            _migrate_v4(connection)
            connection.execute("COMMIT")
            return
        if version == 5 and names >= _CORE_TABLES and "lifecycle_id" in _column_names(connection, "projects"):
            _migrate_v5(connection)
            connection.execute("COMMIT")
            return
        if version == 6 and "forecasts" in names:
            _migrate_v6(connection)
            connection.execute("COMMIT")
            return
        if version == 7 and "forecasts" in names and "sealed_json" in _column_names(connection, "forecasts"):
            _migrate_v7(connection)
            connection.execute("COMMIT")
            return
        if version is None and _is_recognized_empty(connection, names):
            for table in _DROP_ORDER:
                connection.execute(f"DROP TABLE IF EXISTS {table}")
            for statement in _STATEMENTS:
                connection.execute(statement)
            connection.execute("COMMIT")
            return
        connection.execute("ROLLBACK")
        raise ProjectError(503, "unsupported project schema")
    except ProjectError:
        raise
    except Exception:
        with suppress(sqlite3.Error):
            connection.execute("ROLLBACK")
        raise


def _is_current(connection: sqlite3.Connection) -> bool:
    if _schema_version(connection) != SCHEMA_VERSION:
        return False
    if not _table_names(connection) >= _REQUIRED_TABLES:
        return False
    if "created_revision" not in _column_names(connection, "plans"):
        return False
    if "planned_settings_json" not in _column_names(connection, "observations"):
        return False
    if "schedule_json" not in _column_names(connection, "runs"):
        return False
    if "lifecycle_id" not in _column_names(connection, "projects"):
        return False
    if "lifecycle_id" not in _column_names(connection, "idempotency"):
        return False
    if "forecasts" not in _table_names(connection):
        return False
    if "sealed_json" not in _column_names(connection, "forecasts"):
        return False
    if "proposals" not in _table_names(connection):
        return False
    observation_columns = _column_names(connection, "observations")
    return "recorded_at" in observation_columns and "supplemental_json" in observation_columns


def _migrate_v1(connection: sqlite3.Connection) -> None:
    if "created_revision" not in _column_names(connection, "plans"):
        connection.execute("ALTER TABLE plans ADD COLUMN created_revision INTEGER")
        connection.execute(
            """
            UPDATE plans
            SET created_revision = (
                SELECT COUNT(*) FROM plans AS older
                WHERE older.project_id = plans.project_id AND older.rowid <= plans.rowid
            )
            """
        )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS plans_project_order ON plans (project_id, created_revision, plan_id)"
    )
    connection.execute("UPDATE schema_meta SET version = 2")


def _migrate_v2(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE observations (
            observation_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            measured_name TEXT NOT NULL,
            measured_value REAL NOT NULL,
            units TEXT NOT NULL,
            measured_at TEXT NOT NULL,
            source TEXT NOT NULL,
            actual_settings_json TEXT NOT NULL,
            planned_settings_json TEXT NOT NULL,
            created_revision INTEGER NOT NULL,
            FOREIGN KEY (project_id, plan_id, run_id) REFERENCES runs (project_id, plan_id, run_id)
        )
        """
    )
    connection.execute(
        "CREATE INDEX observations_project_order ON observations (project_id, measured_at, observation_id)"
    )
    connection.execute("UPDATE schema_meta SET version = 3")


def _migrate_v3(connection: sqlite3.Connection) -> None:
    if "schedule_json" not in _column_names(connection, "runs"):
        connection.execute("ALTER TABLE runs ADD COLUMN schedule_json TEXT")
    connection.execute("UPDATE schema_meta SET version = 4")


def _migrate_v4(connection: sqlite3.Connection) -> None:
    """Add a lifecycle id and keep a v4 acknowledgement only when stored rows still prove it."""
    if "lifecycle_id" not in _column_names(connection, "projects"):
        connection.execute("ALTER TABLE projects ADD COLUMN lifecycle_id TEXT")
    connection.execute(
        """
        UPDATE projects
        SET lifecycle_id = 'lc_' || project_id
        WHERE lifecycle_id IS NULL
        """
    )
    if "project_id" not in _column_names(connection, "idempotency"):
        connection.execute("ALTER TABLE idempotency ADD COLUMN project_id TEXT")
    if "lifecycle_id" not in _column_names(connection, "idempotency"):
        connection.execute("ALTER TABLE idempotency ADD COLUMN lifecycle_id TEXT")
    connection.execute(
        """
        UPDATE idempotency
        SET project_id = json_extract(response_json, '$.project_id')
        WHERE project_id IS NULL
        """
    )
    present = {str(row["project_id"]) for row in connection.execute("SELECT project_id FROM projects")}
    revisions = {
        str(row["project_id"]): int(row["revision"])
        for row in connection.execute("SELECT project_id, revision FROM projects")
    }
    deadlines = {
        str(row["project_id"]): row["expires_at"]
        for row in connection.execute("SELECT project_id, expires_at FROM projects")
    }
    stored_plans = {
        (str(row["project_id"]), str(row["plan_id"]))
        for row in connection.execute("SELECT project_id, plan_id FROM plans")
    }
    stored_observations = {
        (str(row["project_id"]), str(row["observation_id"]))
        for row in connection.execute("SELECT project_id, observation_id FROM observations")
    }
    stored_counts = {
        str(row["project_id"]): (int(row["plans"]), int(row["runs"]), int(row["observations"]))
        for row in connection.execute(
            """
            SELECT project_id,
                   (SELECT COUNT(*) FROM plans WHERE plans.project_id = projects.project_id) AS plans,
                   (SELECT COUNT(*) FROM runs WHERE runs.project_id = projects.project_id) AS runs,
                   (SELECT COUNT(*) FROM observations
                    WHERE observations.project_id = projects.project_id) AS observations
            FROM projects
            """
        )
    }
    bindings = connection.execute(
        """
        SELECT owner_id, idempotency_key, project_id, lifecycle_id, response_json
        FROM idempotency
        """
    ).fetchall()
    cited: dict[str, set[str]] = {}
    for row in bindings:
        if row["lifecycle_id"] or not row["project_id"]:
            continue
        body = _json_object(row["response_json"])
        observation_id = body.get("observation_id")
        if observation_id:
            cited.setdefault(str(row["project_id"]), set()).add(str(observation_id))
    ambiguous = {
        project_id
        for project_id, observation_ids in cited.items()
        if project_id not in present
        or any((project_id, observation_id) not in stored_observations for observation_id in observation_ids)
    }
    for row in bindings:
        if row["lifecycle_id"]:
            continue
        project_id = None if row["project_id"] is None else str(row["project_id"])
        if (
            project_id is None
            or project_id not in present
            or project_id in ambiguous
            or not _ack_matches_stored(
                _json_object(row["response_json"]),
                project_id,
                revisions,
                deadlines,
                stored_plans,
                stored_observations,
                stored_counts,
            )
        ):
            connection.execute(
                """
                UPDATE idempotency
                SET response_json = '{}', status_code = 409
                WHERE owner_id = ? AND idempotency_key = ?
                """,
                (row["owner_id"], row["idempotency_key"]),
            )
            continue
        connection.execute(
            """
            UPDATE idempotency
            SET lifecycle_id = (SELECT lifecycle_id FROM projects WHERE project_id = ?)
            WHERE owner_id = ? AND idempotency_key = ?
            """,
            (project_id, row["owner_id"], row["idempotency_key"]),
        )
    _migrate_v5(connection)


def _migrate_v5(connection: sqlite3.Connection) -> None:
    """Add forecast rows and the observation evidence columns. Version 5 workspaces keep their rows."""
    columns = _column_names(connection, "observations")
    if "supplemental_json" not in columns:
        connection.execute("ALTER TABLE observations ADD COLUMN supplemental_json TEXT")
    if "missing_settings_json" not in columns:
        connection.execute("ALTER TABLE observations ADD COLUMN missing_settings_json TEXT")
    if "recorded_at" not in columns:
        connection.execute("ALTER TABLE observations ADD COLUMN recorded_at TEXT")
    if "forecasts" not in _table_names(connection):
        connection.execute(_FORECASTS_TABLE)
        connection.execute("CREATE INDEX forecasts_project_order ON forecasts (project_id, commit_seq, forecast_id)")
    _migrate_v6(connection)


def _migrate_v6(connection: sqlite3.Connection) -> None:
    """Keep a version-6 forecast digest, and add the sealed payload for new freezes."""
    if "sealed_json" not in _column_names(connection, "forecasts"):
        connection.execute("ALTER TABLE forecasts ADD COLUMN sealed_json TEXT")
    _migrate_v7(connection)


def _migrate_v7(connection: sqlite3.Connection) -> None:
    """Store optimizer proposals without adding them to the bookable run sheet."""
    if "proposals" not in _table_names(connection):
        connection.execute(
            """
            CREATE TABLE proposals (
                proposal_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                plan_id TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                commit_seq INTEGER NOT NULL,
                proposed_at TEXT NOT NULL,
                response_json TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects (project_id)
            )
            """
        )
        connection.execute("CREATE INDEX proposals_project_order ON proposals (project_id, commit_seq, proposal_id)")
    connection.execute("UPDATE schema_meta SET version = 8")


def _ack_matches_stored(
    body: dict,
    project_id: str,
    revisions: dict[str, int],
    deadlines: dict[str, str | None],
    plans: set[tuple[str, str]],
    observations: set[tuple[str, str]],
    counts: dict[str, tuple[int, int, int]],
) -> bool:
    """True when this acknowledgement names only rows still stored for the project."""
    plan_id = body.get("plan_id")
    if plan_id is not None and (project_id, str(plan_id)) not in plans:
        return False
    observation_id = body.get("observation_id")
    if observation_id is not None and (project_id, str(observation_id)) not in observations:
        return False
    revision = body.get("revision")
    if isinstance(revision, int) and not isinstance(revision, bool) and revision > revisions[project_id]:
        return False
    promised = body.get("expires_at")
    if isinstance(promised, str) and not _deadline_kept(promised, deadlines.get(project_id)):
        return False
    stored_plans, stored_runs, stored_observations = counts[project_id]
    return all(
        _count_within(body.get(name), stored)
        for name, stored in (
            ("plan_count", stored_plans),
            ("run_count", stored_runs),
            ("observation_count", stored_observations),
        )
    )


def _deadline_kept(promised: str, stored: str | None) -> bool:
    """An expiry promise is kept when the stored deadline is at least that instant."""
    if stored is None:
        return False
    try:
        return measured_instant(promised) <= measured_instant(stored)
    except ValueError:
        return False


def _count_within(claimed: object, stored: int) -> bool:
    return not isinstance(claimed, int) or isinstance(claimed, bool) or claimed <= stored


def _json_object(text: str) -> dict:
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if isinstance(body, dict):
        return body
    return {}


def _is_recognized_empty(connection: sqlite3.Connection, names: set[str]) -> bool:
    """A new file, or this service's own schema creation stopped before any row existed."""
    if not names <= _REQUIRED_TABLES:
        return False
    objects = connection.execute("SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
    for row in objects:
        kind = str(row["type"])
        name = str(row["name"])
        if kind == "table" and name in _REQUIRED_TABLES:
            continue
        if kind == "index" and name in _OWNED_INDEXES:
            continue
        return False
    for name in names:
        count = connection.execute(f'SELECT COUNT(*) AS n FROM "{name}"').fetchone()
        if int(count["n"]) != 0:
            return False
    return True


def _schema_version(connection: sqlite3.Connection) -> int | None:
    if "schema_meta" not in _table_names(connection):
        return None
    if "version" not in _column_names(connection, "schema_meta"):
        return None
    row = connection.execute("SELECT version FROM schema_meta").fetchone()
    if row is None or row["version"] is None:
        return None
    return int(row["version"])


def _table_names(connection: sqlite3.Connection) -> set[str]:
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")
    return {str(row["name"]) for row in rows}


def _column_names(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})")}
