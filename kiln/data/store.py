"""Persistence: projects, saved screening runs, candidate collections.

SQLite (stdlib) keeps the MVP dependency-free and file-portable.  The schema
is deliberately simple (JSON payload columns) so it can migrate to Postgres
via SQLAlchemy without changing callers.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

from kiln.config import get_settings
from kiln.core.provenance import utcnow
from kiln.screening.engine import ScreeningRun

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, project_id TEXT, title TEXT, application TEXT, objective TEXT,
    n_candidates INTEGER, created TEXT, payload TEXT, FOREIGN KEY(project_id) REFERENCES projects(id));
CREATE TABLE IF NOT EXISTS collections (id TEXT PRIMARY KEY, project_id TEXT, name TEXT, uids TEXT, notes TEXT, created TEXT);
"""


@dataclass
class Project:
    id: str
    name: str
    description: str
    created: str


@dataclass
class RunSummary:
    id: str
    project_id: str | None
    title: str
    application: str
    objective: str
    n_candidates: int
    created: str


class Store:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or get_settings().db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # projects -------------------------------------------------------------
    def create_project(self, name: str, description: str = "") -> Project:
        if not name.strip():
            raise ValueError("Project name is required.")
        p = Project(uuid.uuid4().hex[:8], name.strip(), description.strip(), utcnow())
        with self._conn() as c:
            c.execute("INSERT INTO projects VALUES (?,?,?,?)", (p.id, p.name, p.description, p.created))
        return p

    def projects(self) -> list[Project]:
        with self._conn() as c:
            return [Project(*row) for row in c.execute("SELECT id,name,description,created FROM projects ORDER BY created DESC")]

    def delete_project(self, project_id: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE runs SET project_id = NULL WHERE project_id = ?", (project_id,))
            c.execute("DELETE FROM collections WHERE project_id = ?", (project_id,))
            c.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    # runs -----------------------------------------------------------------
    def save_run(self, run: ScreeningRun, title: str, project_id: str | None = None) -> str:
        payload = json.dumps(run.to_dict(), default=str)
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?)",
                (run.id, project_id, title or run.spec.objective[:80] or run.id, run.spec.application, run.spec.objective, len(run.candidates), run.created, payload),
            )
        return run.id

    def runs(self, project_id: str | None = None) -> list[RunSummary]:
        q = "SELECT id,project_id,title,application,objective,n_candidates,created FROM runs"
        args: tuple = ()
        if project_id:
            q += " WHERE project_id = ?"
            args = (project_id,)
        with self._conn() as c:
            return [RunSummary(*row) for row in c.execute(q + " ORDER BY created DESC", args)]

    def load_run(self, run_id: str) -> ScreeningRun | None:
        with self._conn() as c:
            row = c.execute("SELECT payload FROM runs WHERE id = ?", (run_id,)).fetchone()
        return ScreeningRun.from_dict(json.loads(row[0])) if row else None

    def delete_run(self, run_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    # collections ------------------------------------------------------------
    def save_collection(self, name: str, uids: list[str], project_id: str | None = None, notes: str = "") -> str:
        cid = uuid.uuid4().hex[:8]
        with self._conn() as c:
            c.execute("INSERT INTO collections VALUES (?,?,?,?,?,?)", (cid, project_id, name, json.dumps(uids), notes, utcnow()))
        return cid

    def collections(self, project_id: str | None = None) -> list[dict]:
        q = "SELECT id,project_id,name,uids,notes,created FROM collections"
        args: tuple = ()
        if project_id:
            q += " WHERE project_id = ?"
            args = (project_id,)
        with self._conn() as c:
            return [{"id": r[0], "project_id": r[1], "name": r[2], "uids": json.loads(r[3]), "notes": r[4], "created": r[5]} for r in c.execute(q + " ORDER BY created DESC", args)]
