"""Local, project-scoped work journal for the Termux AI agent."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class WorkJournal:
    """Persist task outcomes and safe tool-call summaries outside project trees."""

    def __init__(self, path: Optional[str] = None) -> None:
        configured = path or os.environ.get("TERMUX_AGENT_JOURNAL")
        if configured:
            self.path = Path(configured).expanduser()
        else:
            state_home = Path(
                os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))
            ).expanduser()
            self.path = state_home / "termux-mcp" / "work-journal.sqlite3"

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(str(self.path.parent), 0o700)
        except OSError:
            pass
        connection = sqlite3.connect(str(self.path), timeout=15)
        try:
            connection.row_factory = sqlite3.Row
            # Make the lock wait explicit on Android/Termux, where multiple
            # tmx processes may initialize or read the journal concurrently.
            connection.execute("PRAGMA busy_timeout = 15000")
            connection.execute("PRAGMA foreign_keys = ON")
            # Existing journals need no schema write lock. Only acquire the
            # writer lock when one or more schema objects are missing; this
            # keeps report/read connections from contending with active writers.
            schema_objects = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type IN ('table', 'index')"
                ).fetchall()
            }
            required_objects = {
                "sessions",
                "tasks",
                "idx_tasks_project_started",
            }
            if not required_objects.issubset(schema_objects):
                # Serialize first-time or incomplete schema initialization.
                # IF NOT EXISTS remains safe if another process initialized it
                # after our schema_objects snapshot.
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        project_root TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        ended_at TEXT
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tasks (
                        id TEXT PRIMARY KEY,
                        session_id TEXT,
                        project_root TEXT NOT NULL,
                        task TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        status TEXT NOT NULL,
                        output TEXT,
                        error TEXT,
                        tool_trace_json TEXT NOT NULL DEFAULT '[]',
                        FOREIGN KEY(session_id) REFERENCES sessions(id)
                    )
                    """
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_tasks_project_started "
                    "ON tasks(project_root, started_at DESC)"
                )
                connection.commit()
            try:
                os.chmod(str(self.path), 0o600)
            except OSError:
                pass
            return connection
        except Exception:
            connection.close()
            raise

    @contextmanager
    def _connection(self):
        """Provide transaction semantics and always close the SQLite handle."""
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def start_session(self, project_root: str) -> str:
        session_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO sessions(id, project_root, started_at) VALUES (?, ?, ?)",
                (session_id, os.path.realpath(project_root), _utc_now()),
            )
        return session_id

    def finish_session(self, session_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
                (_utc_now(), session_id),
            )

    def start_task(self, session_id: str, project_root: str, task: str) -> str:
        task_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO tasks(
                    id, session_id, project_root, task, started_at, status
                ) VALUES (?, ?, ?, ?, ?, 'running')
                """,
                (
                    task_id,
                    session_id,
                    os.path.realpath(project_root),
                    task[:8000],
                    _utc_now(),
                ),
            )
        return task_id

    def finish_task(
        self,
        task_id: str,
        *,
        status: str,
        output: Optional[str] = None,
        error: Optional[str] = None,
        trace: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if status not in ("success", "failed", "interrupted"):
            raise ValueError("Invalid task status.")
        # Store tool names and outcomes only. Tool arguments/results can contain
        # private project data or credentials and are deliberately not journaled.
        safe_trace = []
        for item in trace or []:
            if not isinstance(item, dict):
                continue
            safe_trace.append(
                {
                    "name": str(item.get("name", "unknown"))[:120],
                    "success": bool(item.get("success", False)),
                    "error": str(item.get("error", ""))[:500] if item.get("error") else None,
                }
            )
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE tasks
                SET finished_at = ?, status = ?, output = ?, error = ?,
                    tool_trace_json = ?
                WHERE id = ?
                """,
                (
                    _utc_now(),
                    status,
                    output[:20000] if output else None,
                    error[:4000] if error else None,
                    json.dumps(safe_trace, ensure_ascii=False),
                    task_id,
                ),
            )

    def recent_tasks(self, project_root: str, limit: int = 20) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT task, started_at, finished_at, status, output, error,
                       tool_trace_json
                FROM tasks
                WHERE project_root = ?
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (os.path.realpath(project_root), limit),
            ).fetchall()
        return [
            {
                "task": row["task"],
                "started_at": row["started_at"],
                "finished_at": row["finished_at"],
                "status": row["status"],
                "output": row["output"],
                "error": row["error"],
                "tool_trace": json.loads(row["tool_trace_json"] or "[]"),
            }
            for row in rows
        ]
