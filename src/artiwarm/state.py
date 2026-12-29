"""What has been cached, what failed, and what the probe learned (SQLite)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

DAY = 86400.0
_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
  key TEXT PRIMARY KEY, project TEXT, version TEXT, filename TEXT, tier TEXT,
  size INTEGER, sha256 TEXT, path TEXT, status TEXT, attempts INTEGER DEFAULT 0,
  first_cached REAL, checked REAL, retry_at REAL, error TEXT, by_tool INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS files_status ON files(status, first_cached);
CREATE TABLE IF NOT EXISTS requires (
  project TEXT, version TEXT, requires TEXT, PRIMARY KEY (project, version)
);
CREATE TABLE IF NOT EXISTS facts (name TEXT PRIMARY KEY, value TEXT);
"""


class Locked(Exception):
    pass


class State:
    def __init__(self, path: Path | str, exclusive: bool = False) -> None:
        self._lockfile = None
        if exclusive:
            self._acquire(f"{path}.lock")
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._mutex = threading.Lock()
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    def _acquire(self, path: str) -> None:
        try:
            import fcntl
        except ImportError:
            return  # Windows: the scheduler has to prevent overlapping runs
        self._lockfile = open(path, "w")
        try:
            fcntl.flock(self._lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lockfile.close()
            raise Locked("another artiwarm run is using this state file") from None

    def close(self) -> None:
        self._db.close()
        if self._lockfile:
            self._lockfile.close()

    def _run(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._mutex:
            return self._db.execute(sql, args).fetchall()

    # -- facts --------------------------------------------------------------
    def fact(self, name: str):
        rows = self._run("SELECT value FROM facts WHERE name=?", (name,))
        return json.loads(rows[0]["value"]) if rows else None

    def set_fact(self, name: str, value) -> None:
        self._run("INSERT OR REPLACE INTO facts VALUES (?,?)", (name, json.dumps(value)))

    # -- dependency metadata (immutable once published) -----------------------
    def requires(self, project: str, version: str) -> list[str] | None:
        rows = self._run("SELECT requires FROM requires WHERE project=? AND version=?", (project, version))
        return json.loads(rows[0]["requires"]) if rows else None

    def set_requires(self, project: str, version: str, requires: list[str]) -> None:
        self._run("INSERT OR REPLACE INTO requires VALUES (?,?,?)", (project, version, json.dumps(requires)))

    # -- files ----------------------------------------------------------------
    def skip_reason(self, key: str, recheck_days: float) -> str | None:
        rows = self._run("SELECT status, checked, retry_at FROM files WHERE key=?", (key,))
        if not rows:
            return None
        row, now = rows[0], time.time()
        if row["status"] == "cached" and now - row["checked"] < recheck_days * DAY:
            return "cached"
        if row["status"] == "failed" and now < (row["retry_at"] or 0):
            return "waiting"
        return None

    def record_cached(self, item, path: str, size: int, sha256: str, by_tool: bool) -> None:
        now = time.time()
        self._run(
            """INSERT INTO files (key,project,version,filename,tier,size,sha256,path,status,first_cached,checked,by_tool)
               VALUES (?,?,?,?,?,?,?,?,'cached',?,?,?)
               ON CONFLICT(key) DO UPDATE SET status='cached', size=excluded.size, sha256=excluded.sha256,
                 path=excluded.path, checked=excluded.checked, attempts=0, retry_at=NULL, error=NULL,
                 first_cached=CASE WHEN excluded.by_tool OR first_cached IS NULL
                                   THEN excluded.first_cached ELSE first_cached END,
                 by_tool=MAX(by_tool, excluded.by_tool)""",
            (item.key, item.project, item.version, item.filename, item.tier, size, sha256, path, now, now, int(by_tool)),
        )

    def record_failed(self, item, error: str) -> None:
        """Remember a failure. It is retried after 6 h, then 12 h, doubling up to 14 days."""
        now = time.time()
        rows = self._run("SELECT attempts FROM files WHERE key=?", (item.key,))
        attempts = (rows[0]["attempts"] if rows else 0) + 1
        delay = min(14 * DAY, 0.25 * DAY * 2 ** (attempts - 1))
        self._run(
            """INSERT INTO files (key,project,version,filename,tier,size,sha256,status,attempts,checked,retry_at,error)
               VALUES (?,?,?,?,?,?,?,'failed',?,?,?,?)
               ON CONFLICT(key) DO UPDATE SET status='failed', attempts=excluded.attempts,
                 checked=excluded.checked, retry_at=excluded.retry_at, error=excluded.error""",
            (item.key, item.project, item.version, item.filename, item.tier, item.size, item.sha256,
             attempts, now, now + delay, error),
        )

    def summary(self) -> list[sqlite3.Row]:
        return self._run(
            """SELECT tier, SUM(status='cached') AS cached, SUM(CASE WHEN status='cached' THEN size ELSE 0 END) AS bytes,
                      SUM(status='failed') AS failed, COUNT(DISTINCT project) AS projects
               FROM files GROUP BY tier ORDER BY MIN(rowid)"""
        )

    def failures(self, limit: int = 20) -> list[sqlite3.Row]:
        return self._run(
            "SELECT filename, error, attempts, retry_at FROM files WHERE status='failed' ORDER BY checked DESC LIMIT ?",
            (limit,),
        )

    def cached_since(self, since: float) -> list[sqlite3.Row]:
        return self._run(
            """SELECT project, version, filename, path, size, sha256, first_cached FROM files
               WHERE status='cached' AND first_cached >= ? ORDER BY first_cached, key""", (since,),
        )
