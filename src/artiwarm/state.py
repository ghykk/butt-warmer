# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""What has been cached and what failed, kept in SQLite between runs."""

import sqlite3
import time
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol

import aiosqlite
from filelock import FileLock, Timeout
from pydantic import BaseModel, TypeAdapter

from artiwarm.config import Method

DAY: Final = 86400.0
FIRST_RETRY: Final = DAY / 4
LAST_RETRY: Final = 14 * DAY

# The number of the file's format, kept in the file as SQLite's user_version.
# A change that this code could not read raises it.
FORMAT: Final = 1
_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS files (
  key TEXT PRIMARY KEY, project TEXT, version TEXT, filename TEXT, tier TEXT,
  size INTEGER, sha256 TEXT, path TEXT, status TEXT, attempts INTEGER DEFAULT 0,
  first_cached REAL, checked REAL, retry_at REAL, error TEXT,
  by_tool INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS files_status ON files(status);
CREATE TABLE IF NOT EXISTS metadata (filename TEXT PRIMARY KEY, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS facts (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
TOP_PACKAGES_DAYS: Final = 30
# aiosqlite.Connection() has to be told how many rows to fetch at a time for
# a query whose rows are iterated over, which no query here is. This is what
# aiosqlite.connect() says when nobody says otherwise.
_ITER_CHUNK_SIZE: Final = 64
_VERDICTS: Final = TypeAdapter(dict[Method, bool])


class _TopPackages(BaseModel):
    fetched_at: float
    names: tuple[str, ...]


class StateError(Exception):
    """The state file cannot be used."""


class StateLockedError(StateError):
    """Another run is using the same state file."""


class Planned(Protocol):
    """The fields of a planned file that the state records."""

    @property
    def key(self) -> str:
        """The file's identity, the same for every index it is listed in."""
        ...

    @property
    def project(self) -> str:
        """The normalised project name."""
        ...

    @property
    def version(self) -> str:
        """The release the file belongs to."""
        ...

    @property
    def filename(self) -> str:
        """The file name."""
        ...

    @property
    def tier(self) -> str:
        """The tier that asked for the file first."""
        ...

    @property
    def size(self) -> int:
        """The size in bytes, or 0 if the index does not say."""
        ...

    @property
    def sha256(self) -> str:
        """The digest from the index, or an empty string."""
        ...


class Skip(StrEnum):
    """Why a planned file needs no request in this run."""

    CACHED = "cached"
    WAITING = "waiting"


@dataclass(frozen=True, slots=True)
class TierSummary:
    """Totals for one tier."""

    tier: str
    projects: int
    cached: int
    cached_bytes: int
    by_tool: int
    failed: int


@dataclass(frozen=True, slots=True)
class Failure:
    """A file that could not be cached, and when it is tried again."""

    filename: str
    error: str
    attempts: int
    retry_at: float


class State:
    """The record of files, package metadata and what was learned."""

    def __init__(
        self, db: aiosqlite.Connection, clock: Callable[[], float] = time.time
    ) -> None:
        """Use an open database that already has the schema.

        Args:
            db: The database.
            clock: Tells the time in seconds since the epoch; tests replace it.
        """
        self._db = db
        self._now = clock

    async def _row(self, sql: str, *args: object) -> aiosqlite.Row | None:
        async with self._db.execute(sql, args) as cursor:
            return await cursor.fetchone()

    async def _fact(self, name: str) -> str | None:
        row = await self._row("SELECT value FROM facts WHERE name = ?", name)
        return None if row is None else str(row["value"])

    async def _set_fact(self, name: str, value: str) -> None:
        await self._db.execute(
            "INSERT OR REPLACE INTO facts VALUES (?, ?)", (name, value)
        )

    async def method_verdicts(self) -> dict[Method, bool]:
        """Return which fetch methods are known to work, or not to work."""
        text = await self._fact("methods")
        return {} if text is None else _VERDICTS.validate_json(text)

    async def set_method_verdict(self, method: Method, *, works: bool) -> None:
        """Remember whether a fetch method works on this Artifactory."""
        verdicts = {**await self.method_verdicts(), method: works}
        await self._set_fact("methods", _VERDICTS.dump_json(verdicts).decode())

    async def layout(self) -> str | None:
        """Return the path prefix of cached files, if it was found out."""
        return await self._fact("layout")

    async def set_layout(self, layout: str) -> None:
        """Remember the path prefix of cached files."""
        await self._set_fact("layout", layout)

    async def top_packages(
        self, *, even_if_old: bool = False
    ) -> tuple[str, ...] | None:
        """Return the downloaded list of most-downloaded projects.

        Args:
            even_if_old: Return a copy that is due for a refresh too.
        """
        text = await self._fact("top_packages")
        if text is None:
            return None
        stored = _TopPackages.model_validate_json(text)
        fresh = self._now() - stored.fetched_at < TOP_PACKAGES_DAYS * DAY
        return stored.names if fresh or even_if_old else None

    async def set_top_packages(self, names: tuple[str, ...]) -> None:
        """Keep the list of most-downloaded projects for the next runs."""
        stored = _TopPackages(fetched_at=self._now(), names=names)
        await self._set_fact("top_packages", stored.model_dump_json())

    async def get_metadata(self, filename: str) -> str | None:
        """Return what was stored about a distribution file, if anything."""
        sql = "SELECT text FROM metadata WHERE filename = ?"
        row = await self._row(sql, filename)
        return None if row is None else str(row["text"])

    async def set_metadata(self, filename: str, text: str) -> None:
        """Store a text about a distribution file; it never changes upstream."""
        sql = "INSERT OR REPLACE INTO metadata VALUES (?, ?)"
        await self._db.execute(sql, (filename, text))

    async def skip_reason(self, key: str, *, recheck_days: float) -> Skip | None:
        """Say why a file can be left alone for now, if it can.

        Args:
            key: The file's identity.
            recheck_days: How long a cached record is trusted unchecked.
        """
        sql = "SELECT status, checked, retry_at FROM files WHERE key = ?"
        row = await self._row(sql, key)
        if row is None:
            return None
        now = self._now()
        fresh = now - float(row["checked"]) < recheck_days * DAY
        if row["status"] == Skip.CACHED and fresh:
            return Skip.CACHED
        if row["status"] == "failed" and now < float(row["retry_at"] or 0):
            return Skip.WAITING
        return None

    async def record_cached(
        self, item: Planned, *, path: str, size: int, sha256: str, by_tool: bool
    ) -> None:
        """Record that Artifactory holds a file.

        Args:
            item: The planned file.
            path: Where it sits in the cache repository.
            size: Its size there.
            sha256: Its digest there.
            by_tool: Whether this tool made Artifactory fetch it.
        """
        now = self._now()
        sql = """
            INSERT INTO files (key, project, version, filename, tier, size, sha256,
                               path, status, first_cached, checked, by_tool)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'cached', ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
              status = 'cached', size = excluded.size, sha256 = excluded.sha256,
              path = excluded.path, checked = excluded.checked, attempts = 0,
              retry_at = NULL, error = NULL,
              first_cached = COALESCE(first_cached, excluded.first_cached),
              by_tool = MAX(by_tool, excluded.by_tool)
        """
        row = (item.key, item.project, item.version, item.filename, item.tier)
        await self._db.execute(sql, (*row, size, sha256, path, now, now, int(by_tool)))

    async def record_failed(self, item: Planned, error: str) -> None:
        """Record a failure, to be retried after a delay that doubles each time."""
        now = self._now()
        row = await self._row("SELECT attempts FROM files WHERE key = ?", item.key)
        attempts = 1 if row is None else int(row["attempts"]) + 1
        retry_at = now + min(LAST_RETRY, FIRST_RETRY * 2 ** (attempts - 1))
        sql = """
            INSERT INTO files (key, project, version, filename, tier, size, sha256,
                               status, attempts, checked, retry_at, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'failed', ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
              status = 'failed', attempts = excluded.attempts,
              checked = excluded.checked, retry_at = excluded.retry_at,
              error = excluded.error
        """
        row_values = (item.key, item.project, item.version, item.filename, item.tier)
        details = (item.size, item.sha256, attempts, now, retry_at, error)
        await self._db.execute(sql, (*row_values, *details))

    async def summary(self) -> list[TierSummary]:
        """Return totals per tier, in the order the tiers were first seen."""
        sql = """
            SELECT tier, COUNT(DISTINCT project) AS projects,
                   SUM(status = 'cached') AS cached,
                   SUM(CASE WHEN status = 'cached' THEN size ELSE 0 END) AS bytes,
                   SUM(status = 'cached' AND by_tool) AS by_tool,
                   SUM(status = 'failed') AS failed
            FROM files GROUP BY tier ORDER BY MIN(rowid)
        """
        rows = await self._db.execute_fetchall(sql)
        return [
            TierSummary(
                tier=str(row["tier"]),
                projects=int(row["projects"]),
                cached=int(row["cached"]),
                cached_bytes=int(row["bytes"]),
                by_tool=int(row["by_tool"]),
                failed=int(row["failed"]),
            )
            for row in rows
        ]

    async def failures(self, limit: int = 20) -> list[Failure]:
        """Return the most recent failures."""
        sql = """
            SELECT filename, error, attempts, retry_at FROM files
            WHERE status = 'failed' ORDER BY checked DESC LIMIT ?
        """
        rows = await self._db.execute_fetchall(sql, (limit,))
        return [
            Failure(
                filename=str(row["filename"]),
                error=str(row["error"]),
                attempts=int(row["attempts"]),
                retry_at=float(row["retry_at"]),
            )
            for row in rows
        ]


@asynccontextmanager
async def open_state(
    path: Path, *, exclusive: bool = False, clock: Callable[[], float] = time.time
) -> AsyncGenerator[State]:
    """Open the state file, creating it and its folder if needed.

    Args:
        path: The SQLite file.
        exclusive: Refuse to open while another exclusive user has it.
        clock: Tells the time in seconds since the epoch; tests replace it.

    Raises:
        StateLockedError: ``exclusive`` was asked for and somebody else has it.
        StateError: The file cannot be opened, or is not a state file that
            this version of the tool reads.
    """
    with _folder_and_lock(path, exclusive=exclusive):
        db = await _connect(path)
        try:
            yield State(db, clock)
        finally:
            await db.close()


@contextmanager
def _folder_and_lock(path: Path, *, exclusive: bool) -> Generator[None]:
    """Make the folder of the state file and, if asked, keep other runs out."""
    lock = FileLock(path.with_name(f"{path.name}.lock")) if exclusive else None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if lock is not None:
            lock.acquire(blocking=False)
    except Timeout:  # which is an OSError, so it has to come first
        msg = f"another artiwarm run is using {path}"
        raise StateLockedError(msg) from None
    except OSError as error:
        msg = f"cannot use the state file {path}: {error}"
        raise StateError(msg) from None
    try:
        yield
    finally:
        if lock is not None:
            lock.release()


async def _connect(path: Path) -> aiosqlite.Connection:
    """Open the database, ready for use.

    Raises:
        StateError: The file cannot be opened, or is not a state file that
            this version of the tool reads.
    """
    try:
        # Opened here and handed over, in place of aiosqlite.connect(). When
        # aiosqlite cannot open a file it stops its thread without waiting
        # for it, and the thread then reports to the event loop once more,
        # which may be closed by then. Seen with 0.22.1, and known there:
        # https://github.com/omnilib/aiosqlite/issues/394
        # From here on only that thread uses the connection.
        raw = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    except sqlite3.Error as error:
        msg = f"cannot open the state file {path}: {error}"
        raise StateError(msg) from None
    db = await aiosqlite.Connection(lambda: raw, iter_chunk_size=_ITER_CHUNK_SIZE)
    db.row_factory = aiosqlite.Row
    problem = await _prepare(db)
    if problem:
        await db.close()
        msg = f"cannot use the state file {path}: {problem}"
        raise StateError(msg)
    return db


async def _prepare(db: aiosqlite.Connection) -> str:
    """Give the database the tables that it lacks.

    Returns:
        What is wrong with the file, or "" if it is ready for use.
    """
    try:
        async with db.execute("PRAGMA user_version") as cursor:
            row = await cursor.fetchone()
        found = 0 if row is None else int(row[0])
        if found > FORMAT:
            return (
                f"it has format {found}, written by a later artiwarm; "
                f"this one reads up to format {FORMAT}"
            )
        await db.execute("PRAGMA journal_mode = WAL")
        await db.execute("PRAGMA synchronous = NORMAL")
        await db.executescript(_SCHEMA)
        await db.execute(f"PRAGMA user_version = {FORMAT}")
    except sqlite3.Error as error:
        return str(error)
    return ""
