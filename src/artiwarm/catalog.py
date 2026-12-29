# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Index pages and dependency metadata, loaded when asked for and kept in memory.

Every page and every metadata record is fetched once, however many resolutions
ask for it at the same moment, and the most recently used ones stay in memory
up to a limit.
"""

import asyncio
import logging
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable
from typing import Final, Generic, TypeVar

import httpx
from packaging.utils import NormalizedName

from artiwarm.artifactory import Artifactory, ArtifactoryError
from artiwarm.config import Config
from artiwarm.http import Http
from artiwarm.index import ACCEPT, EMPTY, IndexFormatError, Releases, parse
from artiwarm.metadata import Dependencies, MetadataReader
from artiwarm.resolve import Candidate
from artiwarm.state import State

log = logging.getLogger(__name__)

# How many files the index pages in memory may list in total. The largest
# projects list a few thousand each.
MAX_FILES: Final = 200_000
# How many metadata records are kept in memory. All of them are in the state file.
MAX_RECORDS: Final = 50_000
# How often one kind of problem is reported in full before it is only counted.
_SHOWN: Final = 5
# When this many index pages have failed or were not found and none has been
# served yet, Artifactory is taken not to serve the index at all.
_HOPELESS: Final = 5

INDEX_UNAVAILABLE: Final = "projects whose index page could not be read"
INDEX_FROM_PYPI: Final = "index pages read from PyPI instead of Artifactory"

K = TypeVar("K")
V = TypeVar("V")


class _Memo(Generic[K, V]):
    """Values that are loaded once and kept while recently used.

    Callers that ask for the same key while it is loading share one load. A
    caller that is cancelled does not cancel the load for the others.
    """

    def __init__(self, capacity: int, weigh: Callable[[V], int]) -> None:
        self._capacity = capacity
        self._weigh = weigh
        self._held = 0
        self._values: OrderedDict[K, V] = OrderedDict()
        self._loading: dict[K, asyncio.Task[V]] = {}

    async def get(self, key: K, load: Callable[[], Awaitable[V]]) -> V:
        if key in self._values:
            self._values.move_to_end(key)
            return self._values[key]
        task = self._loading.get(key)
        if task is None:
            task = asyncio.ensure_future(self._load(key, load))
            self._loading[key] = task
            # Mark a failure as seen even if every caller has gone away.
            task.add_done_callback(lambda done: done.cancelled() or done.exception())
        return await asyncio.shield(task)

    async def _load(self, key: K, load: Callable[[], Awaitable[V]]) -> V:
        try:
            value = await load()
        finally:
            del self._loading[key]
        self._values[key] = value
        self._held += self._weigh(value)
        while self._held > self._capacity and len(self._values) > 1:
            _, dropped = self._values.popitem(last=False)
            self._held -= self._weigh(dropped)
        return value

    async def aclose(self) -> None:
        tasks = list(self._loading.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class Catalog:
    """What Artifactory, and PyPI where allowed, know about projects and files."""

    def __init__(  # noqa: PLR0913 -- one argument per collaborator
        self,
        cfg: Config,
        art: Artifactory,
        state: State,
        pypi: Http | None,
        *,
        read_files: bool,
        stats: Counter[str],
    ) -> None:
        """Set up the sources.

        Args:
            cfg: The configuration; its lookup limit bounds concurrent requests.
            art: The Artifactory repository that is being warmed.
            state: Where dependency metadata is kept between runs.
            pypi: A client for direct access to PyPI, if that is allowed.
            read_files: Whether files may be read through Artifactory to learn
                their dependencies, which makes Artifactory cache them.
            stats: Counts of what went differently from the plain case.
        """
        self._art = art
        self._pypi = pypi
        self._pypi_url = cfg.pypi.url
        self._stats = stats
        self._slots = asyncio.Semaphore(cfg.limits.lookups)
        self._served = False
        self._refused = 0
        self._reader = MetadataReader(
            art,
            state,
            pypi,
            pypi_files_url=cfg.pypi.files_url,
            read_files=read_files,
            stats=stats,
        )
        self._pages: _Memo[NormalizedName, Releases] = _Memo(
            MAX_FILES, lambda releases: releases.count + 1
        )
        self._records: _Memo[str, Dependencies | None] = _Memo(MAX_RECORDS, lambda _: 1)

    async def aclose(self) -> None:
        """Stop the loads that are still running."""
        await self._pages.aclose()
        await self._records.aclose()

    async def releases(self, project: NormalizedName) -> Releases:
        """Return a project's releases; none at all if its page cannot be had.

        Raises:
            ArtifactoryError: Artifactory rejected the credentials, or failed
                on every index page that was asked for so far.
        """
        return await self._pages.get(project, lambda: self._load_page(project))

    async def dependencies(self, candidate: Candidate) -> Dependencies | None:
        """Return what a candidate's file depends on, or None if unknown."""

        async def load() -> Dependencies | None:
            async with self._slots:
                return await self._reader.read(candidate.file, candidate.release)

        return await self._records.get(candidate.file.filename, load)

    async def _load_page(self, project: NormalizedName) -> Releases:
        async with self._slots:
            missing = False
            try:
                response = await self._art.get_index(project)
            except httpx.HTTPError as error:
                problem = type(error).__name__
            else:
                missing = response.status_code == httpx.codes.NOT_FOUND
                problem = f"Artifactory answered HTTP {response.status_code}"
                if response.status_code == httpx.codes.OK:
                    try:
                        releases = await _parsed(response, project)
                    except IndexFormatError as error:
                        problem = str(error)
                    else:
                        self._served = True
                        return releases
            self._refused += 1
            if not self._served and self._refused >= _HOPELESS:
                msg = (
                    f"Artifactory does not serve its index: the first "
                    f"{self._refused} project pages all failed, the last with: "
                    f"{problem} ({self._art.index_url(project)}). "
                    "Not found for every project usually means that the "
                    "account may read the repository but not make it fetch "
                    "from PyPI, which takes the Deploy/Cache permission."
                )
                raise ArtifactoryError(msg)
            if missing:
                # Artifactory does not have the project, so it cannot serve
                # the project's files either, whatever PyPI lists.
                self._count(INDEX_UNAVAILABLE, f"{project}: not in Artifactory")
                return EMPTY
            # Artifactory has trouble with this page. PyPI lists the same files.
            if (releases := await self._page_from_pypi(project)) is not None:
                self._count(INDEX_FROM_PYPI, f"{project}: {problem}")
                return releases
            self._count(INDEX_UNAVAILABLE, f"{project}: {problem}")
            return EMPTY

    async def _page_from_pypi(self, project: NormalizedName) -> Releases | None:
        if self._pypi is None:
            return None
        url = f"{self._pypi_url}/{project}/"
        try:
            response = await self._pypi.request(
                "GET", url, headers={"Accept": ACCEPT}, retries=1
            )
            if response.status_code == httpx.codes.OK:
                return await _parsed(response, project)
        except (httpx.HTTPError, IndexFormatError):
            pass
        return None

    def _count(self, what: str, detail: str) -> None:
        note(self._stats, what, detail)


def note(stats: Counter[str], what: str, detail: str) -> None:
    """Count something that went differently from the plain case.

    The first few of a kind are logged in full; after that they are only
    counted, and the totals are shown at the end of the run.
    """
    stats[what] += 1
    level = logging.WARNING if stats[what] <= _SHOWN else logging.DEBUG
    log.log(level, "%s: %s", what, detail)


async def _parsed(response: httpx.Response, project: NormalizedName) -> Releases:
    """Parse a page off the event loop; the largest take a tenth of a second."""
    return await asyncio.to_thread(
        parse,
        response.text,
        response.headers.get("Content-Type", ""),
        str(response.url),
        project,
    )
