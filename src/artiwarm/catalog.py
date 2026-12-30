# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Index pages and dependency metadata, loaded when asked for and kept in memory.

Every page and every metadata record is fetched once, however many resolutions
ask for it at the same moment, and the most recently used ones stay in memory
up to a limit.
"""

import asyncio
import logging
import re
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Final, Generic, TypeVar

import httpx
from packaging.utils import NormalizedName, canonicalize_name

from artiwarm.artifactory import Artifactory, ArtifactoryError
from artiwarm.config import Config
from artiwarm.http import Http, origin
from artiwarm.index import (
    ACCEPT,
    EMPTY,
    UNAVAILABLE,
    DistFile,
    IndexFormatError,
    Releases,
    parse,
)
from artiwarm.metadata import Dependencies, MetadataReader
from artiwarm.resolve import Candidate
from artiwarm.state import State

log = logging.getLogger(__name__)

# How many files the index pages in memory may list in total. The largest
# projects list a few thousand each.
MAX_FILES: Final = 200_000
# How many answers about what a file depends on are kept in memory. One that
# is dropped comes from the state file the next time, without a request. An
# answer that is not stored there, because it is none or rests on an
# assumption, is worked out and counted again.
MAX_RECORDS: Final = 50_000
# How often one kind of problem is reported in full before it is only counted.
_SHOWN: Final = 5
# When this many index pages have failed, were not found or listed no file, and
# none has been served yet, Artifactory may not serve its index at all.
_HOPELESS: Final = 5
# A project that every PyPI index has. Its page tells an Artifactory that does
# not serve its index from one that was asked for projects it does not have.
_PROBE: Final = canonicalize_name("pip")
# After this many requests in a row that did not reach PyPI, it is not asked
# for pages any more.
_PYPI_FAILURES: Final = 3
# A URL up to where its server ends: the scheme, the user with the password,
# the host and the port. httpx takes the same text for these.
_ORIGIN: Final = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^/?#]*")
# A path with a part that is "." or "..". httpx resolves such a part before it
# asks, so the path that is asked for is not the one that the text shows.
_DOT_SEGMENT: Final = re.compile(r"[^?#]*/\.\.?(?:[/?#]|\Z)")
# A key with a part that is "." or "..". The key of a file is the decoded path
# of its link, so such a part can come from a link that hides it as "%2e".
_DOTTED_KEY: Final = re.compile(r"(?:\A|/)\.\.?(?:/|\Z)")
# Slashes that follow each other. A link that is relative to its page is read
# against the address of the page by urljoin, which writes them as one.
_SLASHES: Final = re.compile(r"/{2,}")
# How many servers are remembered in the form in which httpx asks them. A run
# meets a few: the configured one, and those that pages link files on.
_SERVERS: Final = 256

INDEX_UNAVAILABLE: Final = "projects whose index page could not be read"
INDEX_FROM_PYPI: Final = "index pages read from PyPI instead of Artifactory"

# The longest link of a file, and the longest name of a project, that is asked
# for. A key takes up to twelve times as many characters in an address as in a
# link, and httpx raises an error that is no HTTPError for an address of more
# than 65,536.
_LONGEST_ASKED: Final = 4096
K = TypeVar("K")
V = TypeVar("V")
# The scheme, the host and the port of a URL, as the client for Artifactory
# tells one server from another, and the user with the password.
_Server = tuple[tuple[str, bytes, int | None], bytes]


class Memo(Generic[K, V]):
    """Values that are loaded once and kept while recently used.

    Callers that ask for the same key while it is loading share one load. A
    caller that is cancelled does not cancel the load for the others.
    """

    def __init__(self, capacity: int, weigh: Callable[[V], int]) -> None:
        """Start with nothing kept.

        Args:
            capacity: What the kept values may weigh together. The value that
                was loaded last is kept whatever it weighs.
            weigh: Says what one value weighs.
        """
        self._capacity = capacity
        self._weigh = weigh
        self._held = 0
        self._values: OrderedDict[K, V] = OrderedDict()
        self._loading: dict[K, asyncio.Task[V]] = {}

    async def get(self, key: K, load: Callable[[], Awaitable[V]]) -> V:
        """Return the value of a key, loading it unless it is kept or on its way.

        Args:
            key: What the value is kept under.
            load: Loads the value. What it raises reaches every caller that
                waits for this load and is not kept, so the next call loads
                again.
        """
        if key in self._values:
            self._values.move_to_end(key)
            return self._values[key]
        task = self._loading.get(key)
        if task is None:
            task = asyncio.ensure_future(self._load(key, load))
            self._loading[key] = task
            task.add_done_callback(lambda done: self._loaded(key, done))
        return await asyncio.shield(task)

    async def _load(self, key: K, load: Callable[[], Awaitable[V]]) -> V:
        value = await load()
        self._values[key] = value
        self._held += self._weigh(value)
        while self._held > self._capacity and len(self._values) > 1:
            _, dropped = self._values.popitem(last=False)
            self._held -= self._weigh(dropped)
        return value

    def _loaded(self, key: K, task: asyncio.Task[V]) -> None:
        # Only the task can tell that a load is over: one that is cancelled
        # before its first step never runs a line of its own.
        del self._loading[key]
        # Mark a failure as seen even if every caller has gone away.
        if not task.cancelled():
            task.exception()

    async def aclose(self) -> None:
        """Stop the loads that are still running. What is kept stays."""
        tasks = list(self._loading.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@dataclass(frozen=True, slots=True)
class _Answer:
    """What Artifactory answered when it was asked for a project's page.

    Attributes:
        releases: The page, if one came that could be read.
        problem: Why the answer does not show that Artifactory serves its
            index; "" for a page that lists files.
        missing: Whether Artifactory said that it does not have the project.
    """

    releases: Releases | None = None
    problem: str = ""
    missing: bool = False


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
        self._own = _own_links(art.cfg.url)
        self._pypi = pypi
        self._pypi_url = cfg.pypi.url
        self._pypi_failures = 0
        self._pypi_given_up = False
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
        self._pages: Memo[NormalizedName, Releases] = Memo(
            MAX_FILES, lambda releases: releases.count + 1
        )
        # The projects without a page, each with what was answered for it.
        # They are kept apart from the pages, which make room for each other:
        # a project that is asked for again is neither looked up nor counted
        # again.
        self._absent: dict[NormalizedName, Releases] = {}
        self._records: Memo[str, Dependencies | None] = Memo(MAX_RECORDS, lambda _: 1)
        # What Artifactory answers for the page that every index has. It is
        # asked for once, however many failing pages wait for the answer.
        self._probe: Memo[NormalizedName, _Answer] = Memo(1, lambda _: 1)

    async def aclose(self) -> None:
        """Stop the loads that are still running."""
        await self._pages.aclose()
        await self._probe.aclose()
        await self._records.aclose()

    async def releases(self, project: NormalizedName) -> Releases:
        """Return a project's releases, every file with its address on Artifactory.

        Whichever page the files were read from and whatever it links, the
        address of each starts with the configured URL of Artifactory and a
        slash. A page can link a file on any server, and nothing that is
        planned or asked for may follow such a link: the files are fetched
        through the repository, and the client for Artifactory has the
        credentials. A file whose key leads out of the files of a repository
        is left out, because its address on Artifactory would be that of
        something else on the same server.

        Returns:
            The releases. There are none for a project that Artifactory does
            not have, and for one whose page no source could deliver the
            answer is ``UNAVAILABLE``, which is as empty and means that the
            project may well have files.

        Raises:
            ArtifactoryError: Artifactory rejected the credentials, or serves
                no index page at all.
        """
        return await self._pages.get(project, lambda: self._load_page(project))

    async def dependencies(self, candidate: Candidate) -> Dependencies | None:
        """Return what a candidate's file depends on, or None if unknown."""

        async def load() -> Dependencies | None:
            async with self._slots:
                return await self._reader.read(candidate.file, candidate.release)

        return await self._records.get(candidate.file.filename, load)

    async def _load_page(self, project: NormalizedName) -> Releases:
        if (absent := self._absent.get(project)) is not None:
            return absent
        async with self._slots:
            answer = await self._ask(project)
            if answer.releases:
                self._served = True
                return answer.releases
            await self._refuse(project, answer.problem)
            if answer.releases is not None:
                return answer.releases  # the page came, and it lists no file
            if answer.missing:
                # Artifactory does not have the project, so it cannot serve
                # the project's files either, whatever PyPI lists.
                self._count(INDEX_UNAVAILABLE, f"{project}: not in Artifactory")
                self._absent[project] = EMPTY
                return EMPTY
            # Artifactory has trouble with this page. PyPI lists the same files.
            if (releases := await self._page_from_pypi(project)) is not None:
                self._count(INDEX_FROM_PYPI, f"{project}: {answer.problem}")
                return releases
            self._count(INDEX_UNAVAILABLE, f"{project}: {answer.problem}")
            self._absent[project] = UNAVAILABLE
            return UNAVAILABLE

    async def _ask(self, project: NormalizedName) -> _Answer:
        """Ask Artifactory for a project's page.

        Raises:
            ArtifactoryError: Artifactory rejected the credentials.
        """
        if len(project) > _LONGEST_ASKED:
            # A package may require whatever it likes. No index has a project
            # with such a name.
            return _Answer(problem="a name too long to ask for", missing=True)
        try:
            response = await self._art.get_index(project)
        except httpx.HTTPError as error:
            return _Answer(problem=type(error).__name__)
        if response.status_code != httpx.codes.OK:
            return _Answer(
                problem=f"Artifactory answered HTTP {response.status_code}",
                missing=response.status_code == httpx.codes.NOT_FOUND,
            )
        try:
            releases = await asyncio.to_thread(
                self._read_from_artifactory, response, project
            )
        except IndexFormatError as error:
            return _Answer(problem=str(error))
        # A proxy's sign-in page is answered with 200 as well, and lists nothing.
        return _Answer(releases, "" if releases else "a page that lists no file")

    async def _refuse(self, project: NormalizedName, problem: str) -> None:
        """Count a page that Artifactory did not serve; give up if it serves none.

        Failures alone do not tell: the first pages that are answered may all
        be of projects that Artifactory does not have. So before giving up,
        Artifactory is asked for a page that every index has. That request
        runs in the place of the failed one, which holds its slot meanwhile.

        Raises:
            ArtifactoryError: Artifactory serves no index page at all, or
                rejected the credentials.
        """
        self._refused += 1
        if self._served or self._refused < _HOPELESS:
            return
        probe = await self._probe.get(_PROBE, lambda: self._ask(_PROBE))
        self._served = self._served or bool(probe.releases)
        if not self._served:
            msg = (
                f"Artifactory does not serve its index: {self._refused} project "
                f"pages failed and none was served, the last with: {problem} "
                f"({self._art.index_url(project)}). The page of {_PROBE}, which "
                f"every index has, failed as well: {probe.problem}. "
                "Not found for every project usually means that the "
                "account may read the repository but not make it fetch "
                "from PyPI, which takes the Deploy/Cache permission."
            )
            raise ArtifactoryError(msg)

    async def _page_from_pypi(self, project: NormalizedName) -> Releases | None:
        """Read a project's page from PyPI, as if Artifactory had served it."""
        if self._pypi is None or self._pypi_given_up:
            return None
        url = f"{self._pypi_url}/{project}/"
        try:
            response = await self._pypi.request(
                "GET", url, headers={"Accept": ACCEPT}, retries=1
            )
        except httpx.HTTPError:
            self._pypi_failed()
            return None
        self._pypi_failures = 0
        if response.status_code != httpx.codes.OK:
            return None
        try:
            return await asyncio.to_thread(self._read_from_pypi, response, project)
        except IndexFormatError:
            return None

    def _read_from_artifactory(
        self, response: httpx.Response, project: NormalizedName
    ) -> Releases:
        """Read a page that Artifactory served, its files addressed under its URL.

        A link under the configured URL is kept, written as the configuration
        writes that URL, with what the page offers beside it. Every other
        link, such as one to the host that the repository fetches from, gives
        way to the address at which the repository serves the file. A large
        page has tens of thousands of files, so this is work for a thread, the
        same one that parses the page.

        Raises:
            IndexFormatError: The page is in no format this tool reads.
        """
        return _addressed(_read(response, project), self._as_linked, project)

    def _read_from_pypi(
        self, response: httpx.Response, project: NormalizedName
    ) -> Releases:
        """Read a page from PyPI, its files addressed where Artifactory serves them.

        That holds for every file, wherever its link leads: the page is not
        the repository's, so no link on it says where the repository serves a
        file. Addressing the files of a large page takes about as long as
        parsing it, so this is work for a thread as well.

        Raises:
            IndexFormatError: The page is in no format this tool reads.
        """
        return _addressed(_read(response, project), self._through_repository, project)

    def _as_linked(self, file: DistFile) -> DistFile:
        """Address a file of Artifactory's page by its link, or through the repository.

        The link is taken when it is under the configured URL, and is then
        written as the configuration writes that URL. Any other link is not
        asked for: the file gets the address at which the repository serves
        the file of its key.
        """
        url = self._own(file.url)
        if url is None:
            return self._through_repository(file)
        return file if url == file.url else replace(file, url=url)

    def _through_repository(self, file: DistFile) -> DistFile:
        """Address a file where the repository serves the file of that key.

        The page that listed the file did not offer a metadata file at that
        address, whatever it offers beside its own link. The digest that it
        gives for the metadata file stays, because it is the digest of the
        same file wherever that is served.
        """
        return replace(file, url=self._art.file_url(file.key), has_metadata=False)

    def _pypi_failed(self) -> None:
        self._pypi_failures += 1
        if self._pypi_failures >= _PYPI_FAILURES and not self._pypi_given_up:
            # A flag of its own: an answer that was under way when the count
            # was reached sets the count back, and must not bring PyPI back.
            self._pypi_given_up = True
            log.warning(
                "PyPI cannot be reached from here. For the rest of this run "
                "index pages are read from Artifactory only."
            )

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


def _read(response: httpx.Response, project: NormalizedName) -> Releases:
    """Parse the page of a project that a response carries.

    This is work for a thread: the largest pages take a tenth of a second.

    Raises:
        IndexFormatError: The page is in no format this tool reads.
    """
    return parse(
        response.text,
        response.headers.get("Content-Type", ""),
        str(response.url),
        project,
    )


def _addressed(
    releases: Releases, address: Callable[[DistFile], DistFile], project: NormalizedName
) -> Releases:
    """Return the same releases with every file addressed by a function.

    A file is left out when its key is empty or has a part that is "." or
    "..", and a release with it when it has no other file. The repository
    serves a file at the address of its key and answers for its key whether
    it holds the file. httpx resolves such a part, so the request would be
    for another path of the server than the one of the repository's files. A
    file with a link of more than ``_LONGEST_ASKED`` characters is left out as
    well, because no request for it may be possible.
    """
    kept = {
        version: tuple(address(file) for file in found if _keyed(file))
        for version, found in releases.files.items()
    }
    files = {version: found for version, found in kept.items() if found}
    count = sum(map(len, files.values()))
    if count == releases.count:
        return Releases(files, releases.versions, count)
    log.warning(
        "%s: left out %d of %d files, whose links are too long or lead out of "
        "the files of a repository.",
        project,
        releases.count - count,
        releases.count,
    )
    versions = tuple(version for version in releases.versions if version in files)
    return Releases(files, versions, count)


def _keyed(file: DistFile) -> bool:
    """Whether the link of a file names a file among those of a repository."""
    if len(file.url) > _LONGEST_ASKED:
        return False
    key = file.key
    return bool(key) and _DOTTED_KEY.search(key) is None


def _own_links(configured: str) -> Callable[[str], str | None]:
    """Return what tells the links of the configured Artifactory from all others.

    The returned function takes the address of a file as a page gives it.
    For one that Artifactory serves under the configured URL it returns that
    address, which then starts with the configured URL and a slash. For every
    other address it returns None.

    A link that starts that way already is returned as it is, which costs two
    looks at its text, unless a dot follows a slash somewhere in it. Any other
    link is one of Artifactory's own when it meets three conditions. httpx
    sends it to the configured server: the same scheme, the same host
    whatever the case of its letters, the same port, where no port and the
    default port of the scheme are the same, and the same user and password,
    which is none unless the configured URL has them. Its path starts with
    the path of the configured URL and a slash, where that path is written
    as httpx writes it, or with slashes that follow each other as one. Every
    link that is relative to its page comes in the second writing, because
    it is read against the address of the page in a way that leaves out
    what is empty between two slashes: under ``https://host//artifactory``
    it reads ``https://host/artifactory/...``. Taken for another place, it
    would give way to the address of its key and lose the metadata file
    that the page offers beside it. And no part of its path is "." or "..",
    which httpx would resolve, so that it would ask for another path than
    the link shows. Of such a link the function returns the configured URL
    as it was configured, followed by what follows the configured path in
    the link, the query included, exactly as the page gave it. httpx asks
    for that address as it would for the link, except that slashes of the
    configured path which the link writes as one are asked for as they were
    configured, as they were for the page itself.

    Args:
        configured: The URL of Artifactory as it was configured: a scheme, a
            server and a path, without a slash at its end. If httpx refuses
            it, no page can be asked for, and only a link that starts with
            it counts as its own.
    """
    prefix = f"{configured}/"
    server, target = _asked(configured) or (None, "")
    under = target.rstrip("/") + "/"
    # No path starts with both writings where they differ.
    starts = tuple(dict.fromkeys((under, _SLASHES.sub("/", under))))

    def own(url: str) -> str | None:
        if url.startswith(prefix) and "/." not in url:
            return url
        head = _ORIGIN.match(url)
        if head is None:
            return None
        asked = _asked(head.group())
        rest = url[head.end() :]
        if asked is None or asked[0] != server or _DOT_SEGMENT.match(rest):
            return None
        for start in starts:
            if rest.startswith(start):
                return prefix + rest[len(start) :]
        return None

    return own


@lru_cache(maxsize=_SERVERS)
def _asked(url: str) -> tuple[_Server, str] | None:
    """Return the server that httpx asks for a URL, and what it asks for there.

    Returns:
        First the server: the scheme, the host and the port as the client for
        Artifactory compares them before it sends its credentials (in lower
        case where the case says nothing, a host in another alphabet in its
        encoded form, the default port of the scheme where the URL has
        none), and the user with the password. Then the path and the query
        as httpx sends them, which is a slash for a URL without a path. None
        for a URL that httpx refuses.
    """
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return None
    server = (origin(parsed), parsed.userinfo)
    return server, parsed.raw_path.decode("ascii")
