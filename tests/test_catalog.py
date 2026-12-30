# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of the catalog: pages and dependency metadata, loaded once and kept."""

import asyncio
import gc
import html
import logging
import threading
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Generator
from dataclasses import replace
from pathlib import Path
from typing import Final

import httpx
import pytest
from packaging.requirements import Requirement
from packaging.utils import NormalizedName, canonicalize_name
from packaging.version import Version
from typing_extensions import override

from artiwarm.artifactory import Artifactory, ArtifactoryError
from artiwarm.catalog import INDEX_FROM_PYPI, INDEX_UNAVAILABLE, Catalog, Memo, note
from artiwarm.http import Credentials, Http, new_client
from artiwarm.index import ACCEPT, EMPTY, UNAVAILABLE, DistFile, Releases, parse
from artiwarm.metadata import FROM_SIBLING, READ_THROUGH_ARTIFACTORY, UNREADABLE
from artiwarm.resolve import Candidate
from artiwarm.state import State
from tests.fake_artifactory import HOST, REPO, URL
from tests.fake_pypi import (
    ARTIFACTORY_FILES,
    FILES_HOST,
    JSON_TYPE,
    PYPI_HOST,
    PYPI_SIMPLE,
    FakePyPI,
    Hosted,
    core_metadata,
    make_config,
)

DEMO: Final = canonicalize_name("demo")
OTHER: Final = canonicalize_name("other")
PAGES: Final = f"{URL}/api/pypi/{REPO}/simple/"
# Where the repository serves the file of a key, which follows.
FILES: Final = f"{URL}/api/pypi/{REPO}/packages/packages/"
# A file name for a page that a test writes by hand.
NAME: Final = "demo-1.0-py3-none-any.whl"
# The ways in which Artifactory does not give a page, and what the log calls each
# for the project whose name stands in the braces.
TROUBLES: Final = {
    "HTTP 404": "Artifactory answered HTTP 404",
    "HTTP 500": "Artifactory answered HTTP 500",
    "a garbled page": "unreadable index page for {}",
    "no connection": "ConnectError",
}
# Those that leave PyPI as a place to read the page from.
PASSING: Final = ["HTTP 500", "a garbled page", "no connection"]
# What a proxy in front of Artifactory answers, with status 200, to whoever has
# not signed in.
SIGN_IN: Final = "<html><body><form action='/login'>Sign in</form></body></html>"
# Where a page of Artifactory links a file as it comes: relative to the page.
RELATIVE: Final = "../../packages/packages/"
# What the client for Artifactory sends with every request in these tests,
# whichever host the request is for.
CREDENTIALS: Final = "Bearer secret"


async def no_sleep(_: float) -> None:
    """Return at once."""


async def settle() -> None:
    """Let every task run until it waits for an answer that the test holds back."""
    for _ in range(20):
        await asyncio.sleep(0)


class Signing(Credentials):
    """Credentials that go out with every request, whichever server it is for.

    The real ones go to the configured server alone. These mark every request
    that the client for Artifactory makes, so that a test can tell that none
    of them is for another server.
    """

    def __init__(self) -> None:
        """Take the credentials of these tests."""
        super().__init__(URL, CREDENTIALS)

    @override
    def auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response]:
        """Put the header on the request, wherever it goes."""
        request.headers["Authorization"] = CREDENTIALS
        yield request


class Linking(FakePyPI):
    """A fake PyPI whose Artifactory links each file where a test says.

    Attributes:
        link: Says where the pages of Artifactory link a file. Without it
            they link it where Artifactory serves it, relative to the page.
        pypi_link: Says where the pages of PyPI link a file. Without it they
            link it where PyPI serves it.
    """

    link: Callable[[Hosted], str] | None = None
    pypi_link: Callable[[Hosted], str] | None = None

    @override
    def _link(self, file: Hosted) -> str:
        written = super()._link(file)
        if self.link is None:
            return written
        return written.replace(f"{RELATIVE}{file.key}", html.escape(self.link(file)))

    @override
    def _entry(self, file: Hosted, url: str, sidecars: bool) -> dict[str, object]:
        if self.link is not None and url == f"{RELATIVE}{file.key}":
            return super()._entry(file, self.link(file), sidecars)
        if self.pypi_link is not None and url == file.pypi_url:
            return super()._entry(file, self.pypi_link(file), sidecars)
        return super()._entry(file, url, sidecars)


class Door:
    """The way to a fake server, which a test can shut and watch.

    Attributes:
        inside: What answers the requests that get through. A test may put
            another server there.
        waiting: How many requests have arrived and are not answered yet.
        most: The largest number that this ever was.
    """

    def __init__(self, inside: httpx.AsyncBaseTransport) -> None:
        self.inside = inside
        self._open = asyncio.Event()
        self._open.set()
        self._held = ""
        self._arrival = asyncio.Event()
        self.waiting = 0
        self.most = 0

    def shut(self, part: str = "") -> None:
        """Hold up, from now on, every request whose URL contains a text."""
        self._held = part
        self._open.clear()

    def open(self) -> None:
        """Let the requests through, those held up included."""
        self._open.set()

    async def crowd(self, size: int) -> None:
        """Wait until so many requests have arrived at the shut door."""
        async with asyncio.timeout(10):
            while self.waiting < size:
                self._arrival.clear()
                await self._arrival.wait()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.waiting += 1
        self.most = max(self.most, self.waiting)
        self._arrival.set()
        try:
            if self._held in str(request.url):
                await self._open.wait()
            return await self.inside.handle_async_request(request)
        finally:
            self.waiting -= 1


class Catalogs:
    """Makes catalogs for the fake Artifactory, and closes them after the test.

    Attributes:
        stats: What all of them count into.
    """

    def __init__(self, art: Artifactory, state: State, folder: Path) -> None:
        self._art = art
        self._state = state
        self._folder = folder
        self._made: list[Catalog] = []
        self.stats: Counter[str] = Counter()

    def __call__(
        self,
        pypi: Http | None,
        *,
        lookups: int = 4,
        read_files: bool = False,
        art: Artifactory | None = None,
    ) -> Catalog:
        """Return a catalog.

        Args:
            pypi: A client for PyPI itself, if the catalog may read from it.
            lookups: How many requests it may have under way at once.
            read_files: Whether it may read files through Artifactory.
            art: Another view of the fake Artifactory than the usual one,
                such as one with a URL that is configured in another way.
        """
        catalog = Catalog(
            make_config(self._folder, lookups=lookups),
            art or self._art,
            self._state,
            pypi,
            read_files=read_files,
            stats=self.stats,
        )
        self._made.append(catalog)
        return catalog

    async def aclose(self) -> None:
        for catalog in self._made:
            await catalog.aclose()


@pytest.fixture
def pypi() -> Linking:
    return Linking()


@pytest.fixture
def door(pypi: FakePyPI) -> Door:
    return Door(pypi.artifactory())


@pytest.fixture
async def art(door: Door, tmp_path: Path) -> AsyncGenerator[Artifactory]:
    """Return the fake Artifactory, asked by a client that sends credentials."""
    transport = httpx.MockTransport(door.handle)
    http = Http(new_client(auth=Signing(), transport=transport), retries=0)
    yield Artifactory(make_config(tmp_path).artifactory, http)
    await http.aclose()


@pytest.fixture
async def direct(pypi: FakePyPI) -> AsyncGenerator[Http]:
    """Return a client for PyPI itself that never waits to retry."""
    http = Http(new_client(transport=pypi.pypi()), retries=0, sleep=no_sleep)
    yield http
    await http.aclose()


@pytest.fixture
async def catalogs(
    art: Artifactory, state: State, tmp_path: Path
) -> AsyncGenerator[Catalogs]:
    catalogs = Catalogs(art, state, tmp_path)
    yield catalogs
    await catalogs.aclose()


def spoil(pypi: FakePyPI, trouble: str, *projects: str) -> None:
    """Make Artifactory fail on the pages of some projects, or else on that of demo.

    An Artifactory without a connection fails on every page.
    """
    spoilt = projects or ("demo",)
    match trouble:
        case "no connection":
            pypi.unreachable.add(HOST)
        case "a garbled page":
            pypi.garbled.update(spoilt)
        case _:
            status = int(trouble.removeprefix("HTTP "))
            pypi.index_status.update(dict.fromkeys(spoilt, status))


def said(trouble: str, project: str = "demo") -> str:
    """Return what the log and an error call a trouble with a project's page."""
    return TROUBLES[trouble].format(project)


def names(letters: str) -> list[NormalizedName]:
    """Name one project per letter."""
    return [canonicalize_name(letter) for letter in letters]


def pages_asked(pypi: FakePyPI) -> list[str]:
    """Name the projects whose page Artifactory was asked for, in order."""
    return [request.url.path.split("/")[-2] for request in pypi.sent("GET", PAGES)]


def without_sizes(releases: Releases) -> list[DistFile]:
    return [
        replace(file, size=0)
        for version in releases.versions
        for file in releases.files[version]
    ]


def configured(art: Artifactory, url: str) -> Artifactory:
    """Return the same Artifactory with its URL configured in another way."""
    # Not validated: whatever the configuration file may hold, the catalog has to
    # tell the files of this address from all others.
    cfg = art.cfg.model_copy(update={"url": url.rstrip("/")})
    return Artifactory(cfg, art.http)


def at(place: str) -> Callable[[Hosted], str]:
    """Return a link for any file: a place, then the path that PyPI gives the file."""
    return lambda file: f"{place}/packages/{file.key}"


def hosts_given_the_credentials(pypi: FakePyPI) -> set[str]:
    """Name the hosts that a request with the credentials for Artifactory went to."""
    return {
        request.url.host
        for request in pypi.requests
        if request.headers.get("Authorization") == CREDENTIALS
    }


async def candidate(catalog: Catalog, hosted: Hosted) -> Candidate:
    """Return a file the way the resolver hands it to the catalog."""
    releases = await catalog.releases(hosted.project)
    for version, files in releases.files.items():
        for file in files:
            if file.filename == hosted.filename:
                return Candidate(hosted.project, version, file, files)
    raise LookupError(hosted.filename)


# -- pages ---------------------------------------------------------------------


async def test_a_page_gives_the_files_of_every_release_newest_first(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    old = pypi.add_wheel("demo", "1.0")
    new = pypi.add_wheel("demo", "2.0")
    source = pypi.add_sdist("demo", "2.0", {})
    releases = await catalogs(None).releases(DEMO)
    assert releases.versions == (Version("2.0"), Version("1.0"))
    assert [file.url for file in releases.files[Version("2.0")]] == [
        new.artifactory_url,
        source.artifactory_url,
    ]
    assert [file.sha256 for file in releases.files[Version("1.0")]] == [old.sha256]
    assert releases.count == 3
    assert pages_asked(pypi) == ["demo"]
    assert pypi.requests[0].headers["Accept"] == ACCEPT
    assert not catalogs.stats


async def test_a_page_says_the_same_as_html_and_as_json(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    old = pypi.add_wheel("demo", "1.0", requires_python=">=3.9")
    pypi.add_wheel("demo", "2.0", yanked=True)
    pypi.add_sdist("demo", "2.0", {})
    as_html = await catalogs(None).releases(DEMO)
    pypi.json_index = True
    as_json = await catalogs(None).releases(DEMO)
    assert as_json.versions == as_html.versions == (Version("2.0"), Version("1.0"))
    assert without_sizes(as_json) == without_sizes(as_html)
    # Only JSON tells how large a file is.
    assert [file.size for file in as_html.files[Version("1.0")]] == [0]
    assert [file.size for file in as_json.files[Version("1.0")]] == [len(old.content)]


async def test_a_page_is_fetched_once_however_often_it_is_asked_for(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None)
    first = await catalog.releases(DEMO)
    assert await catalog.releases(DEMO) is first
    assert pages_asked(pypi) == ["demo"]


async def test_a_page_that_many_ask_for_at_once_is_fetched_once(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None)
    answers = await asyncio.gather(*(catalog.releases(DEMO) for _ in range(5)))
    assert answers[0].versions == (Version("1.0"),)
    assert all(answer is answers[0] for answer in answers)
    assert pages_asked(pypi) == ["demo"]


async def test_a_project_that_artifactory_does_not_have_has_no_releases(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http, caplog: pytest.LogCaptureFixture
) -> None:
    pypi.add_wheel("demo", "1.0")
    pypi.index_status["demo"] = 404
    releases = await catalogs(direct).releases(DEMO)
    # Absent, which is not the same as a page that could not be read.
    assert releases is EMPTY
    assert releases.versions == ()
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}
    assert f"{INDEX_UNAVAILABLE}: demo: not in Artifactory" in caplog.messages
    # Artifactory could not serve the files that PyPI lists, so PyPI is not asked.
    assert not pypi.sent("GET", PYPI_SIMPLE)


@pytest.mark.parametrize("trouble", PASSING)
async def test_a_page_that_artifactory_fails_on_is_read_from_pypi(
    pypi: FakePyPI,
    catalogs: Catalogs,
    direct: Http,
    caplog: pytest.LogCaptureFixture,
    trouble: str,
) -> None:
    pypi.add_wheel("demo", "1.0")
    spoil(pypi, trouble)
    releases = await catalogs(direct).releases(DEMO)
    assert releases.versions == (Version("1.0"),)
    assert catalogs.stats == {INDEX_FROM_PYPI: 1}
    assert f"{INDEX_FROM_PYPI}: demo: {said(trouble)}" in caplog.text
    [request] = pypi.sent("GET", PYPI_SIMPLE)
    assert request.url == f"{PYPI_SIMPLE}/demo/"
    assert request.headers["Accept"] == ACCEPT


async def test_the_files_of_a_page_from_pypi_are_addressed_on_artifactory(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http, art: Artifactory
) -> None:
    old = pypi.add_wheel("demo", "1.0")
    new = pypi.add_wheel("demo", "2.0")
    source = pypi.add_sdist("demo", "2.0", {})
    pypi.index_status["demo"] = 500
    releases = await catalogs(direct).releases(DEMO)
    assert releases.versions == (Version("2.0"), Version("1.0"))
    assert releases.count == 3
    listed = [*releases.files[Version("2.0")], *releases.files[Version("1.0")]]
    assert [file.url for file in listed] == [
        art.file_url(new.key),
        art.file_url(source.key),
        art.file_url(old.key),
    ]
    assert listed[0].url == new.artifactory_url
    assert [file.key for file in listed] == [new.key, source.key, old.key]
    assert [file.sha256 for file in listed] == [new.sha256, source.sha256, old.sha256]
    # PyPI offers the metadata of its wheels on their own. Artifactory's page,
    # which did not come, has offered nothing. The digest holds for both.
    assert [file.has_metadata for file in listed] == [False, False, False]
    assert [file.metadata_sha256 for file in listed] == [
        new.metadata_sha256,
        "",
        old.metadata_sha256,
    ]


async def test_a_page_from_artifactory_is_read_off_the_event_loop(
    pypi: FakePyPI, catalogs: Catalogs, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads: set[int] = set()

    def watched(
        body: str, content_type: str, base_url: str, project: NormalizedName
    ) -> Releases:
        threads.add(threading.get_ident())
        return parse(body, content_type, base_url, project)

    monkeypatch.setattr("artiwarm.catalog.parse", watched)
    pypi.add_wheel("demo", "1.0")
    assert (await catalogs(None).releases(DEMO)).count == 1
    # A large page takes long enough to keep the downloads waiting.
    assert threads
    assert threading.get_ident() not in threads


async def test_the_files_of_a_page_from_pypi_are_addressed_off_the_event_loop(
    pypi: FakePyPI,
    catalogs: Catalogs,
    direct: Http,
    art: Artifactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_url = art.file_url
    threads: set[int] = set()

    def watched(key: str) -> str:
        threads.add(threading.get_ident())
        return file_url(key)

    monkeypatch.setattr(art, "file_url", watched)
    for version in ("1.0", "2.0"):
        pypi.add_wheel("demo", version)
    pypi.index_status["demo"] = 500
    assert (await catalogs(direct).releases(DEMO)).count == 2
    # A large page takes long enough to keep the downloads waiting.
    assert threads
    assert threading.get_ident() not in threads


@pytest.mark.parametrize("trouble", PASSING)
async def test_without_pypi_a_page_that_artifactory_fails_on_is_given_up(
    pypi: FakePyPI,
    catalogs: Catalogs,
    caplog: pytest.LogCaptureFixture,
    trouble: str,
) -> None:
    pypi.add_wheel("demo", "1.0")
    spoil(pypi, trouble)
    releases = await catalogs(None).releases(DEMO)
    # Not read, which is not the same as a project without files.
    assert releases is UNAVAILABLE
    assert not releases
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}
    assert f"{INDEX_UNAVAILABLE}: demo: {said(trouble)}" in caplog.text


async def test_a_page_that_pypi_cannot_be_reached_for_either_is_given_up(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    pypi.add_wheel("demo", "1.0")
    pypi.index_status["demo"] = 500
    pypi.unreachable.add(PYPI_HOST)
    assert await catalogs(direct).releases(DEMO) is UNAVAILABLE
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}
    assert pypi.sent("GET", PYPI_SIMPLE)


async def test_a_page_that_pypi_does_not_have_either_is_given_up(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    pypi.index_status["demo"] = 500
    assert await catalogs(direct).releases(DEMO) is UNAVAILABLE
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}
    assert pypi.sent("GET", PYPI_SIMPLE)


async def test_a_page_that_pypi_garbles_as_well_is_given_up(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    def garble(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={}, headers={"Content-Type": JSON_TYPE})

    pypi.index_status["demo"] = 500
    garbling = Http(new_client(transport=httpx.MockTransport(garble)), retries=0)
    try:
        assert await catalogs(garbling).releases(DEMO) is UNAVAILABLE
    finally:
        await garbling.aclose()
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}


async def test_a_page_that_could_not_be_read_is_not_asked_for_again(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.add_wheel("demo", "1.0")
    pypi.index_status["demo"] = 500
    catalog = catalogs(None)
    assert await catalog.releases(DEMO) is UNAVAILABLE
    del pypi.index_status["demo"]
    assert await catalog.releases(DEMO) is UNAVAILABLE
    assert pages_asked(pypi) == ["demo"]
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}


async def test_rejected_credentials_are_an_error(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    pypi.add_wheel("demo", "1.0")
    pypi.index_status["demo"] = 401
    with pytest.raises(ArtifactoryError, match="rejected the credentials"):
        await catalogs(direct).releases(DEMO)
    assert not catalogs.stats
    assert not pypi.sent("GET", PYPI_SIMPLE)


async def test_a_page_that_could_not_be_loaded_is_asked_for_again(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.add_wheel("demo", "1.0")
    pypi.index_status["demo"] = 401
    catalog = catalogs(None)
    with pytest.raises(ArtifactoryError):
        await catalog.releases(DEMO)
    del pypi.index_status["demo"]
    assert (await catalog.releases(DEMO)).versions == (Version("1.0"),)
    assert pages_asked(pypi) == ["demo", "demo"]


# -- where the files of a page are addressed -----------------------------------


@pytest.mark.parametrize("as_json", [False, True], ids=["HTML", "JSON"])
async def test_a_file_that_a_page_links_on_another_host_is_addressed_on_artifactory(
    pypi: Linking, catalogs: Catalogs, art: Artifactory, *, as_json: bool
) -> None:
    pypi.json_index = as_json
    pypi.sidecars = True
    pypi.link = lambda file: file.pypi_url
    wheel = pypi.add_wheel("demo", "1.0")
    source = pypi.add_sdist("demo", "1.0", {})
    releases = await catalogs(None).releases(DEMO)
    assert releases.count == 2
    listed = releases.files[Version("1.0")]
    assert [file.url for file in listed] == [
        art.file_url(wheel.key),
        art.file_url(source.key),
    ]
    assert listed[0].url == wheel.artifactory_url
    assert [file.key for file in listed] == [wheel.key, source.key]
    assert [file.sha256 for file in listed] == [wheel.sha256, source.sha256]
    # The page offers the metadata of the wheel beside its link to the other
    # host, which says nothing about this address. The digest holds for both.
    assert [file.has_metadata for file in listed] == [False, False]
    assert [file.metadata_sha256 for file in listed] == [wheel.metadata_sha256, ""]
    assert not catalogs.stats


@pytest.mark.parametrize("as_json", [False, True], ids=["HTML", "JSON"])
@pytest.mark.parametrize(
    "server", [HOST.upper(), f"{HOST}:443", f"{HOST.capitalize()}:0443"]
)
async def test_a_link_to_artifactory_keeps_its_path_however_it_writes_the_server(
    pypi: Linking, catalogs: Catalogs, server: str, *, as_json: bool
) -> None:
    pypi.json_index = as_json
    pypi.sidecars = True
    # A virtual repository need not serve a file where a remote one does.
    folder, query = "api/pypi/Virtual/My files", f"?Repo={REPO}&As=Served"
    pypi.link = lambda file: (
        f"https://{server}/artifactory/{folder}/{file.filename}{query}"
    )
    hosted = pypi.add_wheel("demo", "1.0")
    [file] = (await catalogs(None).releases(DEMO)).files[Version("1.0")]
    # The path and the query are the link's, to the letter and to the case
    # of each letter. The server is written as it was configured.
    assert file.url == f"{URL}/{folder}/{hosted.filename}{query}"
    assert file.url.startswith(f"{URL}/")
    assert file.has_metadata
    assert file.metadata_sha256 == hosted.metadata_sha256
    assert file.sha256 == hosted.sha256


@pytest.mark.parametrize(
    "place",
    [
        pytest.param(f"http://{HOST}/artifactory", id="another scheme"),
        pytest.param(f"https://{HOST}:8443/artifactory", id="another port"),
        pytest.param(f"https://{HOST}:80/artifactory", id="the port of http"),
        pytest.param(f"https://user@{HOST}/artifactory", id="a user"),
        pytest.param(f"https://user:word@{HOST}/artifactory", id="a password"),
        pytest.param(f"https://{HOST}", id="no path"),
        pytest.param(f"https://{HOST}/other", id="another path"),
        pytest.param(f"https://{HOST}/artifactoryX", id="a longer path"),
        pytest.param(f"https://{HOST}/Artifactory", id="a path in another case"),
        pytest.param(f"https://{HOST}//artifactory", id="a path with a slash more"),
        pytest.param(f"https://{HOST}.example/artifactory", id="a longer host"),
        pytest.param(f"https://{HOST}@other.example/artifactory", id="a host as user"),
        pytest.param(f"https://other.example/{HOST}/artifactory", id="a host as path"),
        pytest.param(f"https://{HOST}./artifactory", id="a host with a dot after it"),
        pytest.param("file:", id="no server"),
    ],
)
async def test_a_link_that_is_not_under_the_configured_url_is_addressed_on_artifactory(
    pypi: Linking, catalogs: Catalogs, art: Artifactory, place: str
) -> None:
    pypi.sidecars = True
    pypi.link = at(place)
    hosted = pypi.add_wheel("demo", "1.0")
    [file] = (await catalogs(None).releases(DEMO)).files[Version("1.0")]
    assert file.url == art.file_url(hosted.key) == hosted.artifactory_url
    assert not file.has_metadata
    assert file.metadata_sha256 == hosted.metadata_sha256


@pytest.mark.parametrize("path", ["/../packages/{}", "/api/./packages/{}"])
@pytest.mark.parametrize("server", [HOST, HOST.upper()])
async def test_a_link_with_a_part_that_httpx_would_resolve_is_not_taken_as_it_is(
    pypi: Linking, catalogs: Catalogs, server: str, path: str
) -> None:
    # A page in HTML names a file by the last part of its link.
    pypi.json_index = True
    pypi.sidecars = True
    pypi.link = lambda file: f"https://{server}/artifactory" + path.format(file.key)
    hosted = pypi.add_wheel("demo", "1.0")
    [file] = (await catalogs(None).releases(DEMO)).files[Version("1.0")]
    # httpx would ask for another path than the link shows, the first of
    # them outside the configured URL.
    assert file.url == FILES + hosted.key
    assert not file.has_metadata


# Links whose key, the decoded path after the last "/packages/", has a part
# that httpx would resolve or is empty. The address of such a key is not
# among the files of the repository: "packages/packages/x/../../../../../api"
# is the path "api" of the server.
OUTSIDE: Final = [
    "https://files.pythonhosted.org/packages/{}/..",
    "https://files.pythonhosted.org/packages/{}/.",
    "https://files.pythonhosted.org/packages/../../../../api/system/{}",
    "https://files.pythonhosted.org/packages/%2e%2e/%2E%2e/%2e%2E/{}",
    "https://files.pythonhosted.org/packages/./{}",
    "https://files.pythonhosted.org/packages/",
    f"{URL}/packages/{{}}/..",
    f"{URL}/packages/{{}}/..?as=served",
    f"{URL}/api/pypi/{REPO}/packages/packages/%2e%2e/%2e%2e/{{}}",
    f"https://{HOST.upper()}/artifactory/packages/%2e/{{}}",
    f"{URL}/packages/",
]


def links_outside(pypi: Linking, link: str) -> Callable[[Hosted], str]:
    """Put three releases on PyPI, and return how a page links their files.

    The only file of the newest release and one of the two of the release
    before it are linked as a test says. Every other file is linked where
    Artifactory serves it.
    """
    pypi.add_wheel("demo", "1.0")
    outside = {
        pypi.add_wheel("demo", "2.0").filename,
        pypi.add_wheel("demo", "3.0").filename,
    }
    pypi.add_sdist("demo", "2.0", {})
    return lambda file: (
        link.format(file.key) if file.filename in outside else RELATIVE + file.key
    )


def kept(releases: Releases) -> dict[str, list[str]]:
    """Name the files of every release, by version in the order of the page."""
    return {
        str(version): [file.filename for file in files]
        for version, files in releases.files.items()
    }


# What is left of the three releases. A release whose only file is left out
# is none.
LEFT: Final = {"1.0": ["demo-1.0-py3-none-any.whl"], "2.0": ["demo-2.0.tar.gz"]}
LEFT_OUT: Final = (
    "demo: left out 2 of 4 files, whose links are too long or lead out of the "
    "files of a repository."
)


@pytest.mark.parametrize("link", OUTSIDE)
async def test_a_file_whose_key_leads_out_of_the_files_of_a_repository_is_left_out(
    pypi: Linking, catalogs: Catalogs, caplog: pytest.LogCaptureFixture, link: str
) -> None:
    # A page in JSON names a file apart from its link.
    pypi.json_index = True
    pypi.sidecars = True
    pypi.link = links_outside(pypi, link)
    releases = await catalogs(None).releases(DEMO)
    assert kept(releases) == LEFT
    assert releases.versions == (Version("2.0"), Version("1.0"))
    assert releases.count == 2
    assert LEFT_OUT in caplog.messages


@pytest.mark.parametrize("link", OUTSIDE)
async def test_such_a_file_is_left_out_of_a_page_from_pypi_as_well(
    pypi: Linking,
    catalogs: Catalogs,
    direct: Http,
    caplog: pytest.LogCaptureFixture,
    link: str,
) -> None:
    pypi.index_status["demo"] = 500
    pypi.pypi_link = links_outside(pypi, link)
    releases = await catalogs(direct).releases(DEMO)
    assert kept(releases) == LEFT
    assert releases.versions == (Version("2.0"), Version("1.0"))
    assert releases.count == 2
    assert LEFT_OUT in caplog.messages
    # Every file that is left is addressed where the repository serves it.
    assert all(
        file.url.startswith(FILES)
        for files in releases.files.values()
        for file in files
    )


async def test_the_warning_counts_the_files_left_out_and_comes_once_for_a_page(
    pypi: Linking, catalogs: Catalogs, caplog: pytest.LogCaptureFixture
) -> None:
    pypi.json_index = True
    for version in ("1.0", "2.0", "3.0"):
        pypi.add_wheel("demo", version)
    outside = {
        pypi.add_sdist("demo", version, {}).filename for version in ("2.0", "3.0")
    }
    pypi.link = lambda file: (
        f"https://{FILES_HOST}/packages/{file.key}/.."
        if file.filename in outside
        else RELATIVE + file.key
    )
    releases = await catalogs(None).releases(DEMO)
    # Three files are kept and two are left out, so that the one number
    # cannot stand in for the other.
    assert releases.count == 3
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]
    assert warnings == [LEFT_OUT.replace("4", "5")]


async def test_a_file_whose_link_is_too_long_to_ask_for_is_left_out(
    pypi: Linking, catalogs: Catalogs, art: Artifactory
) -> None:
    # Every "+" takes three characters in the address of the key. httpx takes
    # the longer of these links and refuses the address that comes of it.
    pypi.json_index = True
    hosted = [pypi.add_wheel("demo", version) for version in ("1.0", "2.0", "3.0")]
    start = f"https://{FILES_HOST}/packages/"
    lengths = dict(
        zip([file.filename for file in hosted], [4096, 4097, 22_000], strict=True)
    )
    pypi.link = lambda file: (
        start
        + "+" * (lengths[file.filename] - len(start) - len(file.filename) - 1)
        + f"/{file.filename}"
    )
    releases = await catalogs(None).releases(DEMO)
    assert kept(releases) == {"1.0": [hosted[0].filename]}
    [file] = releases.files[Version("1.0")]
    # No error of httpx, which would end the run.
    assert await art.lookup(file.key) is None


async def test_no_file_is_left_out_for_dots_and_slashes_that_httpx_leaves_alone(
    pypi: Linking, catalogs: Catalogs, caplog: pytest.LogCaptureFixture
) -> None:
    # Dots that are no part of their own, and slashes that follow each other,
    # in the key itself: what follows the last "/packages/" of the link.
    pypi.json_index = True
    pypi.link = lambda file: (
        f"https://{FILES_HOST}/packages/a/..b/.c./...//d/{file.filename}"
    )
    hosted = pypi.add_wheel("demo", "1.0")
    releases = await catalogs(None).releases(DEMO)
    [file] = releases.files[Version("1.0")]
    assert file.key == f"a/..b/.c./...//d/{hosted.filename}"
    assert file.url == FILES + file.key
    assert releases.count == 1
    assert "left out" not in caplog.text


@pytest.mark.parametrize(
    "path",
    [
        "/api/pypi/virtual/.hidden/{}",
        "/api/pypi/virtual/..hidden/{}",
        "/api/pypi/virtual/.../{}",
        "/api/pypi/virtual/{}?from=/../elsewhere",
        "/api/pypi/virtual/{}?from=/.",
    ],
)
@pytest.mark.parametrize("server", [HOST, HOST.upper()])
async def test_a_dot_that_httpx_leaves_alone_does_not_tell_against_a_link(
    pypi: Linking, catalogs: Catalogs, server: str, path: str
) -> None:
    pypi.sidecars = True
    pypi.link = lambda file: (
        f"https://{server}/artifactory" + path.format(file.filename)
    )
    hosted = pypi.add_wheel("demo", "1.0")
    [file] = (await catalogs(None).releases(DEMO)).files[Version("1.0")]
    assert file.url == URL + path.format(hosted.filename)
    assert file.has_metadata


async def test_a_link_in_another_scheme_is_not_under_the_configured_url_on_any_port(
    pypi: Linking, catalogs: Catalogs, art: Artifactory
) -> None:
    pypi.sidecars = True
    # The port of the configured URL, asked in http: another server.
    pypi.link = at(f"http://{HOST}:443/artifactory")
    hosted = pypi.add_wheel("demo", "1.0")
    [file] = (await catalogs(None).releases(DEMO)).files[Version("1.0")]
    assert file.url == art.file_url(hosted.key) == hosted.artifactory_url
    assert not file.has_metadata


async def test_a_link_with_the_user_in_another_case_is_not_under_the_configured_url(
    door: Door, catalogs: Catalogs, art: Artifactory
) -> None:
    written = f"https://user@{HOST}/artifactory"
    link = f"https://USER@{HOST}/artifactory/packages/aa/{NAME}"
    page = f'<a href="{link}" data-core-metadata="true">{NAME}</a>'
    door.inside = httpx.MockTransport(lambda _: httpx.Response(200, html=page))
    releases = await catalogs(None, art=configured(art, written)).releases(DEMO)
    [file] = releases.files[Version("1.0")]
    # Another user is another address to httpx, which sends the name along.
    assert file.url == f"{written}/api/pypi/{REPO}/packages/packages/aa/{NAME}"
    assert not file.has_metadata


@pytest.mark.parametrize(
    "written",
    [
        f"https://{HOST.upper()}/artifactory",
        f"https://{HOST}:443/artifactory",
        f"http://{HOST}:80/artifactory",
        # httpx asks a host in another alphabet by its encoded name.
        "https://ärtifactory.test/artifactory",
    ],
)
async def test_the_files_of_a_page_are_addressed_under_the_url_as_it_was_configured(
    pypi: Linking, catalogs: Catalogs, art: Artifactory, written: str
) -> None:
    pypi.sidecars = True
    old = pypi.add_wheel("demo", "1.0")
    new = pypi.add_wheel("demo", "2.0")
    catalog = catalogs(None, art=configured(art, written))
    releases = await catalog.releases(DEMO)
    [first] = releases.files[Version("1.0")]
    [second] = releases.files[Version("2.0")]
    # The links are relative to the page, which httpx asks for in its own
    # writing of the configured URL.
    assert first.url == f"{written}/api/pypi/{REPO}/packages/packages/{old.key}"
    assert second.url == f"{written}/api/pypi/{REPO}/packages/packages/{new.key}"
    assert first.has_metadata
    assert second.has_metadata
    found = await catalog.dependencies(await candidate(catalog, old))
    assert found is not None
    # The metadata file is asked for beside the file, on the configured server.
    [request] = pypi.sent("GET", ".metadata")
    assert request.url == f"{first.url}.metadata"
    assert request.url.path == f"{ARTIFACTORY_FILES}{old.key}.metadata"


@pytest.mark.parametrize("written", [f"https://{HOST.upper()}/artifactory", URL])
async def test_a_link_to_another_host_is_addressed_under_the_url_as_it_was_configured(
    pypi: Linking, catalogs: Catalogs, art: Artifactory, written: str
) -> None:
    pypi.sidecars = True
    pypi.link = lambda file: file.pypi_url
    hosted = pypi.add_wheel("demo", "1.0")
    releases = await catalogs(None, art=configured(art, written)).releases(DEMO)
    [file] = releases.files[Version("1.0")]
    assert file.url == f"{written}/api/pypi/{REPO}/packages/packages/{hosted.key}"
    assert not file.has_metadata


async def test_a_configured_path_that_httpx_writes_otherwise_is_known_in_both_writings(
    door: Door, catalogs: Catalogs, art: Artifactory
) -> None:
    written = f"https://{HOST}/my artifactory"
    newer = "demo-2.0-py3-none-any.whl"
    # The first link is relative to the page, which httpx asks for with %20
    # in the place of the blank. The second is written as the configuration.
    page = (
        f'<a href="{RELATIVE}aa/{NAME}" data-core-metadata="true">{NAME}</a>'
        f'<a href="{written}/files/{newer}" data-core-metadata="true">{newer}</a>'
    )
    door.inside = httpx.MockTransport(lambda _: httpx.Response(200, html=page))
    releases = await catalogs(None, art=configured(art, written)).releases(DEMO)
    [first] = releases.files[Version("1.0")]
    [second] = releases.files[Version("2.0")]
    assert first.url == f"{written}/api/pypi/{REPO}/packages/packages/aa/{NAME}"
    assert second.url == f"{written}/files/{newer}"
    assert first.has_metadata
    assert second.has_metadata


@pytest.mark.parametrize("path", ["//artifactory", "/artifactory//deeper"])
async def test_a_configured_path_with_a_doubled_slash_keeps_the_links_of_its_page(
    door: Door, catalogs: Catalogs, art: Artifactory, path: str
) -> None:
    written = f"https://{HOST}{path}"
    wheels = [f"demo-{version}-py3-none-any.whl" for version in ("1.0", "2.0", "3.0")]
    # The first link is relative to the page, as every link of Artifactory
    # is. Read against the address of the page it has one slash where the
    # configuration has two. The second is written so by the page itself,
    # and the third with both slashes; with the host in another case,
    # neither of the two starts as the configuration does.
    links = [
        f"{RELATIVE}aa/{wheels[0]}",
        f"https://{HOST.upper()}{path.replace('//', '/')}/files/{wheels[1]}",
        f"https://{HOST.upper()}{path}/files/{wheels[2]}",
    ]
    page = "".join(
        f'<a href="{link}" data-core-metadata="true">{name}</a>'
        for link, name in zip(links, wheels, strict=True)
    )
    door.inside = httpx.MockTransport(lambda _: httpx.Response(200, html=page))
    releases = await catalogs(None, art=configured(art, written)).releases(DEMO)
    [first], [second], [third] = (
        releases.files[Version(version)] for version in ("1.0", "2.0", "3.0")
    )
    assert first.url == f"{written}/api/pypi/{REPO}/packages/packages/aa/{wheels[0]}"
    assert second.url == f"{written}/files/{wheels[1]}"
    assert third.url == f"{written}/files/{wheels[2]}"
    # None of them gave way to the address of its key, so each keeps the
    # metadata file that the page offers beside it.
    assert [file.has_metadata for file in (first, second, third)] == [True] * 3


async def test_a_configured_url_without_a_path_has_every_path_of_its_server_under_it(
    door: Door, catalogs: Catalogs, art: Artifactory
) -> None:
    written = f"https://{HOST.upper()}"
    newer = "demo-2.0-py3-none-any.whl"
    page = (
        f'<a href="{RELATIVE}aa/{NAME}" data-core-metadata="true">{NAME}</a>'
        f'<a href="https://{HOST}:443/{newer}" data-core-metadata="true">{newer}</a>'
    )
    door.inside = httpx.MockTransport(lambda _: httpx.Response(200, html=page))
    releases = await catalogs(None, art=configured(art, written)).releases(DEMO)
    [first] = releases.files[Version("1.0")]
    [second] = releases.files[Version("2.0")]
    assert first.url == f"{written}/api/pypi/{REPO}/packages/packages/aa/{NAME}"
    assert second.url == f"{written}/{newer}"
    assert first.has_metadata
    assert second.has_metadata


@pytest.mark.parametrize(
    ("address", "key"),
    [
        # httpx refuses a port that is no number.
        (f"https://{HOST}:port/artifactory/packages/aa/{NAME}", f"aa/{NAME}"),
        # No address on a server.
        (f"packages/aa/{NAME}", f"packages/aa/{NAME}"),
        (f"://{HOST}/artifactory/packages/aa/{NAME}", f"aa/{NAME}"),
        (f"1https://{HOST}/artifactory/packages/aa/{NAME}", f"aa/{NAME}"),
    ],
)
async def test_an_address_that_reading_a_page_cannot_give_is_addressed_on_artifactory(
    pypi: Linking,
    catalogs: Catalogs,
    monkeypatch: pytest.MonkeyPatch,
    address: str,
    key: str,
) -> None:
    def odd(
        body: str, content_type: str, base_url: str, project: NormalizedName
    ) -> Releases:
        read = parse(body, content_type, base_url, project)
        [(version, [file])] = read.files.items()
        return Releases({version: (replace(file, url=address),)}, read.versions, 1)

    monkeypatch.setattr("artiwarm.catalog.parse", odd)
    pypi.sidecars = True
    pypi.add_wheel("demo", "1.0")
    [file] = (await catalogs(None).releases(DEMO)).files[Version("1.0")]
    assert file.url == FILES + key
    assert not file.has_metadata


@pytest.mark.parametrize(
    "address",
    [
        # What follows a number sign is not asked for at all, and what
        # follows a question mark is no path: the key is empty.
        f"https://{HOST.upper()}#/artifactory/packages/aa/{NAME}",
        f"https://{HOST.upper()}?/artifactory/packages/aa/{NAME}",
        f"https://{HOST.upper()}/artifactory/packages/{NAME}/..#x",
    ],
)
async def test_an_address_that_reading_a_page_cannot_give_is_left_out_for_its_key(
    pypi: Linking, catalogs: Catalogs, monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    def odd(
        body: str, content_type: str, base_url: str, project: NormalizedName
    ) -> Releases:
        read = parse(body, content_type, base_url, project)
        [(version, [file])] = read.files.items()
        return Releases({version: (replace(file, url=address),)}, read.versions, 1)

    monkeypatch.setattr("artiwarm.catalog.parse", odd)
    pypi.sidecars = True
    pypi.add_wheel("demo", "1.0")
    releases = await catalogs(None).releases(DEMO)
    assert not releases
    assert releases.versions == ()
    assert releases.count == 0


async def test_a_configured_url_that_is_none_to_httpx_fails_when_a_page_is_asked_for(
    pypi: Linking, catalogs: Catalogs, art: Artifactory
) -> None:
    pypi.add_wheel("demo", "1.0")
    # Not through the checks of a configuration file, which may refuse such a
    # URL: this is what the catalog does with one, however it got there.
    cfg = art.cfg.model_copy(update={"url": f"https://{HOST}:port/artifactory"})
    catalog = catalogs(None, art=Artifactory(cfg, art.http))
    with pytest.raises(httpx.InvalidURL, match="Invalid port"):
        await catalog.releases(DEMO)
    assert not pypi.requests


async def test_a_page_from_pypi_does_not_say_where_the_repository_serves_a_file(
    pypi: Linking, catalogs: Catalogs, art: Artifactory
) -> None:
    # A mirror of PyPI may be another repository of the same Artifactory.
    link = f"{URL}/api/pypi/mirror/packages/packages/aa/{NAME}"
    entry = {"filename": NAME, "url": link, "core-metadata": {"sha256": "0" * 64}}
    page = httpx.Response(
        200, json={"files": [entry]}, headers={"Content-Type": JSON_TYPE}
    )
    pypi.index_status["demo"] = 500
    mirror = Http(new_client(transport=httpx.MockTransport(lambda _: page)), retries=0)
    try:
        releases = await catalogs(mirror).releases(DEMO)
    finally:
        await mirror.aclose()
    [file] = releases.files[Version("1.0")]
    # The link is under the configured URL, and still it is not the address
    # at which the repository that is being warmed serves the file.
    assert file.url == art.file_url(f"aa/{NAME}")
    assert not file.has_metadata
    assert file.metadata_sha256 == "0" * 64
    assert catalogs.stats == {INDEX_FROM_PYPI: 1}


async def test_files_that_a_page_links_elsewhere_are_addressed_off_the_event_loop(
    pypi: Linking,
    catalogs: Catalogs,
    art: Artifactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_url = art.file_url
    threads: set[int] = set()

    def watched(key: str) -> str:
        threads.add(threading.get_ident())
        return file_url(key)

    monkeypatch.setattr(art, "file_url", watched)
    pypi.link = lambda file: file.pypi_url
    for version in ("1.0", "2.0"):
        pypi.add_wheel("demo", version)
    assert (await catalogs(None).releases(DEMO)).count == 2
    # A large page takes long enough to keep the downloads waiting.
    assert threads
    assert threading.get_ident() not in threads


@pytest.mark.parametrize("as_json", [False, True], ids=["HTML", "JSON"])
async def test_what_a_file_on_another_host_depends_on_is_asked_of_artifactory_alone(
    pypi: Linking, catalogs: Catalogs, *, as_json: bool
) -> None:
    pypi.json_index = as_json
    pypi.sidecars = True
    pypi.link = lambda file: file.pypi_url
    hosted = pypi.add_wheel("demo", "1.0", requires=["other"])
    catalog = catalogs(None, read_files=True)
    found = await catalog.dependencies(await candidate(catalog, hosted))
    assert found is not None
    assert found.requires == (Requirement("other"),)
    assert [request.url for request in pypi.sent("GET", ".metadata")] == [
        f"{hosted.artifactory_url}.metadata"
    ]
    # Without direct access, nothing at all is asked of the host of the link.
    assert pypi.requests
    assert {request.url.host for request in pypi.requests} == {HOST}


async def test_the_credentials_stay_with_artifactory_when_pypi_is_asked_about_a_file(
    pypi: Linking, catalogs: Catalogs, direct: Http
) -> None:
    pypi.link = lambda file: file.pypi_url
    hosted = pypi.add_wheel("demo", "1.0", requires=["other"])
    catalog = catalogs(direct, read_files=True)
    wanted = await candidate(catalog, hosted)
    assert wanted.file.url == hosted.artifactory_url
    assert not wanted.file.has_metadata
    found = await catalog.dependencies(wanted)
    assert found is not None
    # Artifactory offers no metadata file, so PyPI is asked, by its own client.
    assert [request.url for request in pypi.sent("GET", ".metadata")] == [
        f"{hosted.artifactory_url}.metadata",
        f"{hosted.pypi_url}.metadata",
    ]
    assert {request.url.host for request in pypi.requests} == {HOST, FILES_HOST}
    assert hosts_given_the_credentials(pypi) == {HOST}


async def test_no_credentials_go_to_a_host_that_only_starts_like_the_configured_one(
    door: Door, catalogs: Catalogs, art: Artifactory
) -> None:
    # A configured URL without a path ends with the name of the host.
    written = f"https://{HOST}"
    link = f"{written}.example/packages/aa/{NAME}"
    page = f'<a href="{link}" data-core-metadata="true">{NAME}</a>'
    asked: list[httpx.Request] = []

    def serve(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if request.url.path.endswith("/simple/demo/"):
            return httpx.Response(200, html=page)
        return httpx.Response(404)

    door.inside = httpx.MockTransport(serve)
    catalog = catalogs(None, art=configured(art, written), read_files=True)
    [file] = (await catalog.releases(DEMO)).files[Version("1.0")]
    wheel = f"/api/pypi/{REPO}/packages/packages/aa/{NAME}"
    assert file.url == written + wheel
    wanted = Candidate(DEMO, file.version, file, (file,))
    assert await catalog.dependencies(wanted) is None
    # The page, the metadata file and then the wheel itself were asked for,
    # each with the credentials.
    assert [request.url.path for request in asked] == [
        f"/api/pypi/{REPO}/simple/demo/",
        f"{wheel}.metadata",
        wheel,
    ]
    assert {request.url.host for request in asked} == {HOST}
    assert {request.headers["Authorization"] for request in asked} == {CREDENTIALS}


# -- a PyPI that cannot be reached ---------------------------------------------


async def test_pypi_is_not_asked_for_pages_any_more_once_three_did_not_reach_it(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("demo", *"abcdef"):
        pypi.add_wheel(name, "1.0")
    pypi.index_status.update({"*": 500, "demo": 200})
    pypi.unreachable.add(PYPI_HOST)
    catalog = catalogs(direct)
    assert await catalog.releases(DEMO)
    for name in names("abcde"):
        assert await catalog.releases(name) is UNAVAILABLE
    # For the rest of the run, whatever becomes of PyPI.
    pypi.unreachable.clear()
    assert await catalog.releases(canonicalize_name("f")) is UNAVAILABLE
    # Each of the three was tried twice.
    assert [request.url.path for request in pypi.sent("GET", PYPI_SIMPLE)] == [
        "/simple/a/",
        "/simple/a/",
        "/simple/b/",
        "/simple/b/",
        "/simple/c/",
        "/simple/c/",
    ]
    assert catalogs.stats == {INDEX_UNAVAILABLE: 6}
    assert caplog.text.count("PyPI cannot be reached from here") == 1


@pytest.mark.parametrize("status", [404, 200], ids=["HTTP 404", "a garbled page"])
async def test_an_answer_from_pypi_whatever_it_says_starts_the_count_afresh(
    pypi: FakePyPI, catalogs: Catalogs, status: int
) -> None:
    inside = pypi.pypi()

    async def odd_for_one(request: httpx.Request) -> httpx.Response:
        if "/odd/" not in request.url.path:
            return await inside.handle_async_request(request)
        # With status 200 this is a page, in a shape that nothing can read.
        return httpx.Response(status, json={}, headers={"Content-Type": JSON_TYPE})

    for name in ("demo", *"abcde"):
        pypi.add_wheel(name, "1.0")
    pypi.index_status.update({"*": 500, "demo": 200})
    client = new_client(transport=httpx.MockTransport(odd_for_one))
    direct = Http(client, retries=0, sleep=no_sleep)
    try:
        catalog = catalogs(direct)
        assert await catalog.releases(DEMO)
        pypi.unreachable.add(PYPI_HOST)
        for name in names("ab"):
            assert await catalog.releases(name) is UNAVAILABLE
        # PyPI has nothing to read for this one, and saying so is an answer.
        assert await catalog.releases(canonicalize_name("odd")) is UNAVAILABLE
        for name in names("cd"):
            assert await catalog.releases(name) is UNAVAILABLE
        pypi.unreachable.clear()
        assert await catalog.releases(canonicalize_name("e"))
    finally:
        await direct.aclose()
    assert catalogs.stats == {INDEX_UNAVAILABLE: 5, INDEX_FROM_PYPI: 1}


async def test_an_answer_that_was_under_way_does_not_bring_pypi_back(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    inside = pypi.pypi()
    asked = asyncio.Event()
    answer = asyncio.Event()

    async def slow_for_one(request: httpx.Request) -> httpx.Response:
        if "/slow/" not in request.url.path:
            return await inside.handle_async_request(request)
        asked.set()
        await answer.wait()
        return httpx.Response(404)

    for name in ("demo", *"abcd"):
        pypi.add_wheel(name, "1.0")
    pypi.index_status.update({"*": 500, "demo": 200})
    pypi.unreachable.add(PYPI_HOST)
    client = new_client(transport=httpx.MockTransport(slow_for_one))
    direct = Http(client, retries=0, sleep=no_sleep)
    try:
        catalog = catalogs(direct)
        assert await catalog.releases(DEMO)
        slow = asyncio.ensure_future(catalog.releases(canonicalize_name("slow")))
        await asked.wait()
        for name in names("abc"):
            assert await catalog.releases(name) is UNAVAILABLE
        answer.set()
        assert await slow is UNAVAILABLE
        pypi.unreachable.clear()
        assert await catalog.releases(canonicalize_name("d")) is UNAVAILABLE
    finally:
        await direct.aclose()
    assert not pypi.sent("GET", f"{PYPI_SIMPLE}/d/")


async def test_pypi_is_given_up_on_once_however_many_requests_were_under_way(
    pypi: FakePyPI, catalogs: Catalogs, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("demo", *"abcde"):
        pypi.add_wheel(name, "1.0")
    pypi.index_status.update({"*": 500, "demo": 200})
    pypi.unreachable.add(PYPI_HOST)
    way = Door(pypi.pypi())
    client = new_client(transport=httpx.MockTransport(way.handle))
    direct = Http(client, retries=0, sleep=no_sleep)
    try:
        catalog = catalogs(direct, lookups=5)
        assert await catalog.releases(DEMO)
        way.shut()
        loading = asyncio.gather(*map(catalog.releases, names("abcde")))
        await way.crowd(5)
        way.open()
        assert all(releases is UNAVAILABLE for releases in await loading)
    finally:
        await direct.aclose()
    # All five were under way before the first failed. Each was tried twice.
    assert len(pypi.sent("GET", PYPI_SIMPLE)) == 10
    assert caplog.text.count("PyPI cannot be reached from here") == 1


# -- an Artifactory that serves no index at all --------------------------------


@pytest.mark.parametrize("trouble", list(TROUBLES))
async def test_artifactory_is_given_up_on_when_it_serves_no_page_and_not_that_of_pip(
    pypi: FakePyPI, catalogs: Catalogs, trouble: str
) -> None:
    spoil(pypi, trouble, *"abcdef", "pip")
    catalog = catalogs(None)
    for name in names("abcd"):
        assert not await catalog.releases(name)
    with pytest.raises(ArtifactoryError) as failure:
        await catalog.releases(canonicalize_name("e"))
    message = str(failure.value)
    assert "5 project pages failed and none was served" in message
    assert f"the last with: {said(trouble, 'e')}" in message
    assert f"({PAGES}e/)" in message
    assert "The page of pip, which every index has, failed as well" in message
    assert f"failed as well: {said(trouble, 'pip')}" in message
    assert "takes the Deploy/Cache permission" in message
    assert pages_asked(pypi) == [*"abcde", "pip"]
    # That is settled. The next page that fails says so again, without asking.
    with pytest.raises(ArtifactoryError, match="6 project pages failed"):
        await catalog.releases(canonicalize_name("f"))
    assert pages_asked(pypi) == [*"abcde", "pip", "f"]
    assert catalogs.stats == {INDEX_UNAVAILABLE: 4}


async def test_projects_that_artifactory_does_not_have_do_not_mean_that_it_serves_none(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.add_wheel("pip", "26.0")
    pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None)
    for name in names("abcdefgh"):
        assert await catalog.releases(name) is EMPTY
    assert await catalog.releases(DEMO)
    # The fifth failure in a row made the catalog ask, once and for all.
    assert pages_asked(pypi) == [*"abcde", "pip", *"fgh", "demo"]
    assert catalogs.stats == {INDEX_UNAVAILABLE: 8}


async def test_failures_that_are_answered_before_the_first_good_page_are_no_error(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    pypi.add_wheel("pip", "26.0")
    pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None, lookups=12)
    door.shut("/demo/")
    good = asyncio.ensure_future(catalog.releases(DEMO))
    await door.crowd(1)
    absent = await asyncio.gather(*map(catalog.releases, names("abcdefg")))
    assert all(releases is EMPTY for releases in absent)
    door.open()
    assert (await good).versions == (Version("1.0"),)
    assert catalogs.stats == {INDEX_UNAVAILABLE: 7}


async def test_the_page_of_pip_is_asked_for_once_however_many_failures_wait_for_it(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    pypi.add_wheel("pip", "26.0")
    catalog = catalogs(None, lookups=12)
    door.shut("/pip/")
    loading = asyncio.gather(*map(catalog.releases, names("abcdefg")))
    await door.crowd(1)
    await settle()
    door.open()
    assert all(releases is EMPTY for releases in await loading)
    assert pages_asked(pypi).count("pip") == 1


async def test_every_failure_that_waited_for_the_page_of_pip_ends_in_the_same_error(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    catalog = catalogs(None, lookups=12)
    door.shut("/pip/")
    loading = asyncio.gather(
        *map(catalog.releases, names("abcdefg")), return_exceptions=True
    )
    await door.crowd(1)
    await settle()
    door.open()
    answers = await loading
    assert all(answer is EMPTY for answer in answers[:4])
    assert [type(answer) for answer in answers[4:]] == [ArtifactoryError] * 3
    assert all("7 project pages failed" in str(answer) for answer in answers[4:])
    assert pages_asked(pypi).count("pip") == 1


async def test_a_page_that_is_served_while_that_of_pip_is_waited_for_is_proof_enough(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None, lookups=12)
    door.shut("/pip/")
    absent = asyncio.gather(*map(catalog.releases, names("abcde")))
    await door.crowd(1)
    assert await catalog.releases(DEMO)
    # Artifactory does not have pip either, which no longer matters.
    door.open()
    assert all(releases is EMPTY for releases in await absent)
    assert await catalog.releases(canonicalize_name("f")) is EMPTY


async def test_the_page_of_pip_is_asked_for_in_the_place_of_the_page_that_failed(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    pypi.add_wheel("pip", "26.0")
    catalog = catalogs(None, lookups=1)
    door.shut("/pip/")
    loading = asyncio.gather(*map(catalog.releases, names("abcdefg")))
    await door.crowd(1)
    await settle()
    # No more requests are under way than there may be: the rest wait their turn.
    assert pages_asked(pypi) == [*"abcde"]
    door.open()
    assert all(releases is EMPTY for releases in await loading)
    assert pages_asked(pypi) == [*"abcde", "pip", *"fg"]


async def test_pages_read_from_pypi_do_not_show_that_artifactory_serves_its_index(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    for name in "abcde":
        pypi.add_wheel(name, "1.0")
    pypi.index_status["*"] = 500
    catalog = catalogs(direct)
    for name in names("abcd"):
        assert await catalog.releases(name)
    with pytest.raises(ArtifactoryError, match="does not serve its index"):
        await catalog.releases(canonicalize_name("e"))
    assert catalogs.stats == {INDEX_FROM_PYPI: 4}


async def test_a_sign_in_page_for_every_project_does_not_pass_for_an_index(
    pypi: FakePyPI, door: Door, catalogs: Catalogs, direct: Http
) -> None:
    for name in "abcde":
        pypi.add_wheel(name, "1.0")
    door.inside = httpx.MockTransport(lambda _: httpx.Response(200, html=SIGN_IN))
    catalog = catalogs(direct)
    for name in names("abcd"):
        releases = await catalog.releases(name)
        # A page came and was read. That it lists nothing is its answer.
        assert not releases
        assert releases is not UNAVAILABLE
    with pytest.raises(ArtifactoryError) as failure:
        await catalog.releases(canonicalize_name("e"))
    message = str(failure.value)
    assert f"the last with: a page that lists no file ({PAGES}e/)" in message
    assert "failed as well: a page that lists no file." in message
    assert not catalogs.stats
    assert not pypi.sent("GET", PYPI_SIMPLE)


@pytest.mark.parametrize("status", [404, 500])
async def test_after_one_page_was_served_no_number_of_failures_is_an_error(
    pypi: FakePyPI, catalogs: Catalogs, status: int
) -> None:
    pypi.add_wheel("demo", "1.0")
    pypi.index_status.update({"*": status, "demo": 200})
    catalog = catalogs(None)
    for name in names("abcd"):
        assert not await catalog.releases(name)
    assert await catalog.releases(DEMO)
    for name in names("efghijkl"):
        assert not await catalog.releases(name)
    assert catalogs.stats == {INDEX_UNAVAILABLE: 12}
    assert "pip" not in pages_asked(pypi)


# -- dependencies --------------------------------------------------------------


async def test_what_a_file_depends_on_is_read_once(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.sidecars = True
    hosted = pypi.add_wheel(
        "demo", "1.0", requires=["other>=2"], requires_python=">=3.9"
    )
    catalog = catalogs(None)
    wanted = await candidate(catalog, hosted)
    first = await catalog.dependencies(wanted)
    assert first is not None
    assert first.requires == (Requirement("other>=2"),)
    assert str(first.requires_python) == ">=3.9"
    assert await catalog.dependencies(wanted) is first
    [request] = pypi.sent("GET", ".metadata")
    assert request.url == f"{hosted.artifactory_url}.metadata"


async def test_dependencies_that_many_ask_for_at_once_are_read_once(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.sidecars = True
    hosted = pypi.add_wheel("demo", "1.0", requires=["other"])
    catalog = catalogs(None)
    wanted = await candidate(catalog, hosted)
    answers = await asyncio.gather(*(catalog.dependencies(wanted) for _ in range(5)))
    assert answers[0] is not None
    assert all(answer is answers[0] for answer in answers)
    assert len(pypi.sent("GET", ".metadata")) == 1


async def test_dependencies_are_kept_by_file_whatever_extras_are_asked_of_it(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.sidecars = True
    hosted = pypi.add_wheel("demo", "1.0", requires=['other; extra == "more"'])
    catalog = catalogs(None)
    plain = await candidate(catalog, hosted)
    with_extra = replace(plain, extras=frozenset({canonicalize_name("more")}))
    found = await catalog.dependencies(plain)
    assert found is not None
    assert await catalog.dependencies(with_extra) is found
    assert len(pypi.sent("GET", ".metadata")) == 1


async def test_a_file_that_no_source_tells_about_is_looked_into_once(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    hosted = pypi.add_wheel("demo", "1.0", requires=["other"])
    catalog = catalogs(None)
    wanted = await candidate(catalog, hosted)
    assert await catalog.dependencies(wanted) is None
    assert await catalog.dependencies(wanted) is None
    assert catalogs.stats == {UNREADABLE: 1}
    assert len(pypi.sent("GET", ".metadata")) == 1


async def test_pypi_is_asked_what_a_file_depends_on_where_artifactory_does_not_say(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    hosted = pypi.add_wheel("demo", "1.0", requires=["other"])
    catalog = catalogs(direct)
    found = await catalog.dependencies(await candidate(catalog, hosted))
    assert found is not None
    assert found.requires == (Requirement("other"),)
    assert [request.url for request in pypi.sent("GET", ".metadata")] == [
        f"{hosted.artifactory_url}.metadata",
        f"{hosted.pypi_url}.metadata",
    ]


@pytest.mark.parametrize("allowed", [False, True])
async def test_a_file_is_read_through_artifactory_only_where_that_is_allowed(
    pypi: FakePyPI, catalogs: Catalogs, *, allowed: bool
) -> None:
    hosted = pypi.add_wheel("demo", "1.0", requires=["other"])
    catalog = catalogs(None, read_files=allowed)
    found = await catalog.dependencies(await candidate(catalog, hosted))
    downloads = [
        request for request in pypi.requests if request.url == hosted.artifactory_url
    ]
    if allowed:
        assert found is not None
        assert found.requires == (Requirement("other"),)
        assert downloads
        assert catalogs.stats == {READ_THROUGH_ARTIFACTORY: 1}
    else:
        assert found is None
        assert not downloads
        assert catalogs.stats == {UNREADABLE: 1}


async def test_an_sdist_is_read_with_the_other_files_of_its_release_at_hand(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    pypi.add_wheel("demo", "1.0", requires=["other"])
    source = pypi.add_sdist("demo", "1.0", {"PKG-INFO": core_metadata("demo", "1.0")})
    catalog = catalogs(direct)
    found = await catalog.dependencies(await candidate(catalog, source))
    assert found is not None
    # Its own metadata does not settle the question; the wheel next to it does.
    assert found.requires == (Requirement("other"),)
    assert catalogs.stats == {FROM_SIBLING: 1}


# -- how much goes on at once --------------------------------------------------


async def test_no_more_pages_are_asked_for_at_once_than_the_limit_allows(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    names = [canonicalize_name(f"project{number}") for number in range(6)]
    for name in names:
        pypi.add_wheel(name, "1.0")
    catalog = catalogs(None, lookups=2)
    door.shut()
    loading = asyncio.gather(*(catalog.releases(name) for name in names))
    await door.crowd(2)
    await settle()
    assert door.waiting == 2
    door.open()
    assert all(await loading)
    assert door.most == 2


async def test_reading_dependencies_counts_against_the_same_limit(
    pypi: FakePyPI, door: Door, catalogs: Catalogs, state: State
) -> None:
    pypi.sidecars = True
    pypi.add_wheel("other", "1.0")
    hosted = [pypi.add_wheel("demo", f"{number}.0") for number in range(1, 5)]
    catalog = catalogs(None, lookups=2)
    wanted = [await candidate(catalog, file) for file in hosted]
    door.shut()
    page = asyncio.ensure_future(catalog.releases(OTHER))
    reading = asyncio.gather(*(catalog.dependencies(one) for one in wanted))
    await door.crowd(2)
    # The state answers in the order it was asked. A read that got past the
    # limit has looked into it by now, and is at the door after that.
    await state.get_metadata("")
    await settle()
    assert door.waiting == 2
    door.open()
    assert await page
    assert None not in await reading
    assert door.most == 2


async def test_closing_the_catalog_stops_the_loads_that_are_still_running(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    pypi.sidecars = True
    pypi.add_wheel("other", "1.0")
    hosted = pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None)
    wanted = await candidate(catalog, hosted)
    door.shut()
    page = asyncio.ensure_future(catalog.releases(OTHER))
    record = asyncio.ensure_future(catalog.dependencies(wanted))
    await door.crowd(2)
    await catalog.aclose()
    assert door.waiting == 0
    with pytest.raises(asyncio.CancelledError):
        await page
    with pytest.raises(asyncio.CancelledError):
        await record


async def test_closing_the_catalog_stops_asking_for_the_page_of_pip(
    door: Door, catalogs: Catalogs
) -> None:
    catalog = catalogs(None, lookups=12)
    door.shut("/pip/")
    before = asyncio.all_tasks()
    loading = asyncio.gather(
        *map(catalog.releases, names("abcde")), return_exceptions=True
    )
    await door.crowd(1)
    await catalog.aclose()
    *absent, last = await loading
    assert all(releases is EMPTY for releases in absent)
    # The fifth failure in a row was waiting to hear whether Artifactory has pip.
    assert isinstance(last, asyncio.CancelledError)
    assert door.waiting == 0
    assert asyncio.all_tasks() == before


async def test_a_load_that_was_stopped_before_it_began_starts_when_asked_for() -> None:
    loads = 0

    async def load() -> str:
        nonlocal loads
        loads += 1
        return "value"

    memo: Memo[str, str] = Memo(10, len)
    caller = asyncio.ensure_future(memo.get("key", load))
    # The caller has put the load on the list. The load has not taken a step.
    await asyncio.sleep(0)
    await memo.aclose()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert loads == 0
    assert await memo.get("key", load) == "value"
    assert loads == 1


async def test_a_closed_catalog_loads_a_page_that_it_was_only_about_to_load(
    pypi: FakePyPI, catalogs: Catalogs
) -> None:
    pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None)
    caller = asyncio.ensure_future(catalog.releases(DEMO))
    await asyncio.sleep(0)
    await catalog.aclose()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert not pypi.requests
    assert (await catalog.releases(DEMO)).versions == (Version("1.0"),)
    assert pages_asked(pypi) == ["demo"]


async def test_a_caller_that_gives_up_does_not_stop_the_load_for_the_others(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None)
    door.shut()
    impatient = asyncio.ensure_future(catalog.releases(DEMO))
    patient = asyncio.ensure_future(catalog.releases(DEMO))
    await door.crowd(1)
    impatient.cancel()
    door.open()
    assert (await patient).versions == (Version("1.0"),)
    assert impatient.cancelled()
    assert pages_asked(pypi) == ["demo"]


async def test_a_page_is_kept_even_if_the_one_who_asked_for_it_gave_up(
    pypi: FakePyPI, door: Door, catalogs: Catalogs
) -> None:
    pypi.add_wheel("demo", "1.0")
    catalog = catalogs(None)
    door.shut()
    caller = asyncio.ensure_future(catalog.releases(DEMO))
    await door.crowd(1)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    door.open()
    assert (await catalog.releases(DEMO)).versions == (Version("1.0"),)
    assert pages_asked(pypi) == ["demo"]


async def test_a_load_that_fails_after_its_caller_gave_up_is_not_complained_about(
    pypi: FakePyPI, door: Door, catalogs: Catalogs, caplog: pytest.LogCaptureFixture
) -> None:
    pypi.index_status["demo"] = 401
    catalog = catalogs(None)
    door.shut()
    caller = asyncio.ensure_future(catalog.releases(DEMO))
    await door.crowd(1)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    door.open()
    await settle()
    assert door.waiting == 0
    gc.collect()
    # asyncio reports a failed task that nobody looked at when it is disposed of.
    assert "never retrieved" not in caplog.text
    # The failure was not kept either.
    with pytest.raises(ArtifactoryError):
        await catalog.releases(DEMO)
    assert pages_asked(pypi) == ["demo", "demo"]


# -- how much is kept ----------------------------------------------------------


async def test_the_page_used_longest_ago_makes_room_for_a_new_one(
    pypi: FakePyPI, catalogs: Catalogs, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A page weighs one more than the files it lists: there is room for two.
    monkeypatch.setattr("artiwarm.catalog.MAX_FILES", 4)
    first, second, third = (canonicalize_name(name) for name in "abc")
    for name in (first, second, third):
        pypi.add_wheel(name, "1.0")
    catalog = catalogs(None)
    await catalog.releases(first)
    await catalog.releases(second)
    await catalog.releases(first)
    await catalog.releases(third)
    await catalog.releases(first)
    await catalog.releases(third)
    assert pages_asked(pypi) == ["a", "b", "c"]
    await catalog.releases(second)
    assert pages_asked(pypi) == ["a", "b", "c", "b"]


@pytest.mark.parametrize("trouble", ["HTTP 404", "HTTP 500"])
async def test_a_project_without_a_page_is_counted_once_whatever_made_room_since(
    pypi: FakePyPI,
    catalogs: Catalogs,
    monkeypatch: pytest.MonkeyPatch,
    trouble: str,
) -> None:
    # There is room for one page with a file.
    monkeypatch.setattr("artiwarm.catalog.MAX_FILES", 2)
    spoil(pypi, trouble)
    pypi.add_wheel("other", "1.0")
    catalog = catalogs(None)
    first = await catalog.releases(DEMO)
    assert not first
    await catalog.releases(OTHER)
    assert await catalog.releases(DEMO) is first
    assert pages_asked(pypi) == ["demo", "other"]
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}


async def test_a_page_with_many_files_takes_the_room_of_several(
    pypi: FakePyPI, catalogs: Catalogs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.catalog.MAX_FILES", 6)
    small, little, large = (canonicalize_name(name) for name in "abc")
    pypi.add_wheel(small, "1.0")
    pypi.add_wheel(little, "1.0")
    for number in range(4):
        pypi.add_wheel(large, f"{number}.0")
    catalog = catalogs(None)
    await catalog.releases(small)
    await catalog.releases(little)
    await catalog.releases(large)
    await catalog.releases(large)
    assert pages_asked(pypi) == ["a", "b", "c"]
    await catalog.releases(little)
    await catalog.releases(small)
    assert pages_asked(pypi) == ["a", "b", "c", "b", "a"]


async def test_one_page_is_kept_however_large_it_is(
    pypi: FakePyPI, catalogs: Catalogs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.catalog.MAX_FILES", 1)
    for number in range(4):
        pypi.add_wheel("demo", f"{number}.0")
    catalog = catalogs(None)
    first = await catalog.releases(DEMO)
    assert await catalog.releases(DEMO) is first
    assert pages_asked(pypi) == ["demo"]


async def test_dependencies_that_made_room_for_others_come_from_the_state_file(
    pypi: FakePyPI, catalogs: Catalogs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.catalog.MAX_RECORDS", 1)
    pypi.sidecars = True
    old = pypi.add_wheel("demo", "1.0", requires=["other"])
    new = pypi.add_wheel("demo", "2.0")
    catalog = catalogs(None)
    wanted = await candidate(catalog, old)
    first = await catalog.dependencies(wanted)
    await catalog.dependencies(await candidate(catalog, new))
    again = await catalog.dependencies(wanted)
    assert again is not None
    assert again is not first
    assert again.requires == (Requirement("other"),)
    assert len(pypi.sent("GET", ".metadata")) == 2


# -- what went differently -----------------------------------------------------


def test_the_first_few_of_a_kind_are_logged_in_full_and_all_are_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="artiwarm.catalog")
    stats: Counter[str] = Counter()
    for number in range(1, 8):
        note(stats, "odd things", f"thing {number}")
    note(stats, "other things", "something else")
    assert stats == {"odd things": 7, "other things": 1}
    noted = [record for record in caplog.records if record.name == "artiwarm.catalog"]
    assert [(record.levelno, record.getMessage()) for record in noted] == [
        (logging.WARNING, "odd things: thing 1"),
        (logging.WARNING, "odd things: thing 2"),
        (logging.WARNING, "odd things: thing 3"),
        (logging.WARNING, "odd things: thing 4"),
        (logging.WARNING, "odd things: thing 5"),
        (logging.DEBUG, "odd things: thing 6"),
        (logging.DEBUG, "odd things: thing 7"),
        (logging.WARNING, "other things: something else"),
    ]
