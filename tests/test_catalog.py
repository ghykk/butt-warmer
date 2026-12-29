# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of the catalog: pages and dependency metadata, loaded once and kept."""

import asyncio
import gc
import logging
from collections import Counter
from collections.abc import AsyncGenerator
from dataclasses import replace
from pathlib import Path
from typing import Final

import httpx
import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from artiwarm.artifactory import Artifactory, ArtifactoryError
from artiwarm.catalog import INDEX_FROM_PYPI, INDEX_UNAVAILABLE, Catalog, note
from artiwarm.http import Http, new_client
from artiwarm.index import ACCEPT, DistFile, Releases
from artiwarm.metadata import FROM_SIBLING, READ_THROUGH_ARTIFACTORY, UNREADABLE
from artiwarm.resolve import Candidate
from artiwarm.state import State
from tests.fake_artifactory import HOST, REPO, URL
from tests.fake_pypi import (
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
# The ways in which Artifactory does not give a page, and what the log calls each.
TROUBLES: Final = {
    "HTTP 404": "Artifactory answered HTTP 404",
    "HTTP 500": "Artifactory answered HTTP 500",
    "a garbled page": "unreadable index page for demo",
    "no connection": "ConnectError",
}
# Those that leave PyPI as a place to read the page from.
PASSING: Final = ["HTTP 500", "a garbled page", "no connection"]


async def no_sleep(_: float) -> None:
    """Return at once."""


async def settle() -> None:
    """Let every task run until it waits for an answer that the test holds back."""
    for _ in range(20):
        await asyncio.sleep(0)


class Door:
    """The way to the fake Artifactory, which a test can shut and watch.

    Attributes:
        waiting: How many requests have arrived and are not answered yet.
        most: The largest number that this ever was.
    """

    def __init__(self, inside: httpx.AsyncBaseTransport) -> None:
        self._inside = inside
        self._open = asyncio.Event()
        self._open.set()
        self._arrival = asyncio.Event()
        self.waiting = 0
        self.most = 0

    def shut(self) -> None:
        """Hold every request up from now on."""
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
            await self._open.wait()
            return await self._inside.handle_async_request(request)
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
        self, pypi: Http | None, *, lookups: int = 4, read_files: bool = False
    ) -> Catalog:
        catalog = Catalog(
            make_config(self._folder, lookups=lookups),
            self._art,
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
def pypi() -> FakePyPI:
    return FakePyPI()


@pytest.fixture
def door(pypi: FakePyPI) -> Door:
    return Door(pypi.artifactory())


@pytest.fixture
async def art(door: Door, tmp_path: Path) -> AsyncGenerator[Artifactory]:
    http = Http(new_client(transport=httpx.MockTransport(door.handle)), retries=0)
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


def spoil(pypi: FakePyPI, trouble: str, project: str = "demo") -> None:
    """Make Artifactory fail on a project's page; "*" is every project."""
    match trouble:
        case "no connection":
            pypi.unreachable.add(HOST)
        case "a garbled page":
            pypi.garbled.add(project)
        case _:
            pypi.index_status[project] = int(trouble.removeprefix("HTTP "))


def pages_asked(pypi: FakePyPI) -> list[str]:
    """Name the projects whose page Artifactory was asked for, in order."""
    return [request.url.path.split("/")[-2] for request in pypi.sent("GET", PAGES)]


def without_sizes(releases: Releases) -> list[DistFile]:
    return [
        replace(file, size=0)
        for version in releases.versions
        for file in releases.files[version]
    ]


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
    assert not releases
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
    hosted = pypi.add_wheel("demo", "1.0")
    spoil(pypi, trouble)
    releases = await catalogs(direct).releases(DEMO)
    assert [file.url for file in releases.files[Version("1.0")]] == [hosted.pypi_url]
    assert catalogs.stats == {INDEX_FROM_PYPI: 1}
    assert f"{INDEX_FROM_PYPI}: demo: {TROUBLES[trouble]}" in caplog.text
    [request] = pypi.sent("GET", PYPI_SIMPLE)
    assert request.url == f"{PYPI_SIMPLE}/demo/"
    assert request.headers["Accept"] == ACCEPT


@pytest.mark.parametrize("trouble", PASSING)
async def test_without_pypi_a_page_that_artifactory_fails_on_is_given_up(
    pypi: FakePyPI,
    catalogs: Catalogs,
    caplog: pytest.LogCaptureFixture,
    trouble: str,
) -> None:
    pypi.add_wheel("demo", "1.0")
    spoil(pypi, trouble)
    assert not await catalogs(None).releases(DEMO)
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}
    assert f"{INDEX_UNAVAILABLE}: demo: {TROUBLES[trouble]}" in caplog.text


async def test_a_page_that_pypi_cannot_be_reached_for_either_is_given_up(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    pypi.add_wheel("demo", "1.0")
    pypi.index_status["demo"] = 500
    pypi.unreachable.add(PYPI_HOST)
    assert not await catalogs(direct).releases(DEMO)
    assert catalogs.stats == {INDEX_UNAVAILABLE: 1}
    assert pypi.sent("GET", PYPI_SIMPLE)


async def test_a_page_that_pypi_does_not_have_either_is_given_up(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    pypi.index_status["demo"] = 500
    assert not await catalogs(direct).releases(DEMO)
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
        assert not await catalogs(garbling).releases(DEMO)
    finally:
        await garbling.aclose()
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


# -- an Artifactory that serves no index at all --------------------------------


@pytest.mark.parametrize("trouble", ["HTTP 404", "HTTP 500", "no connection"])
async def test_artifactory_is_given_up_on_when_none_of_its_first_pages_can_be_had(
    pypi: FakePyPI, catalogs: Catalogs, trouble: str
) -> None:
    spoil(pypi, trouble, "*")
    catalog = catalogs(None)
    for name in "abcd":
        assert not await catalog.releases(canonicalize_name(name))
    with pytest.raises(ArtifactoryError) as failure:
        await catalog.releases(canonicalize_name("e"))
    message = str(failure.value)
    assert "the first 5 project pages all failed" in message
    assert f"the last with: {TROUBLES[trouble]} ({PAGES}e/)" in message
    assert "takes the Deploy/Cache permission" in message
    assert catalogs.stats == {INDEX_UNAVAILABLE: 4}


async def test_pages_read_from_pypi_do_not_show_that_artifactory_serves_its_index(
    pypi: FakePyPI, catalogs: Catalogs, direct: Http
) -> None:
    for name in "abcde":
        pypi.add_wheel(name, "1.0")
    pypi.index_status["*"] = 500
    catalog = catalogs(direct)
    for name in "abcd":
        assert await catalog.releases(canonicalize_name(name))
    with pytest.raises(ArtifactoryError, match="does not serve its index"):
        await catalog.releases(canonicalize_name("e"))
    assert catalogs.stats == {INDEX_FROM_PYPI: 4}


@pytest.mark.parametrize("status", [404, 500])
async def test_after_one_page_was_served_no_number_of_failures_is_an_error(
    pypi: FakePyPI, catalogs: Catalogs, status: int
) -> None:
    pypi.add_wheel("demo", "1.0")
    pypi.index_status.update({"*": status, "demo": 200})
    catalog = catalogs(None)
    for name in "abcd":
        assert not await catalog.releases(canonicalize_name(name))
    assert await catalog.releases(DEMO)
    for name in "efghijkl":
        assert not await catalog.releases(canonicalize_name(name))
    assert catalogs.stats == {INDEX_UNAVAILABLE: 12}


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
