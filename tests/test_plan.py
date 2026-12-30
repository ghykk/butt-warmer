# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of the planner: the files that installing a tier's packages downloads."""

import asyncio
import bz2
import contextlib
import gzip
import html
import json
import lzma
import threading
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import httpx
import pytest
from packaging.requirements import Requirement
from typing_extensions import override

from artiwarm.artifactory import Artifactory, ArtifactoryError
from artiwarm.catalog import INDEX_FROM_PYPI, INDEX_UNAVAILABLE
from artiwarm.config import ArtifactoryConfig, SdistPolicy, Tier
from artiwarm.http import Credentials, Http, new_client
from artiwarm.metadata import BUILD_UNKNOWN, READ_THROUGH_ARTIFACTORY, UNREADABLE
from artiwarm.plan import (
    MAX_SYSTEMS,
    NO_SOLUTION,
    NOT_INSTALLABLE,
    SYSTEMS_LEFT_OUT,
    Item,
    Planner,
)
from artiwarm.resolve import Catalog, Need, Resolution, Selector, resolve
from artiwarm.state import State
from artiwarm.targets import Interpreter, System, SystemMarker
from tests.fake_artifactory import HOST, REPO, URL
from tests.fake_pypi import (
    FILES_HOST,
    LINUX,
    PYPI_HOST,
    FakePyPI,
    Hosted,
    core_metadata,
    make_config,
    make_tier,
    sdist,
    wheel,
    zip_sdist,
)

WINDOWS: Final = "windows-amd64"
MAC: Final = "macos-14-arm64"
PAGES: Final = f"{URL}/api/pypi/{REPO}/simple/"
# A requirement that only the first patch releases of Python 3.12 have.
BACKPORT: Final = 'backport; python_full_version < "3.12.5"'
# One that only the later ones have.
MODERN: Final = 'modern; python_full_version >= "3.12.5"'
# The markers of the two, for a requirement on any project.
EARLY: Final = 'python_full_version < "3.12.5"'
LATE: Final = 'python_full_version >= "3.12.5"'
# A condition on the release of the operating system, which no target tells.
FROM_20: Final = 'platform_release >= "20.0"'
# Where a page of Artifactory links a file as it comes: relative to the page.
RELATIVE: Final = "../../packages/packages/"
# What the client for Artifactory sends with every request in these tests,
# whichever host the request is for.
CREDENTIALS: Final = "Bearer secret"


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
    """

    link: Callable[[Hosted], str] | None = None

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
        return super()._entry(file, url, sidecars)


class Stuck:
    """Passes requests on to the fake Artifactory, except for pages it never sends.

    Attributes:
        projects: The projects whose page is asked for in vain.
    """

    def __init__(self, pypi: FakePyPI) -> None:
        self._pypi = pypi
        self._inside = pypi.artifactory()
        self._answered = asyncio.Event()
        self.projects: set[str] = set()

    async def answered(self, part: str) -> None:
        """Wait until Artifactory was asked for a URL that contains a text."""
        async with asyncio.timeout(10):
            while not self._pypi.sent("GET", part):
                self._answered.clear()
                await self._answered.wait()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.split("/")[-2] in self.projects:
            await asyncio.Event().wait()
        response = await self._inside.handle_async_request(request)
        self._answered.set()
        return response


class Planners:
    """Makes planners for the fake Artifactory, and closes them after the test."""

    def __init__(
        self, art: Artifactory, direct: Http, state: State, folder: Path
    ) -> None:
        self._art = art
        self._direct = direct
        self._state = state
        self._folder = folder
        self._made: list[Planner] = []

    def __call__(
        self,
        *,
        pypi: bool = True,
        read_files: bool = False,
        exclude: Sequence[str] = (),
        lookups: int = 4,
    ) -> Planner:
        """Return a planner.

        Args:
            pypi: Whether it may read from PyPI itself.
            read_files: Whether it may read files through Artifactory.
            exclude: Projects that are not to be cached.
            lookups: How many requests it may have under way at once.
        """
        planner = Planner(
            make_config(self._folder, lookups=lookups, exclude=exclude),
            self._art,
            self._state,
            self._direct if pypi else None,
            read_files=read_files,
        )
        self._made.append(planner)
        return planner

    async def aclose(self) -> None:
        for planner in self._made:
            await planner.aclose()


@pytest.fixture
def pypi() -> Linking:
    return Linking()


@pytest.fixture
def stuck(pypi: FakePyPI) -> Stuck:
    return Stuck(pypi)


@pytest.fixture
async def art(stuck: Stuck, tmp_path: Path) -> AsyncGenerator[Artifactory]:
    """Return the fake Artifactory, asked by a client that sends credentials."""
    transport = httpx.MockTransport(stuck.handle)
    http = Http(new_client(auth=Signing(), transport=transport), retries=0)
    yield Artifactory(make_config(tmp_path).artifactory, http)
    await http.aclose()


@pytest.fixture
async def direct(pypi: FakePyPI) -> AsyncGenerator[Http]:
    http = Http(new_client(transport=pypi.pypi()), retries=0)
    yield http
    await http.aclose()


@pytest.fixture
async def planners(
    art: Artifactory, direct: Http, state: State, tmp_path: Path
) -> AsyncGenerator[Planners]:
    planners = Planners(art, direct, state, tmp_path)
    yield planners
    await planners.aclose()


@pytest.fixture
def planner(planners: Planners) -> Planner:
    """Return a planner that may read from PyPI, but no file through Artifactory."""
    return planners()


@pytest.fixture
def resolved(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Return a list that fills with the projects of each resolution a planner wants."""
    asked: list[tuple[str, ...]] = []

    async def counted(
        roots: Sequence[Need], selector: Selector, catalog: Catalog
    ) -> Resolution:
        asked.append(tuple(need.project for need in roots))
        return await resolve(roots, selector, catalog)

    monkeypatch.setattr("artiwarm.plan.resolve", counted)
    return asked


@pytest.fixture
def searched(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Return a list that fills as a planner looks for one more system.

    It gets the number of machines that were planned by then, once for each
    search.
    """
    after: list[int] = []
    search = Interpreter.another_system

    def counted(
        self: Interpreter,
        markers: Iterable[SystemMarker],
        planned: Sequence[Interpreter],
    ) -> System | None:
        after.append(len(planned))
        return search(self, markers, planned)

    monkeypatch.setattr(Interpreter, "another_system", counted)
    return after


async def plan(planner: Planner, tier: Tier) -> list[Item]:
    return [item async for item in planner.plan(tier)]


async def files(planner: Planner, tier: Tier) -> list[str]:
    """Name the files of a tier's plan, in order."""
    return [item.filename for item in await plan(planner, tier)]


def source(
    name: str,
    version: str,
    *,
    requires: Sequence[str] = (),
    build: Sequence[str] | None = None,
) -> dict[str, bytes]:
    """Return the members of an sdist that says what it needs.

    Args:
        name: The distribution name.
        version: The version.
        requires: What installing it needs.
        build: What building it needs; None for an sdist without pyproject.toml.
    """
    info = core_metadata(name, version, requires=requires, metadata_version="2.2")
    members = {"PKG-INFO": info}
    if build is not None:
        table = f"[build-system]\nrequires = {json.dumps(list(build))}\n"
        members["pyproject.toml"] = table.encode()
    return members


def pages_asked(pypi: FakePyPI) -> list[str]:
    """Name the projects whose page Artifactory was asked for, in order."""
    return [request.url.path.split("/")[-2] for request in pypi.sent("GET", PAGES)]


def hosts_given_the_credentials(pypi: FakePyPI) -> set[str]:
    """Name the hosts that a request with the credentials for Artifactory went to."""
    return {
        request.url.host
        for request in pypi.requests
        if request.headers.get("Authorization") == CREDENTIALS
    }


# -- what is planned, and in which order ---------------------------------------


async def test_a_package_comes_first_and_what_it_depends_on_after_it(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0", requires=["lib>=1"])
    pypi.add_wheel("lib", "1.0")
    lib = pypi.add_wheel("lib", "2.0", requires=["base"])
    base = pypi.add_wheel("base", "1.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        lib.filename,
        base.filename,
    ]
    assert not planner.stats


async def test_a_file_that_several_packages_need_is_planned_once(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0", requires=["base"])
    tool = pypi.add_wheel("tool", "1.0", requires=["base"])
    base = pypi.add_wheel("base", "1.0")
    assert await files(planner, make_tier("app", "tool", "base")) == [
        app.filename,
        base.filename,
        tool.filename,
    ]


async def test_the_extras_that_are_asked_of_a_package_bring_what_they_need(
    pypi: FakePyPI, planner: Planner
) -> None:
    requires = ['speedup; extra == "fast"', 'docs; extra == "doc"', "base"]
    app = pypi.add_wheel("app", "1.0", requires=requires)
    base = pypi.add_wheel("base", "1.0")
    speedup = pypi.add_wheel("speedup", "1.0")
    pypi.add_wheel("docs", "1.0")
    assert await files(planner, make_tier("app[fast]")) == [
        app.filename,
        base.filename,
        speedup.filename,
    ]


@pytest.mark.parametrize("lookups", [1, 4])
async def test_packages_are_planned_in_the_order_of_the_tier(
    pypi: FakePyPI, planners: Planners, lookups: int
) -> None:
    names = ["delta", "alpha", "echo", "charlie", "bravo"]
    for name in names:
        pypi.add_wheel(name, "1.0")
    planned = await plan(planners(lookups=lookups), make_tier(*names))
    assert [item.project for item in planned] == names


async def test_requirements_files_come_before_single_packages(
    pypi: FakePyPI, planner: Planner
) -> None:
    for name in ("app", "first", "second"):
        pypi.add_wheel(name, "1.0")
    tier = make_tier("app", files={"one.txt": ["first"], "two.txt": ["second"]})
    assert [item.project for item in await plan(planner, tier)] == [
        "first",
        "second",
        "app",
    ]


async def test_the_requirements_of_one_file_are_installed_together(
    pypi: FakePyPI, planner: Planner
) -> None:
    old_app = pypi.add_wheel("app", "1.0", requires=["lib<2"])
    new_app = pypi.add_wheel("app", "2.0", requires=["lib>=2"])
    tool = pypi.add_wheel("tool", "1.0", requires=["lib<2"])
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    together = make_tier(files={"requirements.txt": ["app", "tool"]})
    assert await files(planner, together) == [
        old_app.filename,
        tool.filename,
        old_lib.filename,
    ]
    # Each on its own gets the newest that it can have.
    assert await files(planner, make_tier("app", "tool")) == [
        new_app.filename,
        new_lib.filename,
        tool.filename,
        old_lib.filename,
    ]
    assert not planner.stats


async def test_a_tier_without_packages_has_an_empty_plan(
    pypi: FakePyPI, planner: Planner
) -> None:
    assert await plan(planner, make_tier()) == []
    assert not pypi.requests


async def test_another_tier_is_planned_from_what_is_already_known(
    pypi: FakePyPI, planner: Planner
) -> None:
    pypi.add_wheel("app", "1.0", requires=["lib"])
    pypi.add_wheel("lib", "1.0")
    first = await plan(planner, make_tier("app", name="first"))
    asked = len(pypi.requests)
    second = await plan(planner, make_tier("lib", "app", name="second"))
    assert [(item.project, item.tier) for item in first] == [
        ("app", "first"),
        ("lib", "first"),
    ]
    assert [(item.project, item.tier) for item in second] == [
        ("lib", "second"),
        ("app", "second"),
    ]
    assert len(pypi.requests) == asked


# -- targets -------------------------------------------------------------------


async def test_every_target_gets_the_files_that_install_on_it(
    pypi: FakePyPI, planner: Planner
) -> None:
    requires = ['colorama; sys_platform == "win32"']
    for_linux = pypi.add_wheel(
        "fast", "1.0", tag="cp312-cp312-manylinux_2_28_x86_64", requires=requires
    )
    for_windows = pypi.add_wheel(
        "fast", "1.0", tag="cp312-cp312-win_amd64", requires=requires
    )
    pypi.add_wheel("fast", "1.0", tag="cp311-cp311-win_amd64", requires=requires)
    colorama = pypi.add_wheel("colorama", "0.4")
    assert await files(planner, make_tier("fast", platforms=(LINUX, WINDOWS))) == [
        for_linux.filename,
        for_windows.filename,
        colorama.filename,
    ]
    assert await files(planner, make_tier("fast")) == [for_linux.filename]


async def test_every_python_version_gets_the_files_that_install_on_it(
    pypi: FakePyPI, planner: Planner
) -> None:
    older = pypi.add_wheel("fast", "1.0", tag="cp311-cp311-manylinux_2_28_x86_64")
    newer = pypi.add_wheel("fast", "1.0", tag="cp312-cp312-manylinux_2_28_x86_64")
    pypi.add_wheel("fast", "1.0", tag="cp313-cp313-manylinux_2_28_x86_64")
    assert await files(planner, make_tier("fast", pythons=("3.12", "3.11"))) == [
        newer.filename,
        older.filename,
    ]


async def test_a_package_whose_marker_does_not_apply_on_a_target_is_left_out_there(
    pypi: FakePyPI, planner: Planner
) -> None:
    only_windows = pypi.add_wheel("pywin", "1.0")
    app = pypi.add_wheel("app", "1.0")
    seed = 'pywin; sys_platform == "win32"'
    assert await files(planner, make_tier(seed)) == []
    assert await files(planner, make_tier(files={"all.txt": ["app", seed]})) == [
        app.filename
    ]
    # It is not even looked for, and nothing is wrong with that.
    assert pages_asked(pypi) == ["app"]
    assert not planner.stats
    assert await files(planner, make_tier(seed, platforms=(LINUX, WINDOWS))) == [
        only_windows.filename
    ]


async def test_a_requirement_that_names_a_url_is_left_out(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0")
    pypi.add_wheel("elsewhere", "1.0")
    elsewhere = "elsewhere @ https://example.test/elsewhere-1.0-py3-none-any.whl"
    tier = make_tier(elsewhere, files={"requirements.txt": ["app", elsewhere]})
    assert await files(planner, tier) == [app.filename]
    assert pages_asked(pypi) == ["app"]


# -- patch releases of one Python ----------------------------------------------


async def test_a_marker_on_the_patch_release_gets_the_files_of_both_answers(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel(
        "app",
        "1.0",
        requires=[
            'modern; python_full_version >= "3.12.5"',
            'backport; python_full_version < "3.12.5"',
        ],
    )
    modern = pypi.add_wheel("modern", "1.0")
    backport = pypi.add_wheel("backport", "1.0")
    assert await files(planner, make_tier("app", pythons=("3.12",))) == [
        app.filename,
        modern.filename,
        backport.filename,
    ]
    assert await files(planner, make_tier("app", pythons=("3.12.4",))) == [
        app.filename,
        backport.filename,
    ]
    assert await files(planner, make_tier("app", pythons=("3.12.5",))) == [
        app.filename,
        modern.filename,
    ]


@pytest.mark.parametrize("python", ["3.12", "3.12.4"])
async def test_a_marker_on_a_package_itself_is_decided_per_patch_release(
    pypi: FakePyPI, planner: Planner, python: str
) -> None:
    backport = pypi.add_wheel("backport", "1.0")
    app = pypi.add_wheel("app", "1.0")
    alone = make_tier(BACKPORT, pythons=(python,))
    assert await files(planner, alone) == [backport.filename]
    together = make_tier(files={"all.txt": ["app", BACKPORT]}, pythons=(python,))
    assert await files(planner, together) == [app.filename, backport.filename]
    assert not planner.stats


async def test_lines_of_which_every_patch_release_keeps_another_are_all_planned(
    pypi: FakePyPI, planner: Planner
) -> None:
    modern = pypi.add_wheel("modern", "1.0")
    backport = pypi.add_wheel("backport", "1.0")
    # One line each: the number of lines does not tell the patch releases apart.
    tier = make_tier(files={"all.txt": [MODERN, BACKPORT]})
    assert await files(planner, tier) == [modern.filename, backport.filename]
    assert not planner.stats


async def test_a_package_of_the_later_patch_releases_without_any_file_is_counted(
    planner: Planner,
) -> None:
    # The first patch release, which is planned for last, does not ask for it.
    assert await files(planner, make_tier(MODERN)) == []
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_a_release_that_needs_a_later_patch_release_gets_an_older_one_too(
    pypi: FakePyPI, planner: Planner
) -> None:
    old = pypi.add_wheel("app", "1.0")
    new = pypi.add_wheel("app", "2.0", requires_python=">=3.12.3")
    assert await files(planner, make_tier("app")) == [new.filename, old.filename]
    assert not planner.stats


async def test_a_package_that_the_first_patch_release_cannot_have_is_no_trouble(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0", requires_python=">=3.12.3")
    assert await files(planner, make_tier("app")) == [app.filename]
    assert not planner.stats


async def test_a_package_that_only_the_first_patch_releases_can_have_is_planned(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0", requires_python="<3.12.3")
    assert await files(planner, make_tier("app")) == [app.filename]
    assert not planner.stats


async def test_a_package_that_no_patch_release_can_have_is_counted_once(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The first patch releases may have it, and it does not install on Linux.
    pypi.add_wheel("app", "1.0", tag="cp312-cp312-win_amd64", requires_python="<3.12.3")
    assert await files(planner, make_tier("app", sdist=SdistPolicy.NEVER)) == []
    assert planner.stats == {NOT_INSTALLABLE: 1}


async def test_a_line_that_the_later_patch_releases_cannot_have_as_they_ask_is_counted(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    # The later patch releases ask for a maker below 2 and get nothing. The
    # maker that the first ones get is none that the later ones accept.
    maker = pypi.add_wheel("maker", "2.0")
    tier = make_tier(files={"all.txt": [f"maker<2; {LATE}", f"maker>=2; {EARLY}"]})
    assert await files(planner, tier) == [maker.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1}
    assert f"{NOT_INSTALLABLE}: all.txt on py3.12/{LINUX}" in caplog.messages


async def test_a_line_that_the_first_patch_releases_cannot_have_as_they_ask_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    maker = pypi.add_wheel("maker", "2.0")
    tier = make_tier(files={"all.txt": [f"maker>=2; {LATE}", f"maker<2; {EARLY}"]})
    assert await files(planner, tier) == [maker.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1}


@pytest.mark.parametrize("requires_python", ["<3.12.3", ">=3.12.3"])
async def test_a_line_is_met_by_a_release_it_admits_that_only_other_patch_releases_get(
    pypi: FakePyPI, planner: Planner, requires_python: str
) -> None:
    # Whichever patch releases cannot have maker 2.0 get nothing, and ask for
    # nothing that this release is not.
    maker = pypi.add_wheel("maker", "2.0", requires_python=requires_python)
    tier = make_tier(files={"all.txt": [f"maker<3; {LATE}", f"maker>=2; {EARLY}"]})
    assert await files(planner, tier) == [maker.filename]
    assert not planner.stats


async def test_a_line_is_not_met_by_what_other_patch_releases_get_of_another_project(
    pypi: FakePyPI, planner: Planner
) -> None:
    backport = pypi.add_wheel("backport", "1.0")
    tier = make_tier(files={"all.txt": [MODERN, BACKPORT]})
    assert await files(planner, tier) == [backport.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


@pytest.mark.parametrize("late", [["maker<3", "ghost"], ["ghost", "maker<3"]])
async def test_each_line_of_a_patch_release_that_gets_nothing_has_to_be_met_elsewhere(
    pypi: FakePyPI, planner: Planner, late: list[str]
) -> None:
    # The later patch releases cannot have maker 2.0, have no ghost and so
    # get nothing. What the first ones get meets one of their two lines.
    maker = pypi.add_wheel("maker", "2.0", requires_python="<3.12.3")
    lines = [*(f"{line}; {LATE}" for line in late), f"maker>=2; {EARLY}"]
    assert await files(planner, make_tier(files={"all.txt": lines})) == [maker.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


@pytest.mark.parametrize("versions", [("1.0", "2.0"), ("2.0", "1.0")])
async def test_a_line_is_met_by_any_of_the_releases_that_other_patch_releases_get(
    pypi: FakePyPI, planner: Planner, versions: tuple[str, str]
) -> None:
    # The first patch releases ask for two makers at once and get both, in
    # the order of their lines. The later ones can have neither, and ask for
    # nothing that maker 1.0 is not.
    for version in versions:
        pypi.add_wheel("maker", version, requires_python="<3.12.3")
    early = [f"maker=={version}; {EARLY}" for version in versions]
    tier = make_tier(files={"all.txt": [f"maker<2; {LATE}", *early]})
    assert await files(planner, tier) == [
        f"maker-{version}-py3-none-any.whl" for version in versions
    ]
    # What is counted is that the lines of the first ones do not fit together.
    assert planner.stats == {NO_SOLUTION: 1}


async def test_a_line_without_any_file_beside_one_that_has_is_counted_as_not_fitting(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0")
    tier = make_tier(files={"all.txt": ["app", "ghost"]})
    assert await files(planner, tier) == [app.filename]
    # The install got something on the patch release that lacks ghost, so it
    # is not said to have nothing to install there.
    assert planner.stats == {NO_SOLUTION: 1, INDEX_UNAVAILABLE: 1}


@pytest.mark.parametrize(
    ("marker", "times"),
    [('python_version >= "3.12"', 1), ('python_full_version >= "3.12.5"', 2)],
)
async def test_the_other_patch_release_is_only_planned_for_where_it_could_differ(
    pypi: FakePyPI,
    planners: Planners,
    monkeypatch: pytest.MonkeyPatch,
    marker: str,
    times: int,
) -> None:
    # No more than one page is kept in memory, so that every time the planner
    # works an install out shows in the requests.
    monkeypatch.setattr("artiwarm.catalog.MAX_FILES", 0)
    pypi.add_wheel("app", "1.0", requires=[f"lib; {marker}"])
    pypi.add_wheel("lib", "1.0")
    planned = await plan(planners(), make_tier("app"))
    assert [item.project for item in planned] == ["app", "lib"]
    assert pages_asked(pypi).count("app") == times


# -- releases of the operating system ------------------------------------------


async def test_requirements_for_one_release_of_the_system_and_for_the_others_are_apart(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    # No machine meets both conditions. Taken together they would fit no lib,
    # and app 1.0 would be planned in place of the release that pip installs.
    needs = ['lib<2; platform_release == "10"', 'lib>=2; platform_release != "10"']
    app = pypi.add_wheel("app", "2.0", requires=needs)
    pypi.add_wheel("app", "1.0")
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    # A target does not tell the release, and where a system tells none
    # neither requirement applies. Then on another release, then on 10.
    assert await files(planner, make_tier("app")) == [
        app.filename,
        new_lib.filename,
        old_lib.filename,
    ]
    assert resolved == [("app",), ("app",), ("app",)]
    assert not planner.stats


@pytest.mark.parametrize("older", [True, False])
async def test_requirements_for_some_releases_and_for_those_before_them_are_apart(
    pypi: FakePyPI, planner: Planner, *, older: bool
) -> None:
    # No release is both one of the two and before 10. A release that is
    # tried for those before 10 must not be found in the list either, as "0"
    # is: then app 2.0 would fit nowhere.
    needs = ['lib<2; platform_release in "10 11"', 'lib>=2; platform_release < "10"']
    app = pypi.add_wheel("app", "2.0", requires=needs)
    if older:
        pypi.add_wheel("app", "1.0")
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        old_lib.filename,
        new_lib.filename,
    ]
    assert not planner.stats


@pytest.mark.parametrize(
    "within", ['platform_release == "23.*"', 'platform_release ~= "23.0"']
)
async def test_what_a_release_behind_a_range_of_releases_gets_is_planned(
    pypi: FakePyPI, planner: Planner, within: str
) -> None:
    # As macOS 14 has them: lib before 2 there, and any lib from 14.4 on.
    needs = [f"lib<2; {within}", 'lib; platform_release >= "23.4"']
    app = pypi.add_wheel("app", "1.0", requires=needs)
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    assert await files(planner, make_tier("app", platforms=(MAC,))) == [
        app.filename,
        new_lib.filename,
        old_lib.filename,
    ]
    assert not planner.stats


async def test_a_requirement_from_after_a_release_that_is_no_final_one_is_planned(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The text with ".1" appended is no version at all.
    app = pypi.add_wheel(
        "app", "1.0", requires=['lib; platform_release > "20.0.post1"']
    )
    lib = pypi.add_wheel("lib", "1.0")
    assert await files(planner, make_tier("app")) == [app.filename, lib.filename]


async def test_thresholds_on_the_release_get_everything_behind_them_planned(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    # As pyobjc requires its frameworks: each from one release of macOS on.
    requires = [
        'cocoa; platform_release >= "9.0"',
        'metal; platform_release >= "15.0"',
        'vision; platform_release >= "17.0"',
        'coreml; platform_release >= "17"',
        'carbon; platform_release >= "9.0" and platform_release < "17.0"',
    ]
    pypi.add_wheel("app", "1.0", requires=requires)
    for name in ("cocoa", "metal", "vision", "coreml", "carbon"):
        pypi.add_wheel(name, "1.0")
    planned = await plan(planner, make_tier("app", platforms=(MAC,)))
    # After the system of the target the release above them all comes first.
    assert [item.project for item in planned] == [
        "app",
        "cocoa",
        "coreml",
        "metal",
        "vision",
        "carbon",
    ]
    # Four texts, three versions among them, and so four answers: before 9,
    # from 9, from 15 and from 17.
    assert len(resolved) == 4
    assert not planner.stats


async def test_a_marker_on_the_version_of_the_system_gets_both_answers_planned(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    requires = [
        'apt; "Ubuntu" in platform_version',
        'other; "Ubuntu" not in platform_version',
    ]
    pypi.add_wheel("app", "1.0", requires=requires)
    pypi.add_wheel("apt", "1.0")
    pypi.add_wheel("other", "1.0")
    planned = await plan(planner, make_tier("app"))
    assert [item.project for item in planned] == ["app", "other", "apt"]
    assert len(resolved) == 2


async def test_requirements_for_systems_that_two_texts_list_are_apart(
    pypi: FakePyPI, planner: Planner
) -> None:
    # An empty release is part of every text, so a machine that tells none meets
    # both conditions. Planned for that one alone, app 2.0 would be left out.
    needs = ['lib<2; platform_release in "aaa"', 'lib>=2; platform_release in "bbb"']
    app = pypi.add_wheel("app", "2.0", requires=needs)
    pypi.add_wheel("app", "1.0")
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    assert set(await files(planner, make_tier("app"))) >= {
        app.filename,
        old_lib.filename,
        new_lib.filename,
    }


@pytest.mark.parametrize("operator", [">=", "<", "==", "in"])
async def test_a_release_of_the_system_with_too_many_digits_does_not_end_the_plan(
    pypi: FakePyPI, planner: Planner, operator: str
) -> None:
    # Python refuses to read a number of so many digits.
    marker = f'platform_release {operator} "{"9" * 5000}"'
    app = pypi.add_wheel("app", "1.0", requires=[f"lib; {marker}", "other"])
    lib = pypi.add_wheel("lib", "1.0")
    other = pypi.add_wheel("other", "1.0")
    planned = await files(planner, make_tier("app"))
    assert set(planned) == {app.filename, lib.filename, other.filename}


@pytest.mark.parametrize(
    "marker", ['"Ubuntu" not in platform_version', 'platform_release not in "10 11"']
)
async def test_a_requirement_for_every_system_but_some_is_apart_from_the_others(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]], marker: str
) -> None:
    # Where the marker holds, app 2.0 fits no lib, and the release before it
    # is planned. Where it does not hold, app 2.0 is installed with lib 2.0,
    # and no second marker says so with a text of its own.
    app = pypi.add_wheel("app", "2.0", requires=[f"lib<2; {marker}", "lib>=2"])
    pypi.add_wheel("app", "1.0")
    pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    planned = await files(planner, make_tier("app"))
    assert app.filename in planned
    assert new_lib.filename in planned
    assert len(resolved) == 2


async def test_markers_on_the_release_and_on_the_version_get_every_pair_planned(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    on_ubuntu = '"Ubuntu" in platform_version'
    requires = [
        'kernel; platform_release >= "5.4"',
        f"apt; {on_ubuntu}",
        f'both; platform_release >= "5.4" and {on_ubuntu}',
        'neither; platform_release < "5.4" and "Ubuntu" not in platform_version',
    ]
    pypi.add_wheel("app", "1.0", requires=requires)
    for name in ("kernel", "apt", "both", "neither"):
        pypi.add_wheel(name, "1.0")
    planned = await plan(planner, make_tier("app"))
    assert [item.project for item in planned] == [
        "app",
        "neither",
        "kernel",
        "apt",
        "both",
    ]
    # Without a release or a version, with a release before 5.4, with one
    # from 5.4 on, with the version alone, and with both.
    assert len(resolved) == 5
    assert not planner.stats


async def test_what_waits_for_the_release_or_the_version_alone_comes_before_pairs(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    # A pair for each of twenty releases with the one version takes more
    # systems than there may be. Each package needs one of the two alone.
    count = 20
    requires = [*one_for_each_release(count), 'apt; "Ubuntu" in platform_version']
    pypi.add_wheel("app", "1.0", requires=requires)
    names = ["apt", *(f"part{number}" for number in range(1, count + 1))]
    for name in names:
        pypi.add_wheel(name, "1.0")
    planned = await plan(planner, make_tier("app"))
    assert sorted(item.project for item in planned) == sorted(["app", *names])
    assert len(resolved) == MAX_SYSTEMS
    assert planner.stats == {SYSTEMS_LEFT_OUT: 1}


async def test_a_marker_on_the_system_is_decided_for_the_extras_that_are_asked_for(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    requires = [f'speedup; extra == "fast" and {FROM_20}', "base"]
    app = pypi.add_wheel("app", "1.0", requires=requires)
    base = pypi.add_wheel("base", "1.0")
    speedup = pypi.add_wheel("speedup", "1.0")
    # Without the extra, no release of the system brings the requirement.
    assert await files(planner, make_tier("app")) == [app.filename, base.filename]
    assert len(resolved) == 1
    assert await files(planner, make_tier("app[fast]")) == [
        app.filename,
        base.filename,
        speedup.filename,
    ]
    assert len(resolved) == 3


async def test_a_line_of_a_requirements_file_for_some_releases_of_the_system_is_planned(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    app = pypi.add_wheel("app", "1.0")
    legacy = pypi.add_wheel("legacy", "1.0")
    tier = make_tier(files={"all.txt": ["app", 'legacy; platform_release < "20.0"']})
    assert await files(planner, tier) == [app.filename, legacy.filename]
    assert resolved == [("app",), ("app", "legacy")]
    assert not planner.stats


async def test_a_package_that_only_some_releases_of_the_system_ask_for_is_planned(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    legacy = pypi.add_wheel("legacy", "1.0")
    assert await files(planner, make_tier(f"legacy; {FROM_20}")) == [legacy.filename]
    # Where the system tells no release there is nothing to resolve.
    assert resolved == [("legacy",)]
    assert not planner.stats


async def test_a_package_for_some_releases_of_the_system_without_any_file_is_counted(
    planner: Planner,
) -> None:
    assert await files(planner, make_tier(f"ghost; {FROM_20}")) == []
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_what_building_an_sdist_needs_on_some_releases_of_the_system_is_planned(
    pypi: FakePyPI, planner: Planner
) -> None:
    build = ["maker", 'shim; platform_release < "20.0"']
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    maker = pypi.add_wheel("maker", "1.0")
    shim = pypi.add_wheel("shim", "1.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        maker.filename,
        shim.filename,
    ]
    assert not planner.stats


async def test_an_sdist_that_only_some_releases_of_the_system_need_anything_to_build(
    pypi: FakePyPI, planner: Planner
) -> None:
    # Where the system tells no release, building it takes nothing at all.
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=[f"shim; {FROM_20}"]))
    shim = pypi.add_wheel("shim", "1.0")
    assert await files(planner, make_tier("app")) == [app.filename, shim.filename]
    assert not planner.stats


async def test_a_marker_on_the_system_inside_a_build_environment_is_decided_too(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker"]))
    maker = pypi.add_wheel("maker", "1.0", requires=[f"shim; {FROM_20}"])
    shim = pypi.add_wheel("shim", "1.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        maker.filename,
        shim.filename,
    ]


async def test_a_build_requirement_that_no_release_of_the_system_has_is_counted(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    # Where the system tells no release the sdist is built with nothing.
    build = [f"ghost; {FROM_20}"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    assert await files(planner, make_tier("app")) == [app.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}
    said = f"what building {app.filename} needs, on py3.12/{LINUX}"
    assert f"{NOT_INSTALLABLE}: {said}" in caplog.messages


async def test_whether_build_requirements_fit_is_said_by_the_system_planned_first(
    pypi: FakePyPI, planner: Planner
) -> None:
    build = ["maker>=2", 'maker<2; platform_release == "10"']
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    old = pypi.add_wheel("maker", "1.0")
    new = pypi.add_wheel("maker", "2.0")
    # On release 10 the two do not fit, and the newest of each is planned.
    assert await files(planner, make_tier("app")) == [
        app.filename,
        new.filename,
        old.filename,
    ]
    assert not planner.stats


async def test_each_of_several_releases_is_planned_on_every_system_that_matters(
    pypi: FakePyPI, planner: Planner
) -> None:
    newest = pypi.add_wheel("app", "2.0", requires=[f"modern; {FROM_20}"])
    before = pypi.add_wheel("app", "1.0", requires=[f"backport; {FROM_20}"])
    pypi.add_wheel("app", "0.9", requires=[f"ancient; {FROM_20}"])
    modern = pypi.add_wheel("modern", "1.0")
    backport = pypi.add_wheel("backport", "1.0")
    pypi.add_wheel("ancient", "1.0")
    assert await files(planner, make_tier("app", latest=2)) == [
        newest.filename,
        before.filename,
        modern.filename,
        backport.filename,
    ]


async def test_markers_on_the_patch_release_and_on_the_system_get_four_machines(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    late, early = 'python_full_version >= "3.12.5"', 'python_full_version < "3.12.5"'
    ubuntu, other = '"Ubuntu" in platform_version', '"Ubuntu" not in platform_version'
    names = {
        "late.other": f"{late} and {other}",
        "late.ubuntu": f"{late} and {ubuntu}",
        "early.other": f"{early} and {other}",
        "early.ubuntu": f"{early} and {ubuntu}",
    }
    requires = [f"{name}; {marker}" for name, marker in names.items()]
    pypi.add_wheel("app", "1.0", requires=requires)
    for name in names:
        pypi.add_wheel(name.replace(".", "_"), "1.0")
    planned = await plan(planner, make_tier("app"))
    assert [item.project for item in planned] == [
        "app",
        "late-other",
        "late-ubuntu",
        "early-other",
        "early-ubuntu",
    ]
    assert len(resolved) == 4
    assert not planner.stats
    # On a target with a patch number there are the two systems.
    exact = await plan(planner, make_tier("app", pythons=("3.12.4",)))
    assert [item.project for item in exact] == ["app", "early-other", "early-ubuntu"]
    assert len(resolved) == 6


async def test_what_only_another_system_shows_of_the_patch_release_is_planned_as_well(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    # Where the system tells no release, every patch release gets the same.
    requires = [
        f'backport; python_full_version < "3.12.5" and {FROM_20}',
        f'modern; python_full_version >= "3.12.5" and {FROM_20}',
    ]
    app = pypi.add_wheel("app", "1.0", requires=requires)
    backport = pypi.add_wheel("backport", "1.0")
    modern = pypi.add_wheel("modern", "1.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        modern.filename,
        backport.filename,
    ]
    # Both patch releases, each without a release of the system and from 20 on.
    assert len(resolved) == 4


async def test_a_line_for_some_patch_releases_on_some_releases_of_the_system_is_planned(
    pypi: FakePyPI, planner: Planner
) -> None:
    backport = pypi.add_wheel("backport", "1.0")
    seed = f'backport; python_full_version < "3.12.5" and {FROM_20}'
    assert await files(planner, make_tier(seed)) == [backport.filename]
    assert not planner.stats


async def test_requirements_that_do_not_fit_on_one_release_of_the_system_are_counted(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    requires = ['lib<2; platform_release == "10"', "lib>=2"]
    app = pypi.add_wheel("app", "1.0", requires=requires)
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    # What fits everywhere else, and for release 10 the newest of each.
    assert await files(planner, make_tier("app")) == [
        app.filename,
        new_lib.filename,
        old_lib.filename,
    ]
    assert planner.stats == {NO_SOLUTION: 1}
    assert f"{NO_SOLUTION}: app on py3.12/{LINUX}" in caplog.messages


async def test_releases_that_do_not_fit_are_counted_for_the_system_that_has_the_most(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The newest release does not fit on release 10 of the system, where the
    # search goes back to the one before it, which does. The two older ones
    # do not fit on release 11: there the second install finds none that fits.
    for version, release in (("3.0", "10"), ("2.0", "11"), ("1.0", "11")):
        clash = f'lib<2; platform_release == "{release}"'
        pypi.add_wheel("app", version, requires=[clash, "lib>=2"])
    pypi.add_wheel("lib", "1.0")
    pypi.add_wheel("lib", "2.0")
    await files(planner, make_tier("app", latest=2))
    assert planner.stats == {NO_SOLUTION: 1}
    # Of the two older ones alone, neither install fits on release 11.
    await files(planner, make_tier("app<3", latest=2))
    assert planner.stats == {NO_SOLUTION: 3}


async def test_an_install_that_fits_on_neither_of_two_systems_is_counted_once(
    pypi: FakePyPI, planner: Planner
) -> None:
    # A machine has one release: what does not fit on two of them is one
    # install that does not fit, not two.
    requires = [
        f'lib{wanted}; platform_release == "{release}"'
        for release in ("10", "11")
        for wanted in ("<2", ">=2")
    ]
    pypi.add_wheel("app", "1.0", requires=requires)
    pypi.add_wheel("lib", "1.0")
    pypi.add_wheel("lib", "2.0")
    assert len(await files(planner, make_tier("app"))) == 3
    assert planner.stats == {NO_SOLUTION: 1}


async def test_an_install_that_does_not_fit_on_a_system_planned_before_another_counts(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    # It fits on release 11, which is planned after release 10.
    requires = [
        'lib<2; platform_release == "10"',
        "lib>=2",
        'other; platform_release == "11"',
    ]
    pypi.add_wheel("app", "1.0", requires=requires)
    pypi.add_wheel("lib", "1.0")
    pypi.add_wheel("lib", "2.0")
    pypi.add_wheel("other", "1.0")
    planned = await plan(planner, make_tier("app"))
    assert [item.project for item in planned] == ["app", "lib", "lib", "other"]
    assert len(resolved) == 3
    assert planner.stats == {NO_SOLUTION: 1}


async def test_a_package_without_any_file_is_counted_whichever_system_asks_for_it(
    planner: Planner,
) -> None:
    # The system of the target asks for it, and the one planned after does not.
    seed = 'ghost; "x" not in platform_version'
    assert await files(planner, make_tier(seed)) == []
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_a_patch_release_that_matters_on_one_system_is_planned_for_them_all(
    pypi: FakePyPI, planner: Planner
) -> None:
    # On the system that is planned last there is nothing to install, and so
    # nothing there tells the patch releases apart.
    app = pypi.add_wheel("app", "1.0", requires=[BACKPORT])
    backport = pypi.add_wheel("backport", "1.0")
    seed = 'app; "x" not in platform_version'
    assert await files(planner, make_tier(seed)) == [app.filename, backport.filename]
    assert not planner.stats


async def test_systems_that_only_the_newest_patch_release_lacks_are_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The first patch releases need none of the parts on any system, so all
    # the systems that they tell apart are planned.
    count = MAX_SYSTEMS + 8
    requires = [
        f'{line} and python_full_version >= "3.12.5"'
        for line in one_for_each_release(count)
    ]
    pypi.add_wheel("app", "1.0", requires=[*requires, BACKPORT])
    pypi.add_wheel("backport", "1.0")
    for number in range(1, count + 1):
        pypi.add_wheel(f"part{number}", "1.0")
    planned = await plan(planner, make_tier("app"))
    assert planned[-1].project == "backport"
    assert len(planned) == MAX_SYSTEMS + 1
    assert planner.stats == {SYSTEMS_LEFT_OUT: 1}


@pytest.mark.parametrize(
    "marker",
    [
        # Another platform decides.
        f'sys_platform == "darwin" and {FROM_20}',
        f'sys_platform == "linux" or {FROM_20}',
        # No such comparison of two texts: needed on every system.
        'platform_version ~= "5"',
        # No text is below another.
        'platform_version < "5"',
        # A text that merely holds the name.
        'os_name != "platform_release"',
    ],
)
async def test_a_marker_that_every_system_decides_alike_takes_no_further_resolution(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]], marker: str
) -> None:
    pypi.add_wheel("app", "1.0", requires=[f"lib; {marker}"])
    pypi.add_wheel("lib", "1.0")
    await plan(planner, make_tier("app"))
    assert resolved == [("app",)]
    assert not planner.stats


async def test_a_marker_on_a_requirement_that_is_not_planned_tells_no_system_apart(
    pypi: FakePyPI, planners: Planners, resolved: list[tuple[str, ...]]
) -> None:
    app = pypi.add_wheel("app", "1.0")
    pypi.add_wheel("big", "1.0")
    elsewhere = "elsewhere @ https://example.test/elsewhere-1.0-py3-none-any.whl"
    lines = ["app", f"big; {FROM_20}", f"{elsewhere} ; {FROM_20}"]
    planner = planners(exclude=["big"])
    tier = make_tier(files={"all.txt": lines})
    assert await files(planner, tier) == [app.filename]
    assert resolved == [("app",)]


@pytest.mark.parametrize(
    ("marker", "times"),
    [
        ('sys_platform == "linux"', 1),
        ('python_version >= "3.12"', 1),
        ('python_full_version >= "3.12.5"', 2),
    ],
)
async def test_an_install_that_never_asks_for_the_system_is_resolved_as_before(
    pypi: FakePyPI,
    planner: Planner,
    resolved: list[tuple[str, ...]],
    marker: str,
    times: int,
) -> None:
    pypi.add_wheel("app", "1.0", requires=["base", f"lib; {marker}"])
    pypi.add_wheel("base", "1.0")
    pypi.add_wheel("lib", "1.0")
    tier = make_tier("app")
    await plan(planner, tier)
    # Once for each patch release that matters, on the system of the target.
    assert resolved == [("app",)] * times
    assert len(planner._selectors) == times
    [target] = tier.targets
    for interpreter in target.interpreters:
        assert interpreter._twins == {System(): interpreter}


async def test_an_install_that_never_asks_for_the_system_looks_for_no_other_one(
    pypi: FakePyPI, planner: Planner, searched: list[int]
) -> None:
    pypi.add_wheel("app", "1.0", requires=["base", BACKPORT])
    pypi.add_wheel("base", "1.0")
    pypi.add_wheel("backport", "1.0")
    assert len(await plan(planner, make_tier("app"))) == 3
    # Nothing is decided to find none, and nothing is waited for in its place.
    assert not searched
    # One that asks looks once more than it finds, and once on behalf of
    # the other patch release.
    pypi.add_wheel("tool", "1.0", requires=["base", f"lib; {FROM_20}"])
    pypi.add_wheel("lib", "1.0")
    assert len(await plan(planner, make_tier("tool"))) == 3
    assert searched == [1, 2, 2]
    # Not where the other patch release is planned anyway.
    pypi.add_wheel("kit", "1.0", requires=[BACKPORT, f"lib; {FROM_20}"])
    assert len(await plan(planner, make_tier("kit"))) == 3
    assert searched == [1, 2, 2, 1, 2, 1, 2]


def one_for_each_release(count: int) -> list[str]:
    """Require another package on each of some releases of the system."""
    return [
        f'part{number}; platform_release == "{number}"'
        for number in range(1, count + 1)
    ]


async def test_an_install_is_planned_on_as_many_systems_as_the_limit_allows(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    # One system that tells no release and one for each of the releases.
    requires = one_for_each_release(MAX_SYSTEMS - 1)
    pypi.add_wheel("app", "1.0", requires=requires)
    for number in range(1, MAX_SYSTEMS):
        pypi.add_wheel(f"part{number}", "1.0")
    planned = await plan(planner, make_tier("app"))
    assert len(planned) == MAX_SYSTEMS
    assert len(resolved) == MAX_SYSTEMS
    assert not planner.stats


async def test_systems_beyond_the_limit_are_left_out_and_the_install_is_counted(
    pypi: FakePyPI,
    planners: Planners,
    resolved: list[tuple[str, ...]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    count = MAX_SYSTEMS + 8
    pypi.add_wheel("app", "1.0", requires=one_for_each_release(count))
    for number in range(1, count + 1):
        pypi.add_wheel(f"part{number}", "1.0")
    tier = make_tier("app", "part1", platforms=(LINUX, WINDOWS))
    planner = planners()
    planned = await files(planner, tier)
    # The package itself and one more from each further system.
    assert len(planned) == MAX_SYSTEMS
    # On each platform: the limit for the one install, and once for the other.
    assert len(resolved) == 2 * (MAX_SYSTEMS + 1)
    assert planner.stats == {SYSTEMS_LEFT_OUT: 2}
    assert f"{SYSTEMS_LEFT_OUT}: app on py3.12/{LINUX}" in caplog.messages
    assert f"{SYSTEMS_LEFT_OUT}: app on py3.12/{WINDOWS}" in caplog.messages
    # No more is kept than was planned: a selector for each machine.
    assert len(planner._selectors) == 2 * MAX_SYSTEMS
    # Which systems are left out is the same on every run.
    again = planners()
    assert await files(again, tier) == planned
    assert again.stats == planner.stats


async def test_an_install_with_too_many_texts_is_planned_as_far_as_is_afforded(
    pypi: FakePyPI,
    planner: Planner,
    resolved: list[tuple[str, ...]],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Six comparisons for each system that is planned or tried, of which ten
    # are afforded: the fourth search is given up before it finds release 4.
    monkeypatch.setattr("artiwarm.targets.MAX_DECISIONS", 60)
    app = pypi.add_wheel("app", "1.0", requires=one_for_each_release(6))
    parts = [pypi.add_wheel(f"part{number}", "1.0") for number in range(1, 7)]
    assert await files(planner, make_tier("app")) == [
        app.filename,
        *(part.filename for part in parts[:3]),
    ]
    assert len(resolved) == 4
    # That there may be more is said.
    assert planner.stats == {SYSTEMS_LEFT_OUT: 1}
    assert f"{SYSTEMS_LEFT_OUT}: app on py3.12/{LINUX}" in caplog.messages
    assert len(planner._selectors) == 4


async def test_many_markers_that_every_system_decides_alike_are_counted_as_untried(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    # No release is two texts at once. To see that for all of them takes
    # more comparisons than one search makes.
    never = [
        f'never; platform_release == "a{number}" and platform_release == "b{number}"'
        for number in range(60)
    ]
    app = pypi.add_wheel("app", "1.0", requires=never)
    pypi.add_wheel("never", "1.0")
    assert await files(planner, make_tier("app")) == [app.filename]
    assert resolved == [("app",)]
    assert planner.stats == {SYSTEMS_LEFT_OUT: 1}


async def test_a_search_for_another_system_does_not_run_on_the_event_loop(
    pypi: FakePyPI, planner: Planner, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The package is installed on release 1 only. On every other system
    # nothing is resolved, and one search follows the other at once.
    pypi.add_wheel("app", "1.0", requires=one_for_each_release(6))
    for number in range(1, 7):
        pypi.add_wheel(f"part{number}", "1.0")
    threads: list[int] = []
    search = Interpreter.another_system

    def watched(
        self: Interpreter,
        markers: Iterable[SystemMarker],
        planned: Sequence[Interpreter],
    ) -> System | None:
        threads.append(threading.get_ident())
        return search(self, markers, planned)

    monkeypatch.setattr(Interpreter, "another_system", watched)
    planned = await plan(planner, make_tier('app; platform_release == "1"'))
    assert [item.project for item in planned] == ["app", "part1"]
    # One that finds each of the six releases, one that finds no further
    # one, and one on behalf of the other patch release.
    assert len(threads) == 8
    assert threading.get_ident() not in threads


async def test_installs_that_are_planned_at_once_share_the_systems_they_have_in_common(
    pypi: FakePyPI, planners: Planners
) -> None:
    names = [f"app{number}" for number in range(8)]
    for number, name in enumerate(names):
        requires = [f"lib{number % 2}; {FROM_20}", 'old; platform_release < "9.0"']
        pypi.add_wheel(name, "1.0", requires=requires)
    for name in ("lib0", "lib1", "old"):
        pypi.add_wheel(name, "1.0")
    together = planners(lookups=8)
    at_once = await files(together, make_tier(*names))
    one_by_one: list[str] = []
    for name in names:
        for filename in await files(planners(), make_tier(name)):
            if filename not in one_by_one:
                one_by_one.append(filename)
    assert at_once == one_by_one
    # The system of the target, one from release 20 on and one before 9.
    assert len(together._selectors) == 3
    assert not together.stats


# -- several releases ----------------------------------------------------------


async def test_the_newest_releases_are_planned_each_with_what_it_depends_on(
    pypi: FakePyPI, planner: Planner
) -> None:
    pypi.add_wheel("app", "1.0")
    middle = pypi.add_wheel("app", "2.0", requires=["lib<2"])
    newest = pypi.add_wheel("app", "3.0", requires=["lib>=2"])
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    assert await files(planner, make_tier("app", latest=2)) == [
        newest.filename,
        new_lib.filename,
        middle.filename,
        old_lib.filename,
    ]


async def test_only_single_packages_are_planned_in_several_releases(
    pypi: FakePyPI, planner: Planner
) -> None:
    for version in ("1.0", "2.0", "3.0"):
        pypi.add_wheel("app", version)
        pypi.add_wheel("tool", version)
    tier = make_tier("tool", files={"all.txt": ["app", "tool"]}, latest=3)
    assert await files(planner, tier) == [
        "app-3.0-py3-none-any.whl",
        "tool-3.0-py3-none-any.whl",
        "tool-2.0-py3-none-any.whl",
        "tool-1.0-py3-none-any.whl",
    ]


async def test_a_marker_in_any_of_the_releases_gets_the_other_patch_release_planned(
    pypi: FakePyPI, planner: Planner
) -> None:
    old = pypi.add_wheel("app", "1.0")
    new = pypi.add_wheel(
        "app", "2.0", requires=['backport; python_full_version < "3.12.5"']
    )
    backport = pypi.add_wheel("backport", "1.0")
    assert await files(planner, make_tier("app", latest=2)) == [
        new.filename,
        old.filename,
        backport.filename,
    ]


async def test_fewer_releases_than_asked_for_are_no_trouble(
    pypi: FakePyPI, planner: Planner
) -> None:
    old = pypi.add_wheel("app", "1.0")
    new = pypi.add_wheel("app", "2.0")
    assert await files(planner, make_tier("app", latest=5)) == [
        new.filename,
        old.filename,
    ]
    assert not planner.stats


async def test_the_releases_before_the_newest_keep_to_what_was_asked_for(
    pypi: FakePyPI, planner: Planner
) -> None:
    pypi.add_wheel("app", "1.0")
    old = pypi.add_wheel("app", "2.0")
    new = pypi.add_wheel("app", "2.1")
    pypi.add_wheel("app", "3.0")
    assert await files(planner, make_tier("app>=2,<3", latest=3)) == [
        new.filename,
        old.filename,
    ]


# -- projects that are not to be cached ----------------------------------------


async def test_an_excluded_project_is_neither_planned_nor_followed(
    pypi: FakePyPI, planners: Planners
) -> None:
    app = pypi.add_wheel("app", "1.0", requires=["Big_Thing", "lib"])
    lib = pypi.add_wheel("lib", "1.0")
    pypi.add_wheel("big_thing", "1.0", requires=["part"])
    pypi.add_wheel("part", "1.0")
    planner = planners(exclude=["Big.Thing"])
    tier = make_tier("big-thing", "app", files={"all.txt": ["big_thing"]})
    assert await files(planner, tier) == [app.filename, lib.filename]
    assert pages_asked(pypi) == ["app", "lib"]
    assert not planner.stats


# -- source distributions ------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (SdistPolicy.NEVER, ["both-1.0-py3-none-any.whl"]),
        (
            SdistPolicy.FALLBACK,
            [
                "both-1.0-py3-none-any.whl",
                "only-1.0.tar.gz",
                "maker-1.0-py3-none-any.whl",
            ],
        ),
        (
            SdistPolicy.ALWAYS,
            [
                "both-1.0-py3-none-any.whl",
                "both-1.0.tar.gz",
                "maker-1.0-py3-none-any.whl",
                "only-1.0.tar.gz",
            ],
        ),
    ],
)
async def test_sdists_are_planned_as_the_tier_wants_them(
    pypi: FakePyPI, planner: Planner, policy: SdistPolicy, expected: list[str]
) -> None:
    pypi.add_wheel("both", "1.0")
    pypi.add_sdist("both", "1.0", source("both", "1.0", build=["maker"]))
    pypi.add_sdist("only", "1.0", source("only", "1.0", build=["maker"]))
    pypi.add_wheel("maker", "1.0")
    pypi.add_sdist("maker", "1.0", source("maker", "1.0", build=[]))
    assert await files(planner, make_tier("both", "only", sdist=policy)) == expected


async def test_without_sdists_a_package_that_has_no_wheel_cannot_be_installed(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    pypi.add_sdist("only", "1.0", source("only", "1.0"))
    assert await files(planner, make_tier("only", sdist=SdistPolicy.NEVER)) == []
    assert planner.stats == {NOT_INSTALLABLE: 1}
    assert f"{NOT_INSTALLABLE}: only on py3.12/{LINUX}" in caplog.messages


async def test_with_sdists_always_wanted_those_of_dependencies_are_planned_too(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0", requires=["lib", "pure"])
    app_source = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker"]))
    lib = pypi.add_wheel("lib", "1.0")
    lib_source = pypi.add_sdist("lib", "1.0", source("lib", "1.0", build=["tools"]))
    wheel_only = pypi.add_wheel("pure", "1.0")
    maker = pypi.add_wheel("maker", "1.0")
    tools = pypi.add_wheel("tools", "1.0")
    assert await files(planner, make_tier("app", sdist=SdistPolicy.ALWAYS)) == [
        app.filename,
        lib.filename,
        wheel_only.filename,
        app_source.filename,
        lib_source.filename,
        maker.filename,
        tools.filename,
    ]


async def test_what_building_an_sdist_needs_is_read_from_its_pyproject_toml(
    pypi: FakePyPI, planner: Planner
) -> None:
    build = ["flit_core>=3,<4", "helper"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    flit = pypi.add_wheel("flit_core", "3.9")
    pypi.add_wheel("flit_core", "4.0")
    helper = pypi.add_wheel("helper", "1.0", requires=["part"])
    part = pypi.add_wheel("part", "1.0")
    pypi.add_wheel("setuptools", "75.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        flit.filename,
        helper.filename,
        part.filename,
    ]
    assert not planner.stats


@pytest.mark.parametrize(
    ("offered", "expected"),
    [
        (["75.0", "40.8.0"], ["app-1.0.tar.gz", "setuptools-75.0-py3-none-any.whl"]),
        (["40.7.0"], ["app-1.0.tar.gz"]),
    ],
)
async def test_an_sdist_that_does_not_say_what_building_it_needs_gets_setuptools(
    pypi: FakePyPI, planner: Planner, offered: list[str], expected: list[str]
) -> None:
    pypi.add_sdist("app", "1.0", source("app", "1.0"))
    for version in offered:
        pypi.add_wheel("setuptools", version)
    assert await files(planner, make_tier("app")) == expected


async def test_an_sdist_that_cannot_be_read_is_taken_to_need_setuptools(
    pypi: FakePyPI, planners: Planners
) -> None:
    pypi.sidecars = True
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["flit_core"]))
    setuptools = pypi.add_wheel("setuptools", "75.0")
    pypi.add_wheel("flit_core", "3.9")
    planner = planners(pypi=False)
    assert await files(planner, make_tier("app")) == [
        app.filename,
        setuptools.filename,
    ]
    assert planner.stats == {UNREADABLE: 1}


async def test_a_build_requirement_that_is_an_sdist_is_built_first(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["builder"]))
    builder = pypi.add_sdist(
        "builder", "1.0", source("builder", "1.0", requires=["part"], build=["core"])
    )
    part = pypi.add_wheel("part", "1.0")
    core = pypi.add_wheel("core", "1.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        builder.filename,
        part.filename,
        core.filename,
    ]


async def test_sdists_that_need_each_other_to_be_built_are_each_planned_once(
    pypi: FakePyPI, planner: Planner
) -> None:
    chicken = pypi.add_sdist("chicken", "1.0", source("chicken", "1.0", build=["egg"]))
    egg = pypi.add_sdist("egg", "1.0", source("egg", "1.0", build=["chicken"]))
    assert await files(planner, make_tier("chicken")) == [
        chicken.filename,
        egg.filename,
    ]
    assert await files(planner, make_tier("egg")) == [egg.filename, chicken.filename]


async def test_an_sdist_that_builds_itself_is_planned_once(
    pypi: FakePyPI, planner: Planner
) -> None:
    own = pypi.add_sdist("own", "1.0", source("own", "1.0", build=["own"]))
    assert await files(planner, make_tier("own")) == [own.filename]


@pytest.mark.parametrize(
    ("build", "exclude"),
    [
        # Unlike an sdist that says nothing, which is taken to need setuptools.
        ([], []),
        (["setuptools"], ["setuptools"]),
        (['wheel; python_version < "3"'], []),
    ],
)
async def test_an_sdist_may_need_nothing_that_is_planned_to_be_built(
    pypi: FakePyPI, planners: Planners, build: list[str], exclude: list[str]
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    pypi.add_wheel("setuptools", "75.0")
    pypi.add_wheel("wheel", "0.45")
    planner = planners(exclude=exclude)
    assert await files(planner, make_tier("app")) == [app.filename]
    assert pages_asked(pypi) == ["app"]
    assert not planner.stats


@pytest.mark.parametrize("python", ["3.12", "3.12.4"])
async def test_a_marker_on_what_building_an_sdist_needs_is_decided_per_patch_release(
    pypi: FakePyPI, planner: Planner, python: str
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker", BACKPORT]))
    maker = pypi.add_wheel("maker", "1.0")
    backport = pypi.add_wheel("backport", "1.0")
    assert await files(planner, make_tier("app", pythons=(python,))) == [
        app.filename,
        maker.filename,
        backport.filename,
    ]


@pytest.mark.parametrize("python", ["3.12", "3.12.4"])
async def test_what_only_the_first_patch_releases_need_to_build_an_sdist_is_planned(
    pypi: FakePyPI, planner: Planner, python: str
) -> None:
    # The newest patch release needs nothing at all to build it.
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=[BACKPORT]))
    backport = pypi.add_wheel("backport", "1.0")
    assert await files(planner, make_tier("app", pythons=(python,))) == [
        app.filename,
        backport.filename,
    ]
    assert not planner.stats


@pytest.mark.parametrize("python", ["3.12", "3.12.4"])
async def test_a_marker_inside_a_build_environment_is_decided_per_patch_release(
    pypi: FakePyPI, planner: Planner, python: str
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker"]))
    maker = pypi.add_wheel("maker", "1.0", requires=[BACKPORT])
    backport = pypi.add_wheel("backport", "1.0")
    assert await files(planner, make_tier("app", pythons=(python,))) == [
        app.filename,
        maker.filename,
        backport.filename,
    ]


async def test_every_release_of_an_sdist_is_built_with_what_it_says_it_needs(
    pypi: FakePyPI, planner: Planner
) -> None:
    old = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["flit"]))
    new = pypi.add_sdist("app", "2.0", source("app", "2.0", build=["hatch"]))
    flit = pypi.add_wheel("flit", "1.0")
    hatch = pypi.add_wheel("hatch", "1.0")
    assert await files(planner, make_tier("app", latest=2)) == [
        new.filename,
        hatch.filename,
        old.filename,
        flit.filename,
    ]


@pytest.mark.parametrize("marked", ["app", "maker"])
async def test_a_marker_on_what_any_sdist_on_the_way_needs_to_be_built_is_decided_too(
    pypi: FakePyPI, planner: Planner, marked: str
) -> None:
    # Building the other of the two takes the same on every patch release.
    needs = {"app": ["maker"], "maker": ["core"]}
    needs[marked].append(BACKPORT)
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=needs["app"]))
    members = source("maker", "1.0", build=needs["maker"])
    maker = pypi.add_sdist("maker", "1.0", members)
    core = pypi.add_wheel("core", "1.0")
    backport = pypi.add_wheel("backport", "1.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        maker.filename,
        core.filename,
        backport.filename,
    ]


async def test_what_building_an_sdist_needs_is_worked_out_once_whatever_leads_to_it(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    # Each needs the next two to be built. Path by path that is 10,946 resolutions.
    count = 20
    builds = [
        tuple(f"s{later}" for later in (number + 1, number + 2) if later < count)
        for number in range(count)
    ]
    for number, build in enumerate(builds):
        pypi.add_sdist(f"s{number}", "1.0", source(f"s{number}", "1.0", build=build))
    planned = await files(planner, make_tier("s0", pythons=("3.12.4",)))
    assert planned == [f"s{number}-1.0.tar.gz" for number in range(count)]
    # The package itself, and each build environment but the last, which is empty.
    assert sorted(resolved) == sorted([("s0",), *builds[:-1]])


async def test_sdists_that_all_need_each_other_are_each_worked_out_once(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    names = [f"c{number}" for number in range(5)]
    builds = [tuple(other for other in names if other != name) for name in names]
    for name, build in zip(names, builds, strict=True):
        pypi.add_sdist(name, "1.0", source(name, "1.0", build=build))
    planned = await files(planner, make_tier("c0", pythons=("3.12.4",)))
    assert planned == [f"{name}-1.0.tar.gz" for name in names]
    assert sorted(resolved) == sorted([("c0",), *builds])


async def test_a_build_environment_that_two_packages_lead_to_is_worked_out_once(
    pypi: FakePyPI, planner: Planner, resolved: list[tuple[str, ...]]
) -> None:
    first = pypi.add_sdist("first", "1.0", source("first", "1.0", build=["maker"]))
    second = pypi.add_sdist("second", "1.0", source("second", "1.0", build=["maker"]))
    maker = pypi.add_sdist("maker", "1.0", source("maker", "1.0", build=["core"]))
    core = pypi.add_wheel("core", "1.0")
    tier = make_tier("first", "second", pythons=("3.12.4",))
    assert await files(planner, tier) == [
        first.filename,
        maker.filename,
        core.filename,
        second.filename,
    ]
    # Each package has a build environment of its own, and both hold maker,
    # whose own is the same whichever of them it is built for.
    assert sorted(resolved) == [
        ("core",),
        ("first",),
        ("maker",),
        ("maker",),
        ("second",),
    ]


async def test_build_requirements_that_do_not_fit_together_are_counted(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    build = ["maker<2", "maker>=2", BACKPORT]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    old = pypi.add_wheel("maker", "1.0")
    new = pypi.add_wheel("maker", "2.0")
    backport = pypi.add_wheel("backport", "1.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        old.filename,
        new.filename,
        backport.filename,
    ]
    # Once for the target, though it was tried for both of its patch releases.
    assert planner.stats == {NO_SOLUTION: 1}
    said = f"what building {app.filename} needs, on py3.12/{LINUX}"
    assert f"{NO_SOLUTION}: {said}" in caplog.messages


async def test_a_build_requirement_without_any_file_is_counted(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    # An sdist that does not say what it needs is taken to need setuptools 40.8.0.
    app = pypi.add_sdist("app", "1.0", source("app", "1.0"))
    pypi.add_wheel("setuptools", "40.7.0")
    assert await files(planner, make_tier("app")) == [app.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1}
    said = f"what building {app.filename} needs, on py3.12/{LINUX}"
    assert f"{NOT_INSTALLABLE}: {said}" in caplog.messages


async def test_a_build_requirement_without_any_file_is_counted_beside_one_that_has(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker", "ghost"]))
    maker = pypi.add_wheel("maker", "1.0")
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


@pytest.mark.parametrize("python", ["3.12", "3.12.0"])
async def test_an_sdist_of_the_first_patch_releases_that_cannot_be_built_is_counted(
    pypi: FakePyPI, planner: Planner, python: str
) -> None:
    # The newest patch release, which is planned for first, cannot have app.
    members = source("app", "1.0", build=["ghost"])
    app = pypi.add_sdist("app", "1.0", members, requires_python="<3.12.3")
    assert await files(planner, make_tier("app", pythons=(python,))) == [app.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


@pytest.mark.parametrize("python", ["3.12", "3.12.0"])
async def test_an_sdist_of_the_first_patch_releases_whose_build_does_not_fit_is_counted(
    pypi: FakePyPI, planner: Planner, python: str
) -> None:
    members = source("app", "1.0", build=["maker<2", "maker>=2"])
    app = pypi.add_sdist("app", "1.0", members, requires_python="<3.12.3")
    old = pypi.add_wheel("maker", "1.0")
    new = pypi.add_wheel("maker", "2.0")
    assert await files(planner, make_tier("app", pythons=(python,))) == [
        app.filename,
        old.filename,
        new.filename,
    ]
    assert planner.stats == {NO_SOLUTION: 1}


@pytest.mark.parametrize("python", ["3.12", "3.12.0"])
@pytest.mark.parametrize("always", [[], ["maker"]])
async def test_a_build_requirement_of_the_first_patch_releases_with_no_file_is_counted(
    pypi: FakePyPI, planner: Planner, python: str, always: list[str]
) -> None:
    build = [*always, 'ghost; python_full_version < "3.12.5"']
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    pypi.add_wheel("maker", "1.0")
    # The newest patch release has all that it asks for, which is not ghost.
    assert await files(planner, make_tier("app", pythons=(python,))) == [
        app.filename,
        *(f"{name}-1.0-py3-none-any.whl" for name in always),
    ]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_a_build_requirement_that_only_the_first_patch_releases_have_is_planned(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker"]))
    maker = pypi.add_wheel("maker", "1.0", requires_python="<3.12.3")
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert not planner.stats


async def test_an_sdist_that_every_patch_release_lacks_something_to_build_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    # Each patch release has what the other lacks, and none can build app.
    members = source("app", "1.0", requires=["lib"], build=["early", "late"])
    app = pypi.add_sdist("app", "1.0", members)
    # Another sdist that every patch release can build does not help.
    lib = pypi.add_sdist("lib", "1.0", source("lib", "1.0", build=[]))
    early = pypi.add_wheel("early", "1.0", requires_python="<3.12.3")
    late = pypi.add_wheel("late", "1.0", requires_python=">=3.12.3")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        lib.filename,
        late.filename,
        early.filename,
    ]
    assert planner.stats == {NOT_INSTALLABLE: 1}


async def test_a_build_requirement_is_missing_whatever_another_sdist_is_built_with(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    members = source("app", "1.0", requires=["lib"], build=["maker>=2"])
    app = pypi.add_sdist("app", "1.0", members)
    lib = pypi.add_sdist("lib", "1.0", source("lib", "1.0", build=["maker"]))
    maker = pypi.add_wheel("maker", "1.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        lib.filename,
        maker.filename,
    ]
    assert planner.stats == {NOT_INSTALLABLE: 1}
    said = f"what building {app.filename} needs, on py3.12/{LINUX}"
    assert f"{NOT_INSTALLABLE}: {said}" in caplog.messages


async def test_both_kinds_of_trouble_with_building_one_sdist_are_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The later patch releases need two makers at once, the first ones ghost.
    late = 'python_full_version >= "3.12.5"'
    early = 'python_full_version < "3.12.5"'
    build = [f"maker<2; {late}", f"maker>=2; {late}", f"ghost; {early}"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    old = pypi.add_wheel("maker", "1.0")
    new = pypi.add_wheel("maker", "2.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        old.filename,
        new.filename,
    ]
    assert planner.stats == {NO_SOLUTION: 1, NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_what_the_first_patch_release_cannot_build_an_sdist_with_is_no_trouble(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker"]))
    maker = pypi.add_wheel("maker", "1.0", requires=["helper"])
    helper = pypi.add_wheel("helper", "1.0", requires_python=">=3.12.3")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        maker.filename,
        helper.filename,
    ]
    assert not planner.stats


async def test_what_the_later_patch_releases_cannot_build_an_sdist_with_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker"]))
    maker = pypi.add_wheel("maker", "1.0", requires=["helper"])
    helper = pypi.add_wheel("helper", "1.0", requires_python="<3.12.3")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        maker.filename,
        helper.filename,
    ]
    assert planner.stats == {NO_SOLUTION: 1}


async def test_build_requirements_that_do_not_fit_where_each_has_a_file_are_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The newest patch release lacks maker, so it does not tell whether the
    # rest fits; the first ones have a file of each.
    build = ["maker", "lib<2", "lib>=2"]
    pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    pypi.add_wheel("maker", "1.0", requires_python="<3.12.3")
    pypi.add_wheel("lib", "1.0")
    pypi.add_wheel("lib", "2.0")
    planned = await plan(planner, make_tier("app"))
    assert [item.project for item in planned] == ["app", "lib", "lib", "maker"]
    assert planner.stats == {NO_SOLUTION: 1}


@pytest.mark.parametrize("python", ["3.12", "3.12.0"])
async def test_build_needs_of_the_first_patch_releases_that_do_not_fit_are_counted(
    pypi: FakePyPI, planner: Planner, python: str
) -> None:
    # The newest patch release, which is planned for first, needs none of them.
    early = 'python_full_version < "3.12.5"'
    build = [f"maker<2; {early}", f"maker>=2; {early}"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    old = pypi.add_wheel("maker", "1.0")
    new = pypi.add_wheel("maker", "2.0")
    assert await files(planner, make_tier("app", pythons=(python,))) == [
        app.filename,
        old.filename,
        new.filename,
    ]
    assert planner.stats == {NO_SOLUTION: 1}


async def test_each_sdist_is_judged_by_what_building_it_needs(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    members = source("app", "1.0", requires=["lib"], build=["maker"])
    pypi.add_sdist("app", "1.0", members)
    lib = pypi.add_sdist(
        "lib", "1.0", source("lib", "1.0", build=["tool<2", "tool>=2"])
    )
    pypi.add_wheel("maker", "1.0")
    pypi.add_wheel("tool", "1.0")
    pypi.add_wheel("tool", "2.0")
    planned = await plan(planner, make_tier("app"))
    assert [item.project for item in planned] == ["app", "lib", "maker", "tool", "tool"]
    # What app is built with fits, and says nothing about lib.
    assert planner.stats == {NO_SOLUTION: 1}
    said = f"what building {lib.filename} needs, on py3.12/{LINUX}"
    assert f"{NO_SOLUTION}: {said}" in caplog.messages


async def test_the_sdist_of_any_release_that_cannot_be_built_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    newest = pypi.add_sdist("app", "2.0", source("app", "2.0", build=["ghost"]))
    before = pypi.add_wheel("app", "1.0")
    assert await files(planner, make_tier("app", latest=2)) == [
        newest.filename,
        before.filename,
    ]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_an_sdist_that_another_is_built_with_and_cannot_be_built_is_counted(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker"]))
    maker = pypi.add_sdist("maker", "1.0", source("maker", "1.0", build=["ghost"]))
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}
    said = f"what building {maker.filename} needs, on py3.12/{LINUX}"
    assert f"{NOT_INSTALLABLE}: {said}" in caplog.messages


async def test_one_build_requirement_that_no_patch_release_has_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The later patch releases lack both; the first ones have maker and do
    # not ask for modern.
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker", MODERN]))
    maker = pypi.add_wheel("maker", "1.0", requires_python="<3.12.3")
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_a_build_requirement_that_other_patch_releases_meet_otherwise_is_counted(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    # The later patch releases build with a maker below 2 and have none. The
    # maker that the first ones build with is none that the later ones accept.
    build = [f"maker<2; {LATE}", f"maker>=2; {EARLY}"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    pypi.add_wheel("maker", "2.0")
    tier = make_tier("app", pythons=("3.12",))
    assert [item.project for item in await plan(planner, tier)] == ["app", "maker"]
    assert planner.stats[NOT_INSTALLABLE] == 1
    assert planner.stats == {NOT_INSTALLABLE: 1}
    said = f"what building {app.filename} needs, on py3.12/{LINUX}"
    assert f"{NOT_INSTALLABLE}: {said}" in caplog.messages


async def test_a_build_requirement_that_the_first_patch_releases_meet_alone_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    # As above, with the patch releases the other way round.
    build = [f"maker>=2; {LATE}", f"maker<2; {EARLY}"]
    pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    pypi.add_wheel("maker", "2.0")
    planned = await plan(planner, make_tier("app"))
    assert [item.project for item in planned] == ["app", "maker"]
    assert planner.stats == {NOT_INSTALLABLE: 1}


async def test_a_build_requirement_that_the_first_patch_release_lacks_is_no_trouble(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker>=2"]))
    maker = pypi.add_wheel("maker", "2.0", requires_python=">=3.12.1")
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert not planner.stats


@pytest.mark.parametrize(("limit", "missing"), [("maker<3", 0), ("maker<2", 1)])
async def test_a_build_requirement_is_met_by_a_pin_of_another_patch_release_it_admits(
    pypi: FakePyPI, planner: Planner, limit: str, missing: int
) -> None:
    # The later patch releases cannot have maker 2.0 and so have no maker at
    # all. The first ones build with it, whatever the later ones ask for.
    build = [f"{limit}; {LATE}", f"maker>=2; {EARLY}"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    maker = pypi.add_wheel("maker", "2.0", requires_python="<3.12.3")
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert planner.stats[NOT_INSTALLABLE] == missing
    assert sum(planner.stats.values()) == missing


async def test_a_build_requirement_is_not_met_by_a_pin_of_another_project(
    pypi: FakePyPI, planner: Planner
) -> None:
    # Any version would do for ghost, and the first patch releases pin one of
    # maker.
    build = [f"ghost; {LATE}", f"maker; {EARLY}"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    maker = pypi.add_wheel("maker", "1.0")
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


@pytest.mark.parametrize("late", [["maker<3", "ghost"], ["ghost", "maker<3"]])
async def test_each_build_requirement_that_got_no_file_has_to_be_met_elsewhere(
    pypi: FakePyPI, planner: Planner, late: list[str]
) -> None:
    # The later patch releases cannot have maker 2.0 and have no ghost. The
    # maker that the first ones build with meets one of the two.
    build = [*(f"{line}; {LATE}" for line in late), f"maker>=2; {EARLY}"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    maker = pypi.add_wheel("maker", "2.0", requires_python="<3.12.3")
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_the_extras_of_a_build_requirement_play_no_part_in_whether_it_is_met(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The later patch releases cannot have maker 2.0. The first ones build
    # with it, and are not asked for any extra of it.
    build = [f"maker[fast]<3; {LATE}", f"maker>=2; {EARLY}"]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    maker = pypi.add_wheel("maker", "2.0", requires_python="<3.12.3")
    assert await files(planner, make_tier("app")) == [app.filename, maker.filename]
    assert not planner.stats


@pytest.mark.parametrize(
    "patches",
    [
        pytest.param(EARLY, id="the first patch releases"),
        pytest.param(LATE, id="the later patch releases"),
        pytest.param('python_version >= "3.12"', id="every patch release"),
    ],
)
@pytest.mark.parametrize("beside", ["maker", "tool"])
async def test_a_build_requirement_is_missing_beside_another_release_of_its_project(
    pypi: FakePyPI, planner: Planner, patches: str, beside: str
) -> None:
    # The patch releases that the marker names build with a maker below 2,
    # and there is none. The maker 2.0 that another build requirement brings
    # them, by itself or by what it depends on, is no file for that one.
    build = [f"maker<2; {patches}", beside]
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=build))
    maker = pypi.add_wheel("maker", "2.0")
    tool = pypi.add_wheel("tool", "1.0", requires=["maker"])
    assert await files(planner, make_tier("app")) == [
        app.filename,
        *([tool.filename] if beside == "tool" else []),
        maker.filename,
    ]
    assert planner.stats == {NOT_INSTALLABLE: 1}


async def test_sdists_that_share_a_build_requirement_are_each_judged_by_their_own(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    # Only the first patch releases can have maker 1.0. They build lib with
    # it, which lets the later ones do without. They build app with maker
    # 2.0, and what lib is built with does not give the later ones a maker
    # below 2 for app.
    build = [f"maker<2; {LATE}", f"maker>=2; {EARLY}"]
    members = source("app", "1.0", requires=["lib"], build=build)
    app = pypi.add_sdist("app", "1.0", members)
    lib = pypi.add_sdist("lib", "1.0", source("lib", "1.0", build=["maker<2"]))
    old = pypi.add_wheel("maker", "1.0", requires_python="<3.12.3")
    new = pypi.add_wheel("maker", "2.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        lib.filename,
        new.filename,
        old.filename,
    ]
    assert planner.stats == {NOT_INSTALLABLE: 1}
    said = f"what building {app.filename} needs, on py3.12/{LINUX}"
    assert f"{NOT_INSTALLABLE}: {said}" in caplog.messages


async def test_a_build_environment_that_cannot_be_had_is_counted_once_per_target(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_sdist("app", "1.0", source("app", "1.0", build=["ghost"]))
    # Two installs lead to the sdist on each platform, and then another tier does.
    for name in ("first", "second"):
        tier = make_tier(
            "app", name=name, files={"all.txt": ["app"]}, platforms=(LINUX, WINDOWS)
        )
        assert await files(planner, tier) == [app.filename]
    assert planner.stats == {NOT_INSTALLABLE: 2, INDEX_UNAVAILABLE: 1}


# -- what an item says ---------------------------------------------------------


async def test_an_item_says_where_artifactory_serves_the_file(
    pypi: FakePyPI, planner: Planner
) -> None:
    hosted = pypi.add_wheel("Demo_App", "1.0")
    [item] = await plan(planner, make_tier("demo.app", name="first"))
    assert item == Item(
        key=hosted.key,
        url=hosted.artifactory_url,
        project="demo-app",
        version="1.0",
        filename="Demo_App-1.0-py3-none-any.whl",
        size=0,
        sha256=hosted.sha256,
        tier="first",
        metadata_url="",
    )


async def test_an_item_gives_the_size_where_the_index_tells_it(
    pypi: FakePyPI, planner: Planner
) -> None:
    pypi.json_index = True
    hosted = pypi.add_wheel("demo", "1.0", payload=1000)
    [item] = await plan(planner, make_tier("demo"))
    assert item.size == len(hosted.content) > 1000
    assert item.url == hosted.artifactory_url


async def test_an_item_names_the_metadata_file_where_artifactory_offers_one(
    pypi: FakePyPI, planner: Planner
) -> None:
    pypi.sidecars = True
    wheel = pypi.add_wheel("demo", "1.0")
    sdist = pypi.add_sdist("demo", "1.0", source("demo", "1.0", build=[]))
    planned = await plan(planner, make_tier("demo", sdist=SdistPolicy.ALWAYS))
    assert [(item.filename, item.metadata_url) for item in planned] == [
        (wheel.filename, f"{wheel.artifactory_url}.metadata"),
        (sdist.filename, ""),
    ]


@pytest.mark.parametrize(
    "written",
    [f"https://{HOST.upper()}/artifactory", f"https://{HOST}:443/artifactory"],
)
async def test_an_item_is_addressed_under_the_url_of_artifactory_as_it_was_configured(
    pypi: FakePyPI, art: Artifactory, state: State, tmp_path: Path, written: str
) -> None:
    pypi.sidecars = True
    hosted = pypi.add_wheel("demo", "1.0")
    configured = ArtifactoryConfig.model_validate({"url": written, "repo": REPO})
    cfg = replace(make_config(tmp_path), artifactory=configured)
    planner = Planner(cfg, Artifactory(configured, art.http), state)
    try:
        [item] = await plan(planner, make_tier("demo"))
    finally:
        await planner.aclose()
    # The index links the file relative to its page, which httpx asks for in
    # its own writing of the URL. The item has the writing of the configuration.
    assert item.url == f"{written}/api/pypi/{REPO}/packages/packages/{hosted.key}"
    assert item.metadata_url == f"{item.url}.metadata"
    # What the file depends on was read there, from the same server.
    [request] = pypi.sent("GET", ".metadata")
    assert request.url == item.metadata_url
    assert request.url.host == HOST


async def test_a_file_that_only_pypi_lists_is_still_fetched_through_artifactory(
    pypi: FakePyPI, planner: Planner, art: Artifactory
) -> None:
    pypi.sidecars = True
    hosted = pypi.add_wheel("demo", "1.0")
    pypi.index_status["demo"] = 500
    [item] = await plan(planner, make_tier("demo"))
    assert item == Item(
        key=hosted.key,
        url=art.file_url(hosted.key),
        project="demo",
        version="1.0",
        filename=hosted.filename,
        size=len(hosted.content),
        sha256=hosted.sha256,
        tier="base",
        # PyPI's page offers one, which says nothing about Artifactory.
        metadata_url="",
    )
    assert item.url.startswith(f"{URL}/")
    assert planner.stats == {INDEX_FROM_PYPI: 1}


@pytest.mark.parametrize("as_json", [False, True], ids=["HTML", "JSON"])
async def test_a_file_that_artifactory_links_upstream_is_fetched_through_artifactory(
    pypi: Linking, planners: Planners, art: Artifactory, *, as_json: bool
) -> None:
    pypi.json_index = as_json
    pypi.sidecars = True
    pypi.link = lambda file: file.pypi_url
    hosted = pypi.add_wheel("maker", "1")
    items = await plan(planners(pypi=False), make_tier("maker"))
    expected = urlsplit(hosted.artifactory_url).netloc
    assert [urlsplit(item.url).netloc for item in items] == [expected]
    assert pypi.requests
    assert all(request.url.host == expected for request in pypi.requests)
    [item] = items
    assert item.url == art.file_url(hosted.key)
    # The index offers the metadata file beside its link to the other host,
    # which says nothing about this address.
    assert item.metadata_url == ""
    # What the file depends on was asked of Artifactory all the same.
    assert [request.url for request in pypi.sent("GET", ".metadata")] == [
        f"{item.url}.metadata"
    ]
    assert hosts_given_the_credentials(pypi) == {HOST}


@pytest.mark.parametrize("as_json", [False, True], ids=["HTML", "JSON"])
async def test_the_credentials_stay_with_artifactory_when_its_index_links_upstream(
    pypi: Linking, planner: Planner, art: Artifactory, *, as_json: bool
) -> None:
    pypi.json_index = as_json
    pypi.link = lambda file: file.pypi_url
    hosted = pypi.add_wheel("maker", "1")
    [item] = await plan(planner, make_tier("maker"))
    assert item.url == art.file_url(hosted.key)
    assert item.metadata_url == ""
    # Artifactory has no metadata file, so PyPI is asked, by its own client.
    assert [request.url for request in pypi.sent("GET", ".metadata")] == [
        f"{item.url}.metadata",
        f"{hosted.pypi_url}.metadata",
    ]
    assert {request.url.host for request in pypi.requests} == {HOST, FILES_HOST}
    assert hosts_given_the_credentials(pypi) == {HOST}


async def test_an_item_keeps_the_path_of_a_link_that_writes_artifactory_in_another_way(
    pypi: Linking, planners: Planners
) -> None:
    pypi.sidecars = True
    # A virtual repository need not serve a file where a remote one does.
    pypi.link = lambda file: (
        f"https://{HOST.upper()}:443/artifactory/api/pypi/Virtual/{file.filename}"
    )
    hosted = pypi.add_wheel("Demo", "1.0")
    [item] = await plan(planners(pypi=False), make_tier("demo"))
    # The path is the link's, to the case of each letter.
    assert hosted.filename == "Demo-1.0-py3-none-any.whl"
    assert item.url == f"{URL}/api/pypi/Virtual/{hosted.filename}"
    assert item.metadata_url == f"{item.url}.metadata"
    assert [request.url for request in pypi.sent("GET", ".metadata")] == [
        item.metadata_url
    ]
    assert {request.url.host for request in pypi.requests} == {HOST}


@pytest.mark.parametrize(
    "place",
    [
        pytest.param(f"http://{HOST}/artifactory", id="another scheme"),
        pytest.param(f"https://{HOST}:8443/artifactory", id="another port"),
        pytest.param(f"https://user@{HOST}/artifactory", id="a user"),
        pytest.param(f"https://{HOST}/other", id="another path"),
        pytest.param(f"https://{HOST}/artifactoryX", id="a longer path"),
        pytest.param(f"https://{HOST}.example/artifactory", id="a longer host"),
        pytest.param(f"https://{HOST}/artifactory/..", id="a way out of the path"),
    ],
)
async def test_a_link_that_is_not_under_the_configured_url_is_planned_on_artifactory(
    pypi: Linking, planners: Planners, place: str
) -> None:
    pypi.sidecars = True
    pypi.link = lambda file: f"{place}/packages/{file.key}"
    hosted = pypi.add_wheel("demo", "1.0")
    [item] = await plan(planners(pypi=False), make_tier("demo"))
    assert item.url == hosted.artifactory_url
    assert item.metadata_url == ""
    assert [request.url for request in pypi.sent("GET", ".metadata")] == [
        f"{hosted.artifactory_url}.metadata"
    ]
    assert {request.url.host for request in pypi.requests} == {HOST}


# -- what goes differently from the plain case ---------------------------------


async def test_a_package_without_any_file_for_a_target_is_counted(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    for_windows = pypi.add_wheel("fast", "1.0", tag="cp312-cp312-win_amd64")
    tier = make_tier("fast", platforms=(LINUX, WINDOWS), sdist=SdistPolicy.NEVER)
    assert await files(planner, tier) == [for_windows.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1}
    assert f"{NOT_INSTALLABLE}: fast on py3.12/{LINUX}" in caplog.messages


async def test_a_package_that_artifactory_does_not_have_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0")
    assert await files(planner, make_tier("ghost", "app")) == [app.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1, INDEX_UNAVAILABLE: 1}


async def test_a_package_is_planned_even_if_what_it_depends_on_cannot_be_had(
    pypi: FakePyPI, planner: Planner
) -> None:
    app = pypi.add_wheel("app", "1.0", requires=["ghost", "lib"])
    lib = pypi.add_wheel("lib", "1.0")
    assert await files(planner, make_tier("app")) == [app.filename, lib.filename]
    # pip would not install it at all.
    assert planner.stats == {NO_SOLUTION: 1, INDEX_UNAVAILABLE: 1}


async def test_requirements_that_do_not_fit_together_get_the_newest_of_each(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture
) -> None:
    app = pypi.add_wheel("app", "1.0", requires=["lib>=2"])
    tool = pypi.add_wheel("tool", "1.0", requires=["lib<2"])
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    tier = make_tier(files={"requirements.txt": ["app", "tool"]})
    assert await files(planner, tier) == [
        app.filename,
        tool.filename,
        new_lib.filename,
        old_lib.filename,
    ]
    assert planner.stats == {NO_SOLUTION: 1}
    assert f"{NO_SOLUTION}: requirements.txt on py3.12/{LINUX}" in caplog.messages


async def test_requirements_that_do_not_fit_together_are_counted_once_per_target(
    pypi: FakePyPI, planner: Planner
) -> None:
    pypi.add_wheel("app", "1.0", requires=["lib>=2"])
    pypi.add_wheel(
        "tool", "1.0", requires=["lib<2", 'backport; python_full_version < "3.12.5"']
    )
    pypi.add_wheel("lib", "1.0")
    pypi.add_wheel("lib", "2.0")
    pypi.add_wheel("backport", "1.0")
    tier = make_tier(
        files={"requirements.txt": ["app", "tool"]}, platforms=(LINUX, WINDOWS)
    )
    planned = await plan(planner, tier)
    assert [item.project for item in planned] == [
        "app",
        "tool",
        "lib",
        "lib",
        "backport",
    ]
    assert planner.stats == {NO_SOLUTION: 2}


@pytest.mark.parametrize("python", ["3.12", "3.12.0"])
async def test_requirements_of_the_first_patch_releases_that_do_not_fit_are_counted(
    pypi: FakePyPI, planner: Planner, python: str
) -> None:
    # The newest patch release, which is planned for first, needs none of them.
    app = pypi.add_wheel("app", "1.0", requires=["lib>=2"])
    tool = pypi.add_wheel("tool", "1.0", requires=["lib<2"])
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    early = 'python_full_version < "3.12.5"'
    tier = make_tier(
        files={"requirements.txt": [f"app; {early}", f"tool; {early}"]},
        pythons=(python,),
    )
    assert await files(planner, tier) == [
        app.filename,
        tool.filename,
        new_lib.filename,
        old_lib.filename,
    ]
    assert planner.stats == {NO_SOLUTION: 1}


async def test_a_line_that_the_first_patch_release_cannot_have_is_no_trouble(
    pypi: FakePyPI, planner: Planner
) -> None:
    # As cryptography from 44.0.0 on, which does not install on Python 3.9.0
    # and 3.9.1: pip installs the file on every patch release after those.
    lib = pypi.add_wheel("lib", "2.0", requires_python=">=3.12.3")
    pypi.add_wheel("lib", "1.0")
    app = pypi.add_wheel("app", "1.0")
    tier = make_tier(files={"requirements.txt": ["lib==2.0", "app"]})
    assert await files(planner, tier) == [lib.filename, app.filename]
    assert not planner.stats


async def test_requirements_that_do_not_fit_on_the_later_patch_releases_are_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The first patch releases, which are planned for last, do not need old.
    late = 'python_full_version >= "3.12.5"'
    app = pypi.add_wheel("app", "1.0", requires=["lib>=2", f"old; {late}"])
    old = pypi.add_wheel("old", "1.0", requires=["lib<2"])
    old_lib = pypi.add_wheel("lib", "1.0")
    new_lib = pypi.add_wheel("lib", "2.0")
    assert await files(planner, make_tier("app")) == [
        app.filename,
        new_lib.filename,
        old.filename,
        old_lib.filename,
    ]
    assert planner.stats == {NO_SOLUTION: 1}


async def test_a_package_of_the_first_patch_releases_whose_needs_do_not_fit_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    # The newest patch release asks for app and has no file of it.
    needs = ["lib>=2", "tool"]
    pypi.add_wheel("app", "1.0", requires=needs, requires_python="<3.12.3")
    pypi.add_wheel("tool", "1.0", requires=["lib<2"])
    pypi.add_wheel("lib", "1.0")
    pypi.add_wheel("lib", "2.0")
    planned = await plan(planner, make_tier("app"))
    assert [item.project for item in planned] == ["app", "lib", "tool", "lib"]
    assert planner.stats == {NO_SOLUTION: 1}


async def test_each_release_whose_requirements_do_not_fit_together_is_counted(
    pypi: FakePyPI, planner: Planner
) -> None:
    for version in ("1.0", "2.0", "3.0"):
        pypi.add_wheel("app", version, requires=["lib>=2", "tool"])
    pypi.add_wheel("tool", "1.0", requires=["lib<2"])
    pypi.add_wheel("lib", "1.0")
    pypi.add_wheel("lib", "2.0")
    await files(planner, make_tier("app", latest=2))
    assert planner.stats == {NO_SOLUTION: 2}


async def test_the_planner_counts_what_the_catalog_and_the_reader_count(
    pypi: FakePyPI, planners: Planners
) -> None:
    pypi.add_wheel("closed", "1.0", requires=["lib"])
    planner = planners(pypi=False)
    planned = await plan(planner, make_tier("closed", "ghost"))
    assert [item.project for item in planned] == ["closed"]
    assert planner.stats == {
        UNREADABLE: 1,
        INDEX_UNAVAILABLE: 1,
        NOT_INSTALLABLE: 1,
    }


# -- where a planner reads from ------------------------------------------------


async def test_a_planner_reads_nothing_from_pypi_and_no_file_unless_told_to(
    pypi: FakePyPI, art: Artifactory, state: State, tmp_path: Path
) -> None:
    app = pypi.add_wheel("app", "1.0", requires=["lib"])
    pypi.add_wheel("lib", "1.0")
    planner = Planner(make_config(tmp_path), art, state)
    try:
        assert await files(planner, make_tier("app")) == [app.filename]
    finally:
        await planner.aclose()
    assert planner.stats == {UNREADABLE: 1}
    assert [request.url for request in pypi.requests] == [
        f"{PAGES}app/",
        f"{app.artifactory_url}.metadata",
    ]


async def test_a_planner_that_may_read_files_does_so_through_artifactory(
    pypi: FakePyPI, planners: Planners
) -> None:
    app = pypi.add_wheel("app", "1.0", requires=["lib"])
    lib = pypi.add_wheel("lib", "1.0")
    planner = planners(pypi=False, read_files=True)
    assert await files(planner, make_tier("app")) == [app.filename, lib.filename]
    assert planner.stats == {READ_THROUGH_ARTIFACTORY: 2}
    assert {request.url.host for request in pypi.requests}.isdisjoint(
        {PYPI_HOST, FILES_HOST}
    )


# -- an Artifactory that will not do -------------------------------------------


async def test_an_artifactory_that_serves_no_page_at_all_ends_the_plan(
    pypi: FakePyPI, planner: Planner
) -> None:
    pypi.index_status["*"] = 404
    with pytest.raises(ArtifactoryError, match="does not serve its index"):
        await plan(planner, make_tier(*"abcdefgh"))


async def test_names_that_artifactory_does_not_have_do_not_end_the_plan(
    pypi: FakePyPI, planners: Planners
) -> None:
    pypi.add_wheel("pip", "26.0")
    public = pypi.add_wheel("public", "1.0")
    tier = make_tier(files={"requirements.txt": [*"abcde", "public"]})
    # One request at a time, so that the five are answered before the sixth.
    planner = planners(lookups=1)
    assert await files(planner, tier) == [public.filename]
    assert planner.stats == {INDEX_UNAVAILABLE: 5, NO_SOLUTION: 1}


async def test_rejected_credentials_end_the_plan(
    pypi: FakePyPI, planner: Planner
) -> None:
    for name in ("app", "lib"):
        pypi.add_wheel(name, "1.0")
    pypi.index_status["lib"] = 401
    with pytest.raises(ArtifactoryError, match="rejected the credentials"):
        await plan(planner, make_tier("app", "lib"))


# -- working ahead -------------------------------------------------------------


async def test_twice_as_many_installs_as_there_may_be_requests_are_worked_on_at_once(
    pypi: FakePyPI, stuck: Stuck, planners: Planners
) -> None:
    pypi.sidecars = True
    hosted = {name: pypi.add_wheel(name, "1.0") for name in ("slow", *"abcdefgh")}
    stuck.projects.add("slow")
    planner = planners(pypi=False, lookups=2)
    planning = asyncio.ensure_future(plan(planner, make_tier(*hosted)))
    # The last request of the three installs after the one that is waited for.
    await stuck.answered(f"{hosted['c'].filename}.metadata")
    planning.cancel()
    with pytest.raises(asyncio.CancelledError):
        await planning
    assert sorted(pages_asked(pypi)) == ["a", "b", "c"]


# -- stopping ------------------------------------------------------------------


async def test_a_plan_that_is_not_read_to_its_end_leaves_nothing_running(
    pypi: FakePyPI, stuck: Stuck, planner: Planner
) -> None:
    quick = pypi.add_wheel("quick", "1.0")
    pypi.add_wheel("slow", "1.0")
    stuck.projects.add("slow")
    before = asyncio.all_tasks()
    read: list[str] = []
    async with contextlib.aclosing(planner.plan(make_tier("quick", "slow"))) as items:
        async for item in items:
            read.append(item.filename)
            break
    assert read == [quick.filename]
    # At most the page that Artifactory never sent is still waited for.
    assert len(asyncio.all_tasks() - before) <= 1
    await planner.aclose()
    assert asyncio.all_tasks() == before


async def test_a_plan_that_fails_leaves_nothing_running(
    pypi: FakePyPI, stuck: Stuck, planner: Planner
) -> None:
    pypi.add_wheel("slow", "1.0")
    pypi.index_status["denied"] = 401
    stuck.projects.add("slow")
    before = asyncio.all_tasks()
    with pytest.raises(ArtifactoryError):
        await plan(planner, make_tier("denied", "slow"))
    assert len(asyncio.all_tasks() - before) <= 1
    await planner.aclose()
    assert asyncio.all_tasks() == before


async def test_closing_the_planner_stops_the_build_environments_it_still_works_out(
    pypi: FakePyPI, planner: Planner, monkeypatch: pytest.MonkeyPatch
) -> None:
    begun = asyncio.Event()

    async def never_for_a_build(
        roots: Sequence[Need], selector: Selector, catalog: Catalog
    ) -> Resolution:
        if roots[0].project == "maker":
            begun.set()
            await asyncio.Event().wait()
        return await resolve(roots, selector, catalog)

    monkeypatch.setattr("artiwarm.plan.resolve", never_for_a_build)
    pypi.add_sdist("app", "1.0", source("app", "1.0", build=["maker"]))
    before = asyncio.all_tasks()
    planning = asyncio.ensure_future(plan(planner, make_tier("app")))
    await begun.wait()
    planning.cancel()
    with pytest.raises(asyncio.CancelledError):
        await planning
    # The environment is still worked out, for whoever asks for it next.
    assert len(asyncio.all_tasks() - before) == 1
    await planner.aclose()
    assert asyncio.all_tasks() == before


# -- every module together ------------------------------------------------------


@pytest.mark.parametrize(
    "written",
    [f"https://{HOST.upper()}/artifactory", f"https://{HOST}:443/artifactory"],
)
async def test_dependencies_are_read_from_artifactory_however_its_url_was_configured(
    pypi: FakePyPI, art: Artifactory, state: State, tmp_path: Path, written: str
) -> None:
    pypi.sidecars = True
    app = pypi.add_wheel("app", "1.0", requires=["lib"])
    lib = pypi.add_wheel("lib", "1.0")
    configured = ArtifactoryConfig.model_validate({"url": written, "repo": REPO})
    cfg = replace(make_config(tmp_path), artifactory=configured)
    # Neither PyPI nor the files themselves may be read: only the metadata
    # files that Artifactory offers say what a file depends on.
    planner = Planner(cfg, Artifactory(configured, art.http), state)
    try:
        planned = await plan(planner, make_tier("app"))
    finally:
        await planner.aclose()
    # The address of each is written as the configuration writes the URL.
    served = f"{written}/api/pypi/{REPO}/packages/packages"
    assert [(item.filename, item.metadata_url) for item in planned] == [
        (app.filename, f"{served}/{app.key}.metadata"),
        (lib.filename, f"{served}/{lib.key}.metadata"),
    ]
    assert not planner.stats


async def test_a_page_that_could_not_be_read_does_not_get_older_releases_planned(
    pypi: FakePyPI, planners: Planners
) -> None:
    pypi.sidecars = True
    first = pypi.add_wheel("first", "1.0")
    pypi.add_wheel("app", "0.1")
    pypi.add_wheel("app", "1.0", requires=["lib"])
    newest = pypi.add_wheel("app", "2.0", requires=["lib"])
    pypi.add_wheel("lib", "1.0")
    pypi.index_status["lib"] = 500
    planner = planners(pypi=False)
    # The release from before app needed lib would install without it. It is
    # not what pip installs once Artifactory serves the page of lib again.
    assert await files(planner, make_tier("first", "app")) == [
        first.filename,
        newest.filename,
    ]
    assert planner.stats == {INDEX_UNAVAILABLE: 1}


async def test_numbers_with_more_digits_than_python_reads_do_not_end_the_plan(
    pypi: FakePyPI, planner: Planner
) -> None:
    absurd = "9" * 5000
    # pip ends on Python's ValueError at each of these. Here a requirement on
    # such a version is one that no release meets, and such a Requires-Python
    # limits nothing.
    pypi.add_wheel("app", "2.0", requires=[f"lib>={absurd}"])
    app = pypi.add_wheel("app", "1.0", requires=["lib", "src"])
    lib = pypi.add_wheel("lib", "1.0", requires_python=f">=3.{absurd}")
    build = [f"maker>={absurd}", "tool"]
    src = pypi.add_sdist("src", "1.0", source("src", "1.0", build=build))
    pypi.add_wheel("maker", "1.0")
    tool = pypi.add_wheel("tool", "1.0")
    tier = make_tier("app", f"tool!={absurd}")
    assert await files(planner, tier) == [
        app.filename,
        lib.filename,
        src.filename,
        tool.filename,
    ]
    # Counted are what building src needs, for maker, and what the tier itself
    # asks of tool.
    assert planner.stats == {NOT_INSTALLABLE: 2}


async def test_a_required_project_whose_name_is_too_long_for_an_address_is_none(
    pypi: FakePyPI, planner: Planner
) -> None:
    # httpx refuses the address with an error that is no HTTPError. No index has
    # such a project, so the release that needs it is passed over, as by pip.
    pypi.add_wheel("app", "2.0", requires=["a" * 70_000])
    older = pypi.add_wheel("app", "1.0")
    assert await files(planner, make_tier("app")) == [older.filename]
    assert planner.stats == {INDEX_UNAVAILABLE: 1}


@pytest.mark.parametrize("written", ["lib>=1,<{0}", "lib<{0},>=1", "lib>={0},<{0}"])
async def test_a_requirement_that_cannot_be_written_out_is_called_by_its_project(
    pypi: FakePyPI, planner: Planner, caplog: pytest.LogCaptureFixture, written: str
) -> None:
    # packaging compares the parts of such a requirement to write it out, and
    # Python refuses to read a number of so many digits.
    seed = written.format("9" * 5000)
    with pytest.raises(ValueError, match="Exceeds the limit"):
        str(Requirement(seed))
    pypi.add_wheel("lib", "1.0")
    app = pypi.add_wheel("app", "1.0")
    assert await files(planner, make_tier(seed, "app")) == [app.filename]
    assert planner.stats == {NOT_INSTALLABLE: 1}
    assert f"{NOT_INSTALLABLE}: lib on py3.12/{LINUX}" in caplog.messages


# -- what is kept of an sdist, and what is not ---------------------------------


async def test_what_building_an_sdist_needs_is_not_read_from_the_record_of_a_wheel(
    pypi: FakePyPI, planner: Planner
) -> None:
    pypi.json_index = True
    pypi.sidecars = True
    members = source("demo", "1.0", build=["builder"])
    # The wheel and the sdist have the same core metadata, byte for byte, and
    # the page states one digest for both. That says nothing of pyproject.toml.
    info = members["PKG-INFO"]
    built = pypi.add(
        "demo-1.0-py3-none-any.whl", wheel("demo", "1.0", info), metadata=info
    )
    from_source = pypi.add(
        "demo-1.0.tar.gz", sdist("demo", "1.0", members), metadata=info
    )
    builder = pypi.add_wheel("builder", "1")
    tier = make_tier("demo", sdist=SdistPolicy.ALWAYS)
    assert await files(planner, tier) == [
        built.filename,
        from_source.filename,
        builder.filename,
    ]
    assert not planner.stats


async def test_a_pyproject_toml_left_out_for_its_size_is_planned_for_as_unknown(
    pypi: FakePyPI, planner: Planner, state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A limit so low that an ordinary file goes over it.
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 4096)
    pypi.json_index = True
    members = source("demo", "1.0", build=["flit-core"])
    members["pyproject.toml"] += b"#" + b"x" * 4096
    demo = pypi.add("demo-1.0.zip", zip_sdist("demo", "1.0", members))
    setuptools = pypi.add_wheel("setuptools", "80")
    pypi.add_wheel("flit_core", "3")
    # The member is skipped, so flit-core is not found. What pip builds a
    # project with that names nothing is planned in its place and counted as
    # an assumption, and nothing is kept, so that the sdist is read again.
    assert await files(planner, make_tier("demo")) == [
        demo.filename,
        setuptools.filename,
    ]
    assert planner.stats == {BUILD_UNKNOWN: 1}
    assert await state.get_metadata(demo.filename) is None


# -- an sdist in an archive format that the reader was taught ------------------


@pytest.mark.parametrize(
    ("suffix", "pack"),
    [("tar.bz2", bz2.compress), ("tar.xz", lzma.compress), ("tar", bytes)],
)
async def test_an_sdist_listed_after_one_in_a_zip_file_is_read_for_what_it_needs(
    pypi: FakePyPI, planner: Planner, suffix: str, pack: Callable[[bytes], bytes]
) -> None:
    members = source("demo", "1.0", requires=["dependency"], build=["builder"])
    packed = pack(gzip.decompress(sdist("demo", "1.0", members)))
    # Of two sdists of a release pip takes the one that the page lists last.
    # So this one is planned, and it has to say what the release needs.
    other = source("demo", "1.0", requires=["decoy"], build=["decoy-builder"])
    pypi.add("demo-1.0.zip", zip_sdist("demo", "1.0", other))
    chosen = pypi.add(f"demo-1.0.{suffix}", packed)
    dependency = pypi.add_wheel("dependency", "1")
    builder = pypi.add_wheel("builder", "1")
    # What would be planned for the other sdist, or for one that says nothing of
    # its build.
    for name in ("decoy", "decoy_builder", "setuptools"):
        pypi.add_wheel(name, "80")
    assert await files(planner, make_tier("demo")) == [
        chosen.filename,
        dependency.filename,
        builder.filename,
    ]
    assert not planner.stats
