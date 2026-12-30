# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of the resolver: what pip would install for a set of requirements."""

import asyncio
import gc
import sys
import threading
import weakref
from collections.abc import Coroutine, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Final, Never

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import NormalizedName, canonicalize_name
from packaging.version import Version
from typing_extensions import override

from artiwarm.index import UNAVAILABLE, Releases
from artiwarm.metadata import Dependencies
from artiwarm.resolve import (
    Candidate,
    Need,
    Resolution,
    Selector,
    _AbandonedError,
    _Expansion,
    _NotLoadedError,
    _Pick,
    _Supply,
    _Watch,
    _Workspace,
    resolve,
    run_all,
)
from artiwarm.targets import System, Target
from tests.fake_pypi import LINUX, MemoryCatalog, dist_file, releases_of

TARGET: Final = Target("3.12", LINUX)
# The system of a target: it tells neither its release nor its version.
UNTOLD: Final = System()
A: Final = canonicalize_name("a")
MANYLINUX: Final = "a-1-cp312-cp312-manylinux_2_17_x86_64.whl"
# The same wheel under both names of its platform: no better and no worse.
MANYLINUX_TWICE: Final = (
    "a-1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
)
WINDOWS: Final = "a-1-cp312-cp312-win_amd64.whl"
# The two patch releases that a target named "3.12" stands for: the Python
# version of the target, and which of its interpreters.
NEWEST_3_12: Final = ("3.12", 0)
FIRST_3_12: Final = ("3.12", 1)
# More digits than Python turns into a number.
ABSURD: Final = "9" * 5000
# Requirements on b that cannot be compared with any version: where N stands,
# each has that number.
ABSURD_REQUIREMENTS: Final = (
    "b>=1N",
    "b==N",
    "b<N",
    "b~=N.0",
    "b!=N",
    "b===N",
    "b>N",
    "b<=N",
    "b==N.*",
    "b>=1,<N",
    "b<N,>=1",
    "b[x]>=N",
)


def needs(*requirements: str) -> list[Need]:
    return [Need.of(Requirement(requirement)) for requirement in requirements]


def absurd(written: str) -> str:
    """Write the number that Python refuses to read where N stands."""
    return written.replace("N", ABSURD)


def extras(*names: str) -> frozenset[NormalizedName]:
    return frozenset(canonicalize_name(name) for name in names)


def selector(
    target: Target = TARGET,
    *,
    patch: int = 0,
    system: System = UNTOLD,
    sdists: bool = True,
    exclude: Sequence[str] = (),
) -> Selector:
    """Describe an installation on one of a target's patch releases."""
    interpreter = target.interpreters[patch].on(system)
    return Selector(target, interpreter, sdists=sdists, exclude=extras(*exclude))


def on(python: str, patch: int) -> Selector:
    """Describe an installation on one patch release of a Python on Linux."""
    return selector(Target(python, LINUX), patch=patch)


def release(catalog: MemoryCatalog, name: str, *requires: str) -> None:
    """Add a release that is one wheel for every platform."""
    catalog.add(f"{name}-py3-none-any.whl", requires=requires)


def versions(found: Resolution) -> dict[str, str]:
    return {pin.project: str(pin.version) for pin in found.pins}


def files(found: Resolution) -> list[str]:
    return [pin.file.filename for pin in found.pins]


def asking(found: Resolution) -> set[tuple[str, tuple[str, ...]]]:
    """Give the markers that ask for the system, each with its extras."""
    return {
        (marker.text, tuple(sorted(marker.extras))) for marker in found.system_markers
    }


@pytest.fixture
def catalog() -> MemoryCatalog:
    return MemoryCatalog()


# -- dependencies ---------------------------------------------------------------


async def test_dependencies_are_followed_all_the_way_down(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", "b>=1")
    release(catalog, "b-1", "c")
    release(catalog, "c-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "1", "c": "1"}
    assert found.consistent
    assert not found.unreadable
    assert not found.patch_sensitive
    assert not found.system_markers


async def test_pins_start_with_the_requirements_and_go_outwards_from_there(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "d-1", "b")
    release(catalog, "a-1", "c")
    release(catalog, "c-1", "e")
    release(catalog, "b-1")
    release(catalog, "e-1")
    found = await resolve(needs("d", "a"), selector(), catalog)
    assert [pin.project for pin in found.pins] == ["d", "a", "b", "c", "e"]


async def test_pins_keep_the_order_of_the_requirements_when_one_asks_for_extras(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", 'c; extra == "x"')
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a[x]", "b"), selector(), catalog)
    assert [pin.project for pin in found.pins] == ["a", "b", "c"]


async def test_what_one_release_requires_is_pinned_in_the_order_of_the_names(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", "g", "c", "h", "e", "b", "f", "d")
    for name in "bcdefgh":
        release(catalog, f"{name}-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert [pin.project for pin in found.pins] == list("abcdefgh")


async def test_a_project_that_two_others_need_is_pinned_once(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", "c>=1")
    release(catalog, "b-1", "c<3")
    release(catalog, "c-1")
    found = await resolve(needs("a", "b", "a"), selector(), catalog)
    assert files(found) == [
        "a-1-py3-none-any.whl",
        "b-1-py3-none-any.whl",
        "c-1-py3-none-any.whl",
    ]


async def test_projects_that_need_each_other_are_each_pinned_once(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", "b")
    release(catalog, "b-1", "c")
    release(catalog, "c-1", "a>=1")
    found = await resolve(needs("b"), selector(), catalog)
    assert found.consistent
    assert [pin.project for pin in found.pins] == ["b", "c", "a"]


async def test_nothing_to_install_is_a_solution_without_pins(
    catalog: MemoryCatalog,
) -> None:
    assert await resolve([], selector(), catalog) == Resolution()


async def test_the_newest_release_that_every_requirement_admits_is_taken(
    catalog: MemoryCatalog,
) -> None:
    for version in ("1", "2", "3", "4"):
        release(catalog, f"a-{version}")
    release(catalog, "b-1", "a!=3")
    found = await resolve(needs("a<4", "b"), selector(), catalog)
    assert versions(found) == {"a": "2", "b": "1"}


async def test_a_need_below_a_version_gets_the_release_before_it(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1")
    release(catalog, "a-2")
    release(catalog, "a-3")
    earlier = [replace(need, below=Version("3")) for need in needs("a")]
    assert versions(await resolve(earlier, selector(), catalog)) == {"a": "2"}


# -- going back to older releases -----------------------------------------------


async def test_an_older_release_is_taken_when_the_newest_cannot_be_combined(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1", "b")
    release(catalog, "b-2")
    release(catalog, "b-1")
    found = await resolve(needs("a", "b>=2"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "b": "2"}


@pytest.mark.parametrize(
    ("requirements", "pinned"),
    [
        (["a", "b"], {"a": "2", "b": "1"}),
        (["b", "a"], {"b": "2", "a": "1"}),
        (["a", "b", "a"], {"a": "2", "b": "1"}),
        (["b", "a", "b"], {"b": "2", "a": "1"}),
    ],
)
async def test_the_requirement_given_first_gets_its_newest_release(
    catalog: MemoryCatalog, requirements: list[str], pinned: dict[str, str]
) -> None:
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1")
    release(catalog, "b-2", "a<2")
    release(catalog, "b-1")
    found = await resolve(needs(*requirements), selector(), catalog)
    assert found.consistent
    assert versions(found) == pinned


async def test_a_conflict_that_shows_up_late_undoes_the_pin_that_caused_it(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1", "b")
    release(catalog, "c-1", "b>=2")
    release(catalog, "b-2")
    release(catalog, "b-1")
    found = await resolve(needs("a", "c"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "c": "1", "b": "2"}


async def test_the_search_goes_back_as_many_releases_as_it_takes(
    catalog: MemoryCatalog,
) -> None:
    # Every release of a but the first needs c, which needs an older b than asked.
    for version in range(2, 7):
        release(catalog, f"a-{version}", "c")
    release(catalog, "a-1")
    release(catalog, "c-1", "b<2")
    release(catalog, "b-2")
    release(catalog, "b-1")
    release(catalog, "z-1")
    found = await resolve(needs("a", "b>=2", "z"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "b": "2", "z": "1"}


async def test_what_only_a_release_that_was_given_up_needs_is_not_pinned(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "d")
    release(catalog, "a-1")
    release(catalog, "c-1", "a<2")
    release(catalog, "d-1")
    found = await resolve(needs("a", "c"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "c": "1"}


async def test_a_dead_end_that_only_a_given_up_release_led_to_does_not_end_the_search(
    catalog: MemoryCatalog,
) -> None:
    # c rules a-2 out after d was asked for on its behalf. Nothing asks for d
    # any more when the search finds that d leads nowhere.
    release(catalog, "a-2", "d")
    release(catalog, "a-1")
    release(catalog, "c-1", "a<2")
    release(catalog, "d-1", "e")
    release(catalog, "e-1", "missing")
    found = await resolve(needs("a", "c"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "c": "1"}


async def test_projects_that_only_need_each_other_are_not_pinned(
    catalog: MemoryCatalog,
) -> None:
    # Only a-2, which is given up, needed d. What is left is d and e, each
    # needed by the other and by nothing that is installed.
    release(catalog, "a-2", "d")
    release(catalog, "a-1")
    release(catalog, "c-1", "a<2")
    release(catalog, "d-1", "e")
    release(catalog, "e-1", "d")
    found = await resolve(needs("a", "c"), selector(), catalog)
    assert found.consistent
    assert files(found) == ["a-1-py3-none-any.whl", "c-1-py3-none-any.whl"]


async def test_projects_that_need_each_other_are_pinned_when_a_pin_needs_one_of_them(
    catalog: MemoryCatalog,
) -> None:
    # As before, but c-1 needs e as well, and e needs d.
    release(catalog, "a-2", "d")
    release(catalog, "a-1")
    release(catalog, "c-1", "a<2", "e")
    release(catalog, "d-1", "e")
    release(catalog, "e-1", "d")
    found = await resolve(needs("a", "c"), selector(), catalog)
    assert found.consistent
    assert [pin.project for pin in found.pins] == ["a", "c", "e", "d"]


async def test_extras_that_nothing_asks_for_any_more_do_not_send_the_search_back(
    catalog: MemoryCatalog,
) -> None:
    # c-3 wants b[x] other than b-2, and is given up for what b-1 requires
    # with its extra. Nothing asks for b[x] any more then. pip 26.3.1 still
    # finds candidates for it, the releases of b itself, and keeps b-1; a
    # search that finds none goes further back and ends with b-2.
    release(catalog, "a-3", "c[x]<4", "d[x]<3")
    release(catalog, "b-2")
    release(catalog, "b-1", 'e[x]==3; extra == "x"')
    release(catalog, "c-3", "b[x]!=2")
    release(catalog, "c-1")
    release(catalog, "d-2", "b")
    release(catalog, "e-3", "d[x]>=3")
    found = await resolve(needs("a[x]"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "3", "c": "1", "d": "2", "b": "1"}


async def test_extras_that_nothing_asks_for_follow_the_release_other_extras_require(
    catalog: MemoryCatalog,
) -> None:
    # Nothing asks for d[x] any more when the search has gone back, while d-2
    # with its extra y still holds d to that release. pip 26.3.1 then offers
    # d-2 with x alone, which it has given up, goes further back and ends
    # with a-2; offered the releases of d itself, the search ends with a-3.
    release(catalog, "a-3", "d[y]<4")
    release(catalog, "a-2")
    release(catalog, "b-2", "a==2")
    release(catalog, "c-2", 'a[y]!=2; extra == "x"', "d[x]")
    release(catalog, "c-1")
    release(catalog, "d-2", 'b[y]==2; extra == "x"', "c[x]<4")
    found = await resolve(needs("a[x]"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "2"}


async def test_what_pip_leaves_out_after_pinning_a_release_twice_is_left_out(
    catalog: MemoryCatalog,
) -> None:
    # The aim is what pip downloads, and pip 26.3.1 installs b-1 and d-2 here,
    # without the a that d-2 requires. b-2 asked for d[x] and is given up.
    # For the d[x] that nothing asks for any more pip offers the releases of
    # d itself, and pins d-2 a second time in its place. What d-2 requires
    # then hangs on that second pin, which no requirement leads to.
    release(catalog, "a-3")
    release(catalog, "b-2", "d[x]<3")
    release(catalog, "b-1", "d")
    release(catalog, "d-2", "a[x]>=3", "b[x]==1", 'e; extra == "x"')
    release(catalog, "e-3", "c[x]>=3")
    found = await resolve(needs("b"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"b": "1", "d": "2"}


async def test_a_search_that_ends_with_two_releases_of_one_project_has_no_solution(
    catalog: MemoryCatalog,
) -> None:
    # Nothing asks for e[x] any more when the search has gone back, and like
    # pip it pins e-3 in its place. Then e-1 is pinned, which asks for e[x]
    # with its extra y, and e-3 stays. pip 26.3.1 ends on an internal error
    # there ("Candidate is not for this requirement e vs e[x]").
    release(
        catalog,
        "a-3",
        'b[y]; extra == "y"',
        "c[y]",
        'e[y]; extra == "y"',
        "f[x,y]>=1",
    )
    release(catalog, "b-2", 'c; extra == "y"')
    release(catalog, "c-2", "e[x]")
    release(catalog, "c-1")
    release(catalog, "e-1", "c[x]<2", 'e[x]; extra == "y"')
    release(catalog, "e-3", 'd[x]!=1; extra == "y"')
    release(catalog, "f-2", 'a[y]; extra == "x"', "e")
    found = await resolve(needs("a"), selector(), catalog)
    assert not found.consistent
    assert versions(found) == {"a": "3", "c": "2", "f": "2", "e": "3", "b": "2"}


async def test_a_dependency_without_a_file_for_the_target_rules_a_release_out(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "b")
    release(catalog, "a-1")
    catalog.add("b-1-cp312-cp312-win_amd64.whl")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1"}


async def test_a_dependency_that_the_index_does_not_have_rules_a_release_out(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "missing")
    release(catalog, "a-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1"}


# -- the order in which projects are worked on ----------------------------------


# The pins are what pip 26.3.1 installs from each index. Every index comes out
# differently, or without a solution, when the search leaves out the part of
# pip's order that it is named for.
@pytest.mark.parametrize(
    ("requirements", "index", "pinned"),
    [
        pytest.param(
            ["b[x]", "d!=1"],
            {
                "a-3": ["d[x]==1"],
                "b-3": ["a[x]==3"],
                "b-2": ["c==1"],
                "b-1": [],
                "c-1": ["a>=3"],
                "d-2": [],
            },
            {"b": "1", "d": "2"},
            id="first what a release with extras requires of its own project",
        ),
        pytest.param(
            ["a<4"],
            {
                "a-2": ["c<=4", "e==3"],
                "c-3": ["d==1.*"],
                "c-1": ["d<=4"],
                "d-2": [],
                "d-1": [],
                "e-3": ["c==1.*"],
            },
            {"a": "2", "c": "1", "e": "3", "d": "2"},
            id="then what is pinned to one version",
        ),
        pytest.param(
            ["a", "b===2"],
            {
                "a-3": ["e<=3"],
                "b-2": ["e==1.*"],
                "d-3": [],
                "d-2": [],
                "e-2": ["d==2.*"],
                "e-1": ["d>=2"],
            },
            {"a": "3", "b": "2", "e": "1", "d": "3"},
            id="=== pins to one version too",
        ),
        pytest.param(
            ["a"],
            {
                "a-3": ["b==1", "e==3.*"],
                "a-2": ["b", "e"],
                "b-3": [],
                "b-1": ["a<3"],
                "e-3": ["a===3"],
                "e-2": [],
            },
            {"a": "2", "b": "1", "e": "2"},
            id="== with a wildcard does not",
        ),
        pytest.param(
            ["c>=1", "a<4"],
            {
                "a-2": ["b<=2"],
                "a-1": [],
                "b-3": [],
                "b-1": [],
                "c-3": ["b==3.*"],
                "c-1": [],
            },
            {"c": "1", "a": "2", "b": "1"},
            id="then what has an upper limit",
        ),
        pytest.param(
            ["a", "c"],
            {
                "a-3": ["b<=2"],
                "a-2": [],
                "b-3": [],
                "b-2": [],
                "c-3": ["a===2", "e<=2"],
                "e-2": ["b<=3"],
            },
            {"a": "2", "c": "3", "e": "2", "b": "2"},
            id="<= is an upper limit too",
        ),
        pytest.param(
            ["e[y]!=1", "d"],
            {
                "e-3": ["c>=1", "d<2"],
                "e-2": [],
                "c-2": ["d==2"],
                "d-3": [],
                "d-2": [],
                "d-1": [],
            },
            {"e": "2", "d": "3"},
            id="the extras of a requirement like any dependency",
        ),
        pytest.param(
            ["c[x]!=2", "b[x]"],
            {
                "b-3": ['c[x]==1; extra == "x"'],
                "b-2": [],
                "c-3": [],
                "c-1": [],
            },
            {"c": "1", "b": "3"},
            id="its project in the place of the requirement",
        ),
        pytest.param(
            ["a"],
            {
                "a-3": ["b", "d>=2"],
                "b-3": ["e==2.*"],
                "b-2": [],
                "d-3": ["e>=3"],
                "d-2": [],
                "e-3": [],
                "e-2": [],
            },
            {"a": "3", "b": "2", "d": "3", "e": "3"},
            id="what is limited at all before what is not",
        ),
        pytest.param(
            ["c", "a>=3"],
            {
                "a-3": ["d==3.*", "e~=2.0"],
                "c-3": [],
                "c-2": ["a==2.*"],
                "c-1": ["e~=3.0"],
                "d-3": ["e"],
                "e-3": ["c~=2.0"],
                "e-2": ["c<=2"],
            },
            {"c": "1", "a": "3", "d": "3", "e": "2"},
            id="before all of that what kept conflicting",
        ),
        pytest.param(
            ["b<4", "c<=2"],
            {
                "a-3": ["d==2.*"],
                "a-2": [],
                "b-3": ["a", "d>=2"],
                "c-2": ["a~=3.0", "e"],
                "c-1": ["a==2"],
                "d-3": [],
                "d-2": ["a>=2"],
                "e-3": ["a<=2"],
            },
            {"b": "3", "c": "1", "a": "2", "d": "3"},
            id="not yet what was part of four conflicts",
        ),
        pytest.param(
            ["b", "a!=3", "c<=4"],
            {
                "a-4": [],
                "a-2": ["f!=2"],
                "a-1": ["f==1.*"],
                "b-3": ["f<=4"],
                "b-2": [],
                "c-4": ["a==2"],
                "c-3": [],
                "c-1": [],
                "d-4": ["g!=3"],
                "f-2": ["d>=3"],
                "g-1": ["c===2"],
            },
            {"b": "2", "a": "4", "c": "3"},
            id="but what was part of five",
        ),
        pytest.param(
            ["a!=1", "c"],
            {
                "a-3": ["e"],
                "a-2": ["d==2"],
                "c-3": ["a!=3", "e<=4"],
                "c-1": [],
                "e-3": ["a"],
                "e-1": ["c<2"],
            },
            {"a": "3", "c": "1", "e": "3"},
            id="and only what just conflicted, if anything did",
        ),
    ],
)
async def test_projects_are_worked_on_in_the_order_pip_takes_them(
    catalog: MemoryCatalog,
    requirements: list[str],
    index: dict[str, list[str]],
    pinned: dict[str, str],
) -> None:
    for name, requires in index.items():
        release(catalog, name, *requires)
    found = await resolve(needs(*requirements), selector(), catalog)
    assert found.consistent
    assert versions(found) == pinned


# For pip a requirement that has to stay below a version is written with "<"
# and that version. The pins are what pip 26.3.1 installs from each index for
# the requirement written so. Every index comes out differently when the limit
# does not count in pip's order at all. The cases named for a part of that
# order also do when the limit counts wrongly in that part, and the one with a
# specifier of its own when the limit counts only for a requirement without
# one.
@pytest.mark.parametrize(
    ("requirement", "below", "index", "pinned"),
    [
        pytest.param(
            "a",
            "4",
            {
                "a-4": [],
                "a-3": ["e"],
                "a-2": [],
                "b-2": ["e==3"],
                "e-4": ["a!=3", "b<=2"],
                "e-3": [],
            },
            {"a": "2"},
            id="as an upper limit",
        ),
        pytest.param(
            "c[x]",
            "3",
            {
                "c-3": [],
                "c-2": ["a>=1", 'b<2; extra == "x"'],
                "c-1": [],
                "a-2": ["b>=2"],
                "a-1": [],
                "b-2": [],
                "b-1": [],
            },
            {"c": "2", "a": "1", "b": "1"},
            id="on the extras of the requirement as well",
        ),
        pytest.param(
            "a[x]",
            "3",
            {
                "a-3": [],
                "a-2": ["b<=2", 'c<2; extra == "x"'],
                "a-1": [],
                "b-2": ["c>=2"],
                "b-1": [],
                "c-2": [],
                "c-1": [],
            },
            {"a": "2", "b": "1", "c": "1"},
            id="as a limit at all",
        ),
        pytest.param(
            "a[x]>=1",
            "6",
            {
                "a-5": ["b[x]<6"],
                "a-1": [],
                "b-5": ["c==3"],
                "b-3": [],
                "c-3": ["a==1"],
            },
            {"a": "5", "b": "3"},
            id="beside a specifier of the requirement itself",
        ),
        pytest.param(
            "c[x]",
            "3",
            {
                "c-3": [],
                "c-2": ["a>=1", "b<4"],
                "c-1": [],
                "a-3": ["b<=2"],
                "b-3": ["c==1.*"],
                "b-2": [],
            },
            {"c": "1"},
            id="but not as a pin to one version",
        ),
    ],
)
async def test_a_limit_below_a_version_counts_in_pips_order_as_less_than_does(
    catalog: MemoryCatalog,
    requirement: str,
    below: str,
    index: dict[str, list[str]],
    pinned: dict[str, str],
) -> None:
    for name, requires in index.items():
        release(catalog, name, *requires)
    (need,) = needs(requirement)
    limited = replace(need, below=Version(below))
    found = await resolve([limited], selector(), catalog)
    assert found.consistent
    assert versions(found) == pinned


async def test_a_limit_below_a_version_counts_beside_a_requirement_without_one(
    catalog: MemoryCatalog,
) -> None:
    # pip 26.3.1 installs a-2 for "a" and "a<4" together, in either order, as
    # it does for "a<4" alone: the limit counts whichever of the requirements
    # on the project has it. Without it in pip's order, a-3 comes out.
    release(catalog, "a-4")
    release(catalog, "a-3", "e")
    release(catalog, "a-2")
    release(catalog, "b-2", "e==3")
    release(catalog, "e-4", "a!=3", "b<=2")
    release(catalog, "e-3")
    (unlimited,) = needs("a")
    limited = replace(unlimited, below=Version("4"))
    for requirements in ([unlimited, limited], [limited, unlimited]):
        found = await resolve(requirements, selector(), catalog)
        assert found.consistent
        assert versions(found) == {"a": "2"}


# -- Requires-Python ------------------------------------------------------------


async def test_a_file_the_index_page_rules_out_is_never_looked_into(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-2-py3-none-any.whl", requires_python=">=3.13")
    catalog.add("a-1-py3-none-any.whl", requires_python=">=3.8")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1"}
    assert "a-2-py3-none-any.whl" not in catalog.asked


async def test_a_release_whose_own_metadata_rules_the_interpreter_out_is_given_up(
    catalog: MemoryCatalog,
) -> None:
    catalog.add(
        "a-2-py3-none-any.whl",
        requires=["b"],
        requires_python=">=3.13",
        page_requires_python="",
    )
    catalog.add("a-1-py3-none-any.whl")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1"}
    # The newest release was looked into, and nothing was asked about what it
    # needs: neither its requirements nor, as if it were a project, the Python.
    assert set(catalog.asked) == {
        "a",
        "a-2-py3-none-any.whl",
        "a-1-py3-none-any.whl",
    }


async def test_a_project_whose_metadata_always_rules_the_interpreter_out_has_no_pins(
    catalog: MemoryCatalog,
) -> None:
    catalog.add(
        "a-1-py3-none-any.whl", requires_python="<3.12", page_requires_python=""
    )
    found = await resolve(needs("a"), selector(), catalog)
    assert found == Resolution((), consistent=False)


async def test_the_wheel_is_passed_over_when_the_page_allows_only_the_sdist(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-1-py3-none-any.whl", requires_python=">=3.13")
    catalog.add("a-1.tar.gz")
    found = await resolve(needs("a"), selector(), catalog)
    assert files(found) == ["a-1.tar.gz"]


async def test_nothing_is_asked_about_the_interpreter_that_a_release_requires(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-1-py3-none-any.whl", requires=["b"], requires_python=">=3.8")
    catalog.add("b-1-py3-none-any.whl", requires_python=">=3")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert files(found) == ["a-1-py3-none-any.whl", "b-1-py3-none-any.whl"]
    assert set(catalog.asked) == {
        "a",
        "a-1-py3-none-any.whl",
        "b",
        "b-1-py3-none-any.whl",
    }


async def test_a_python_requirement_that_is_met_counts_when_the_search_goes_back(
    catalog: MemoryCatalog,
) -> None:
    # b-2 states a Python requirement that the interpreter meets. When d-1
    # turns out to require a newer Python, pip holds every release that asks
    # something of the interpreter responsible, and gives up b-2, not e-2.
    release(catalog, "e-2", "d")
    release(catalog, "e-1")
    catalog.add("b-2-py3-none-any.whl", requires_python=">=3.8")
    release(catalog, "b-1", "d>=3")
    catalog.add(
        "d-1-py3-none-any.whl", requires_python=">=3.13", page_requires_python=""
    )
    release(catalog, "d-4b1")
    found = await resolve(needs("e", "b"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"e": "2", "b": "1", "d": "4b1"}


async def test_a_met_python_requirement_can_cost_the_solution_as_in_pip() -> None:
    def index(requires_python: str) -> MemoryCatalog:
        catalog = MemoryCatalog()
        release(catalog, "a-2")
        release(catalog, "a-1", "e")
        release(catalog, "b-3", "d")
        catalog.add(
            "d-3rc1-py3-none-any.whl",
            requires=["a==1"],
            requires_python=requires_python,
        )
        release(catalog, "d-2rc1")
        release(catalog, "e-1", "d===3")
        return catalog

    without = await resolve(needs("b", "a"), selector(), index(""))
    assert without.consistent
    assert versions(without) == {"b": "3", "a": "2", "d": "2rc1"}
    # With a Python requirement on d-3rc1 the interpreter is one of the pins
    # that pip's search goes back over, and pip ends without a solution.
    stated = await resolve(needs("b", "a"), selector(), index(">=3.8"))
    assert not stated.consistent


async def test_what_a_release_asks_of_the_interpreter_is_settled_before_any_project(
    catalog: MemoryCatalog,
) -> None:
    # pip 26.3.1 ends with these pins. A search that takes the interpreter in
    # its turn among the projects goes back another way and finds no solution.
    catalog.add(
        "a-1-py3-none-any.whl",
        requires=['d[x]==2; extra == "x"'],
        requires_python=">=3.9",
    )
    release(catalog, "c-3", "a[x]>=3")
    release(catalog, "c-2", "a[x]", 'd<2; extra == "x"')
    release(catalog, "c-1", "d<2")
    release(catalog, "d-1")
    found = await resolve(needs("a<2", "c[x]>=1"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "c": "1", "d": "1"}


async def test_the_interpreter_is_not_pinned_again_where_the_search_gave_it_up(
    catalog: MemoryCatalog,
) -> None:
    # pip 26.3.1 ends with these pins. A search that goes back over the
    # interpreter and then offers it once more finds no solution.
    release(catalog, "a-1")
    catalog.add(
        "b-2-py3-none-any.whl",
        requires=['a==1; extra == "x"', "c[x]!=1"],
        requires_python=">=3.8",
    )
    release(catalog, "b-1", 'c==1; extra == "x"')
    release(catalog, "c-3", 'a[x]==3; extra == "x"', "d==2")
    release(catalog, "c-1")
    release(catalog, "d-2", "b[x]==2")
    found = await resolve(needs("c[x]>=1", "b[x]<3"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"c": "1", "b": "1"}


async def test_a_release_with_extras_asks_nothing_of_the_interpreter_by_itself(
    catalog: MemoryCatalog,
) -> None:
    # As in pip, only d-2 itself requires another Python, not d-2 with its
    # extra, which is taken first and given up for d-2. pip 26.3.1 ends with
    # these pins; a search that refuses d-2 with its extra outright keeps a-2
    # and b-3.
    release(catalog, "a-3", "d[x]")
    release(catalog, "a-2")
    release(catalog, "b-3", "a!=3")
    release(catalog, "b-1")
    release(catalog, "c-2")
    catalog.add(
        "d-2-py3-none-any.whl", requires_python=">=3.13", page_requires_python=""
    )
    release(catalog, "d-1")
    found = await resolve(needs("c[x]", "a[x]>=1", "b[x]!=2"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"c": "2", "a": "3", "b": "1", "d": "1"}


@pytest.mark.parametrize("requirement", ["a", "a[x]"])
async def test_without_a_solution_a_release_that_needs_another_python_is_passed_over(
    catalog: MemoryCatalog, requirement: str
) -> None:
    catalog.add(
        "a-2-py3-none-any.whl", requires_python=">=3.13", page_requires_python=""
    )
    release(catalog, "a-1", "b", "missing")
    release(catalog, "b-1")
    found = await resolve(needs(requirement), selector(), catalog)
    assert not found.consistent
    assert files(found) == ["a-1-py3-none-any.whl", "b-1-py3-none-any.whl"]


# -- extras ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("requirement", "pinned"),
    [
        ("a", ["a", "c"]),
        ("a[x]", ["a", "b", "c"]),
        ("a[X,y]", ["a", "b", "c", "d"]),
        ("a[nope]", ["a", "c"]),
    ],
)
async def test_an_extra_brings_its_requirements_and_the_project_once(
    catalog: MemoryCatalog, requirement: str, pinned: list[str]
) -> None:
    release(catalog, "a-1", 'b; extra == "x"', "c", 'd; extra == "y"')
    release(catalog, "b-1")
    release(catalog, "c-1")
    release(catalog, "d-1")
    found = await resolve(needs(requirement), selector(), catalog)
    assert found.consistent
    assert [pin.project for pin in found.pins] == pinned
    assert files(found)[0] == "a-1-py3-none-any.whl"


async def test_a_limit_on_a_project_with_extras_limits_the_project_itself(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", 'c; extra == "x"')
    release(catalog, "a-1", 'b; extra == "x"')
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a[x]<2"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "1"}


async def test_a_limit_on_a_project_with_extras_is_also_a_requirement_for_the_project(
    catalog: MemoryCatalog,
) -> None:
    # pip hands `a>=1` to the search as a requirement of its own beside
    # `a[x]>=1`, and with it pip 26.3.1 ends on a-1 here. Asked for the extras
    # alone, the search ends on a-2.
    release(catalog, "a-3", "b[x]")
    release(catalog, "a-2")
    release(catalog, "a-1")
    release(catalog, "b-2", "a==1")
    found = await resolve(needs("a[x]>=1"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1"}


async def test_a_project_and_its_extras_get_the_same_version(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2")
    release(catalog, "a-1", 'b; extra == "x"')
    release(catalog, "b-1", "c")
    release(catalog, "c-1")
    found = await resolve(needs("a[x]", "a<2"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "b": "1", "c": "1"}


async def test_what_another_project_asks_of_a_project_also_holds_for_its_extras(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", 'c; extra == "x"')
    release(catalog, "a-1", 'b; extra == "x"')
    release(catalog, "b-1")
    release(catalog, "c-1")
    release(catalog, "z-1", "a<2")
    found = await resolve(needs("z", "a[x]"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"z": "1", "a": "1", "b": "1"}


async def test_an_extra_may_ask_for_other_extras_of_the_same_project(
    catalog: MemoryCatalog,
) -> None:
    release(
        catalog,
        "a-1",
        'b; extra == "x"',
        'c; extra == "y"',
        'a[x,y]; extra == "all"',
    )
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a[all]"), selector(), catalog)
    assert found.consistent
    assert [pin.project for pin in found.pins] == ["a", "b", "c"]


async def test_a_dependency_may_ask_for_extras(catalog: MemoryCatalog) -> None:
    release(catalog, "a-1", "b[x]>=2")
    release(catalog, "b-3", 'c; extra == "x"')
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "3", "c": "1"}


async def test_an_extra_requirement_must_also_apply_on_the_target(
    catalog: MemoryCatalog,
) -> None:
    release(
        catalog,
        "a-1",
        'b; extra == "x" and sys_platform == "win32"',
        'c; extra == "x" and sys_platform == "linux"',
    )
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a[x]"), selector(), catalog)
    assert versions(found) == {"a": "1", "c": "1"}


# -- which requirements apply ---------------------------------------------------


@pytest.mark.parametrize(
    ("marker", "applies"),
    [
        ('sys_platform == "linux"', True),
        ('sys_platform == "win32"', False),
        ('platform_machine == "x86_64"', True),
        ('os_name == "nt"', False),
        ('python_version >= "3.12"', True),
        ('python_version < "3.12"', False),
        ('extra == "x"', False),
    ],
)
async def test_a_requirement_is_followed_when_its_marker_holds_on_the_target(
    catalog: MemoryCatalog, marker: str, *, applies: bool
) -> None:
    release(catalog, "a-1", f"b; {marker}")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert ("b" in versions(found)) is applies
    assert ("b" in catalog.asked) is applies


async def test_a_requirement_with_a_url_is_not_followed(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", "b @ https://example.org/b-1-py3-none-any.whl", "c")
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "c": "1"}
    assert "b" not in catalog.asked


async def test_an_excluded_project_is_not_followed(catalog: MemoryCatalog) -> None:
    release(catalog, "a-1", "Big_Data>=1", "c")
    release(catalog, "big_data-1")
    release(catalog, "c-1")
    found = await resolve(needs("a"), selector(exclude=["big-data"]), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "c": "1"}
    assert "big-data" not in catalog.asked


# -- pre-releases (PEP 440) -----------------------------------------------------


@pytest.mark.parametrize(
    ("requirement", "chosen"),
    [
        pytest.param("a", "2.0", id="a final release fits"),
        pytest.param("a>=1.0rc1", "3.0rc1", id="the requirement names a pre-release"),
        pytest.param("a>2.0", "3.0rc1", id="no final release fits"),
        pytest.param("a<2.0,!=1.0", "1.0rc1", id="every final release is ruled out"),
        pytest.param("a==3.0rc1", "3.0rc1", id="the pre-release is asked for"),
    ],
)
async def test_a_pre_release_is_taken_only_when_asked_for_or_nothing_else_fits(
    catalog: MemoryCatalog, requirement: str, chosen: str
) -> None:
    for version in ("1.0rc1", "1.0", "2.0", "3.0rc1"):
        release(catalog, f"a-{version}")
    found = await resolve(needs(requirement), selector(), catalog)
    assert versions(found) == {"a": chosen}


async def test_a_project_with_nothing_but_pre_releases_gets_the_newest(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1.0a1")
    release(catalog, "a-1.0b2")
    found = await resolve(needs("a"), selector(), catalog)
    assert versions(found) == {"a": "1.0b2"}


async def test_a_pre_release_that_a_dependency_names_is_taken(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1.0")
    release(catalog, "a-2.0rc1")
    release(catalog, "b-1", "a>=2.0rc1")
    found = await resolve(needs("a", "b"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "2.0rc1", "b": "1"}


async def test_a_final_release_that_does_not_install_holds_no_pre_release_back(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-1.0-cp312-cp312-win_amd64.whl")
    release(catalog, "a-2.0rc1")
    found = await resolve(needs("a"), selector(), catalog)
    assert versions(found) == {"a": "2.0rc1"}


async def test_a_yanked_final_release_still_holds_pre_releases_back(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-1.0-py3-none-any.whl", yanked=True)
    release(catalog, "a-2.0rc1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found == Resolution((), consistent=False)


@pytest.mark.parametrize("requirements", [["a>=2.0rc1", "a[x]"], ["a[x]", "a>=2.0rc1"]])
async def test_a_pre_release_asked_of_a_project_is_also_taken_for_its_extras(
    catalog: MemoryCatalog, requirements: list[str]
) -> None:
    release(catalog, "a-1.0")
    release(catalog, "a-2.0rc1", 'b; extra == "x"')
    release(catalog, "b-1")
    found = await resolve(needs(*requirements), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "2.0rc1", "b": "1"}


async def test_a_pre_release_with_extras_brings_the_same_pre_release(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1.0rc1", 'b; extra == "x"')
    release(catalog, "b-1")
    found = await resolve(needs("a[x]"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1.0rc1", "b": "1"}


# -- yanked files (PEP 592) -----------------------------------------------------


@pytest.mark.parametrize(
    ("requirement", "pinned"),
    [
        ("a", {"a": "1"}),
        ("a<3", {"a": "1"}),
        ("a==2", {"a": "2"}),
        ("a===2", {"a": "2"}),
        ("a>=1,==2", {"a": "2"}),
        ("a==2.*", {}),
        ("a>=2", {}),
        ("a~=2.0", {}),
    ],
)
async def test_a_yanked_release_is_taken_only_when_a_requirement_pins_it(
    catalog: MemoryCatalog, requirement: str, pinned: dict[str, str]
) -> None:
    catalog.add("a-2-py3-none-any.whl", yanked=True)
    release(catalog, "a-1")
    found = await resolve(needs(requirement), selector(), catalog)
    assert versions(found) == pinned
    assert found.consistent is bool(pinned)


async def test_a_yanked_release_is_not_taken_while_another_one_fits_the_pin(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-2-py3-none-any.whl", yanked=True)
    release(catalog, "a-2+patched")
    found = await resolve(needs("a==2"), selector(), catalog)
    assert files(found) == ["a-2+patched-py3-none-any.whl"]


async def test_a_yanked_release_does_not_stand_in_for_one_that_cannot_be_installed(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-2-py3-none-any.whl", yanked=True)
    release(catalog, "a-2+patched", "missing")
    found = await resolve(needs("a==2"), selector(), catalog)
    assert not found.consistent
    assert files(found) == ["a-2+patched-py3-none-any.whl"]


async def test_a_yanked_release_does_not_stand_in_for_one_that_was_given_up_later(
    catalog: MemoryCatalog,
) -> None:
    # The release that fits the pin is given up only when b turns out to lead
    # nowhere. It still fits the pin, so the yanked one is not offered.
    catalog.add("a-2-py3-none-any.whl", yanked=True)
    release(catalog, "a-2+patched", "b")
    release(catalog, "b-1", "missing")
    found = await resolve(needs("a==2"), selector(), catalog)
    assert not found.consistent
    assert files(found) == ["a-2+patched-py3-none-any.whl", "b-1-py3-none-any.whl"]


async def test_a_yanked_release_does_not_stand_in_for_a_dependency_that_was_given_up(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "z-2", "a==2")
    release(catalog, "z-1")
    catalog.add("a-2-py3-none-any.whl", yanked=True)
    release(catalog, "a-2+patched", "b")
    release(catalog, "b-1", "missing")
    found = await resolve(needs("z"), selector(), catalog)
    assert found.consistent
    assert files(found) == ["z-1-py3-none-any.whl"]


@pytest.mark.parametrize(
    ("yanked", "others", "requirement", "chosen"),
    [
        pytest.param(
            ["a-2-1-py3-none-any.whl"],
            ["a-2-py3-none-any.whl"],
            "a",
            "a-2-py3-none-any.whl",
            id="another wheel of the release, though the yanked one is better",
        ),
        pytest.param(
            ["a-2-py3-none-any.whl"],
            ["a-2.tar.gz"],
            "a",
            "a-2.tar.gz",
            id="the sdist of the release",
        ),
        pytest.param(
            ["a-2-1-py3-none-any.whl", "a-2-py3-none-any.whl"],
            [],
            "a",
            "a-1-py3-none-any.whl",
            id="an older release when every file was yanked",
        ),
        pytest.param(
            ["a-2-py3-none-any.whl", "a-2-1-py3-none-any.whl", "a-2.tar.gz"],
            [],
            "a==2",
            "a-2-1-py3-none-any.whl",
            id="the best of the yanked files when the release is pinned",
        ),
        pytest.param(
            ["a-2-py3-none-any.whl"],
            ["a-2-cp312-cp312-win_amd64.whl"],
            "a",
            "a-1-py3-none-any.whl",
            id="an older release when the other file does not install",
        ),
        pytest.param(
            ["a-2-py3-none-any.whl"],
            ["a-2-cp312-cp312-win_amd64.whl"],
            "a==2",
            "a-2-py3-none-any.whl",
            id="the yanked file when no other installs and the release is pinned",
        ),
    ],
)
async def test_a_yanked_file_is_passed_over_for_another_file_of_its_release(
    catalog: MemoryCatalog,
    yanked: list[str],
    others: list[str],
    requirement: str,
    chosen: str,
) -> None:
    for filename in yanked:
        catalog.add(filename, yanked=True)
    for filename in others:
        catalog.add(filename)
    release(catalog, "a-1")
    found = await resolve(needs(requirement), selector(), catalog)
    assert files(found) == [chosen]


@pytest.mark.parametrize(
    "requirements", [["a[x]==2"], ["a==2", "a[x]"], ["a[x]", "a==2"]]
)
async def test_a_pinned_yanked_release_can_be_had_with_its_extras(
    catalog: MemoryCatalog, requirements: list[str]
) -> None:
    catalog.add("a-2-py3-none-any.whl", requires=['b; extra == "x"'], yanked=True)
    release(catalog, "a-1")
    release(catalog, "b-1")
    found = await resolve(needs(*requirements), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "2", "b": "1"}


async def test_a_dependency_on_a_yanked_release_rules_the_dependent_out(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "b>=2")
    release(catalog, "a-1", "b")
    catalog.add("b-2-py3-none-any.whl", yanked=True)
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "b": "1"}


# -- the file of a release ------------------------------------------------------


@pytest.mark.parametrize(
    ("listed", "chosen"),
    [
        pytest.param(
            ["a-1-py3-none-any.whl", MANYLINUX, "a-1.tar.gz"],
            MANYLINUX,
            id="the wheel made for the platform",
        ),
        pytest.param(
            [MANYLINUX, "a-1-cp312-cp312-manylinux_2_28_x86_64.whl"],
            "a-1-cp312-cp312-manylinux_2_28_x86_64.whl",
            id="the wheel for the newest system library",
        ),
        pytest.param(
            ["a-1-cp312-cp312-manylinux_2_34_x86_64.whl", "a-1-py3-none-any.whl"],
            "a-1-py3-none-any.whl",
            id="no wheel for a newer system",
        ),
        pytest.param(
            ["a-1-9-py3-none-any.whl", MANYLINUX],
            MANYLINUX,
            id="the tags before the build number",
        ),
        pytest.param(
            [
                "a-1-1-py3-none-any.whl",
                "a-1-2-py3-none-any.whl",
                "a-1-py3-none-any.whl",
            ],
            "a-1-2-py3-none-any.whl",
            id="the highest build number among equal tags",
        ),
        pytest.param(
            ["a-1.tar.gz", "a-1-py3-none-any.whl"],
            "a-1-py3-none-any.whl",
            id="a wheel before the sdist",
        ),
        pytest.param(
            [WINDOWS, "a-1-cp311-cp311-manylinux_2_17_x86_64.whl", "a-1.tar.gz"],
            "a-1.tar.gz",
            id="the sdist when no wheel fits",
        ),
        pytest.param(
            [MANYLINUX, MANYLINUX_TWICE],
            MANYLINUX_TWICE,
            id="the wheel listed last among equal tags",
        ),
        pytest.param(
            [MANYLINUX_TWICE, MANYLINUX],
            MANYLINUX,
            id="the wheel listed last among equal tags, the other way round",
        ),
        pytest.param(
            [
                "a-1-2-py2.py3-none-any.whl",
                "a-1-2-py3-none-any.whl",
                "a-1-1-py3-none-any.whl",
            ],
            "a-1-2-py3-none-any.whl",
            id="the wheel listed last among equal tags and build numbers",
        ),
        pytest.param(
            ["a-1.zip", "a-1.tar.gz"], "a-1.tar.gz", id="the sdist listed last"
        ),
        pytest.param(
            ["a-1.tar.gz", "a-1.zip"],
            "a-1.zip",
            id="the sdist listed last, the other way round",
        ),
        pytest.param(["a-1.zip"], "a-1.zip", id="a zip when that is all"),
    ],
)
async def test_the_file_of_a_release_is_the_one_pip_would_install(
    catalog: MemoryCatalog, listed: list[str], chosen: str
) -> None:
    for filename in listed:
        catalog.add(filename)
    found = await resolve(needs("a"), selector(), catalog)
    assert files(found) == [chosen]


async def test_a_newer_release_with_only_an_sdist_wins_over_an_older_wheel(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-2.tar.gz")
    catalog.add("a-1-py3-none-any.whl")
    found = await resolve(needs("a"), selector(), catalog)
    assert files(found) == ["a-2.tar.gz"]


async def test_without_sdists_a_release_needs_a_wheel_that_fits(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-3.tar.gz")
    catalog.add("a-2.tar.gz")
    catalog.add("a-2-cp312-cp312-win_amd64.whl")
    catalog.add("a-1-py3-none-any.whl")
    found = await resolve(needs("a"), selector(sdists=False), catalog)
    assert found.consistent
    assert files(found) == ["a-1-py3-none-any.whl"]


async def test_without_sdists_a_project_without_wheels_is_not_installable(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-1.tar.gz")
    found = await resolve(needs("a"), selector(sdists=False), catalog)
    assert found == Resolution((), consistent=False)


async def test_a_pin_carries_every_file_of_its_release(
    catalog: MemoryCatalog,
) -> None:
    wheel = catalog.add("a-1-py3-none-any.whl")
    sdist = catalog.add("a-1.tar.gz")
    catalog.add("a-0.9.tar.gz")
    found = await resolve(needs("a[x]"), selector(), catalog)
    assert found.pins == (Candidate(A, Version("1"), wheel, (wheel, sdist)),)
    assert found.pins[0].file is wheel
    assert found.pins[0].release == (wheel, sdist)


def test_the_sdist_of_a_release_is_found_beside_its_wheels() -> None:
    wheel = dist_file("a-1-py3-none-any.whl")
    zipped = dist_file("a-1.zip")
    tarball = dist_file("a-1.tar.gz")
    chooser = selector()
    assert chooser.sdist([wheel, zipped, tarball]) is tarball
    assert chooser.sdist([tarball, wheel, zipped]) is zipped
    assert chooser.sdist([zipped, wheel]) is zipped
    assert chooser.sdist([wheel]) is None
    assert chooser.sdist([]) is None


def test_a_yanked_sdist_is_the_sdist_of_a_release_only_when_it_has_no_other() -> None:
    yanked = dist_file("a-1.tar.gz", yanked=True)
    kept = dist_file("a-1.zip")
    assert selector().sdist([kept, yanked]) is kept
    assert selector().sdist([yanked, kept]) is kept
    assert selector().sdist([yanked]) is yanked


def test_an_sdist_that_the_page_rules_out_is_not_the_sdist_of_a_release() -> None:
    too_new = dist_file("a-1.tar.gz", requires_python=">=3.13")
    usable = dist_file("a-1.zip", requires_python=">=3.9")
    assert selector().sdist([too_new]) is None
    assert selector().sdist([too_new, usable]) is usable


# -- no solution ----------------------------------------------------------------


async def test_without_a_solution_the_newest_release_for_every_requirement_is_given(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "c<2")
    release(catalog, "a-1", "c<2")
    release(catalog, "b-1", "c>=2")
    release(catalog, "c-2")
    release(catalog, "c-1")
    found = await resolve(needs("a", "b"), selector(), catalog)
    assert not found.consistent
    assert files(found) == [
        "a-2-py3-none-any.whl",
        "b-1-py3-none-any.whl",
        "c-1-py3-none-any.whl",
        "c-2-py3-none-any.whl",
    ]


async def test_without_a_solution_a_project_with_extras_is_pinned_as_the_project(
    catalog: MemoryCatalog,
) -> None:
    wheel = catalog.add("a-1-py3-none-any.whl", requires=['b; extra == "x"'])
    release(catalog, "b-1")
    found = await resolve(needs("a[x]", "missing"), selector(), catalog)
    assert not found.consistent
    assert found.pins[0] == Candidate(A, Version("1"), wheel, (wheel,))
    assert files(found) == ["a-1-py3-none-any.whl", "b-1-py3-none-any.whl"]


async def test_requirements_that_contradict_each_other_have_no_solution(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2")
    release(catalog, "a-1")
    found = await resolve(needs("a>=2", "a<2"), selector(), catalog)
    assert not found.consistent
    assert files(found) == ["a-2-py3-none-any.whl", "a-1-py3-none-any.whl"]


@pytest.mark.parametrize("requirement", ["a", "a[x]", "missing"])
async def test_a_requirement_without_any_file_for_the_target_has_no_pins(
    catalog: MemoryCatalog, requirement: str
) -> None:
    catalog.add(WINDOWS)
    found = await resolve(needs(requirement), selector(), catalog)
    assert found == Resolution((), consistent=False)


async def test_a_release_whose_dependency_is_missing_is_still_given(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", "missing", "b")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert not found.consistent
    assert versions(found) == {"a": "1", "b": "1"}


async def test_a_search_that_takes_too_many_rounds_counts_as_having_no_solution(
    catalog: MemoryCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    release(catalog, "a-1", "b")
    release(catalog, "b-1")
    monkeypatch.setattr("artiwarm.resolve.MAX_ROUNDS", 1)
    found = await resolve(needs("a"), selector(), catalog)
    assert not found.consistent
    assert versions(found) == {"a": "1", "b": "1"}


# -- unreadable dependencies ----------------------------------------------------


async def test_a_file_whose_dependencies_cannot_be_read_is_pinned_and_named(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", "b")
    catalog.add("b-1.tar.gz", readable=False)
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert files(found) == ["a-1-py3-none-any.whl", "b-1.tar.gz"]
    assert found.unreadable == {"b-1.tar.gz"}


async def test_an_older_release_that_the_search_turns_to_may_be_unreadable(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "b<2")
    catalog.add("a-1.tar.gz", readable=False)
    release(catalog, "b-2")
    release(catalog, "b-1")
    found = await resolve(needs("a", "b>=2"), selector(), catalog)
    assert found.consistent
    assert files(found) == ["a-1.tar.gz", "b-2-py3-none-any.whl"]
    assert found.unreadable == {"a-1.tar.gz"}


async def test_an_unreadable_file_that_the_search_gave_up_is_not_named(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-2.tar.gz", readable=False)
    release(catalog, "a-1")
    release(catalog, "c-1", "a<2")
    found = await resolve(needs("a", "c"), selector(), catalog)
    assert found.consistent
    assert files(found) == ["a-1-py3-none-any.whl", "c-1-py3-none-any.whl"]
    assert not found.unreadable


async def test_unreadable_files_are_also_named_when_there_is_no_solution(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-1-py3-none-any.whl", readable=False)
    found = await resolve(needs("a", "missing"), selector(), catalog)
    assert not found.consistent
    assert files(found) == ["a-1-py3-none-any.whl"]
    assert found.unreadable == {"a-1-py3-none-any.whl"}


# -- numbers with more digits than Python reads ---------------------------------

# Whoever uploads a package can write such a number wherever a version stands.
# pip 26.3.1 ends on Python's ValueError when it has to read one: in a
# requirement of a release or of the command line, whatever the operator, in a
# marker, in a Requires-Python of a file's metadata or of a page, and in the
# version or the build number of a file name on a page. Here nothing ends on it.


@pytest.mark.parametrize("written", ABSURD_REQUIREMENTS)
async def test_a_requirement_on_a_version_that_cannot_be_read_admits_no_release(
    catalog: MemoryCatalog, written: str
) -> None:
    release(catalog, "a-2", absurd(written))
    release(catalog, "a-1")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    # As with a requirement that no release of b meets, a-2 is given up.
    assert found.consistent
    assert versions(found) == {"a": "1"}


@pytest.mark.parametrize("written", ABSURD_REQUIREMENTS)
async def test_without_a_solution_a_requirement_that_cannot_be_read_is_passed_over(
    catalog: MemoryCatalog, written: str
) -> None:
    release(catalog, "a-1", absurd(written), "c")
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert not found.consistent
    assert versions(found) == {"a": "1", "c": "1"}


@pytest.mark.parametrize("written", ABSURD_REQUIREMENTS)
async def test_a_requirement_to_install_that_cannot_be_read_gets_no_pin(
    catalog: MemoryCatalog, written: str
) -> None:
    # What building an sdist needs is resolved as requirements to install too.
    release(catalog, "a-1")
    release(catalog, "b-1")
    alone = await resolve(needs(absurd(written)), selector(), catalog)
    assert alone == Resolution((), consistent=False)
    beside = await resolve(needs(absurd(written), "a"), selector(), catalog)
    assert not beside.consistent
    assert versions(beside) == {"a": "1"}


async def test_a_requirement_of_an_extra_that_cannot_be_read_counts_with_the_extra(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", absurd('b>=N; extra == "x"'))
    release(catalog, "a-1")
    release(catalog, "b-1")
    asked_for = await resolve(needs("a[x]"), selector(), catalog)
    assert asked_for.consistent
    assert versions(asked_for) == {"a": "1"}
    # pip installs a-2 as well when the extra is not asked for.
    left_out = await resolve(needs("a"), selector(), catalog)
    assert left_out.consistent
    assert versions(left_out) == {"a": "2"}


async def test_a_requirement_whose_marker_cannot_be_decided_is_followed(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", absurd('b; python_version >= "N"'))
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1", "b": "1"}


@pytest.mark.parametrize(
    "written", [">=N", ">=3.N", "!=N", "==N.*", ">=3.13,<N", "<N,>=3.13"]
)
async def test_a_python_requirement_of_a_file_that_cannot_be_read_limits_nothing(
    catalog: MemoryCatalog, written: str
) -> None:
    catalog.add(
        "a-2-py3-none-any.whl",
        requires=["b"],
        requires_python=absurd(written),
        page_requires_python="",
    )
    release(catalog, "a-1")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "2", "b": "1"}
    assert not found.patch_sensitive


async def test_a_python_requirement_for_just_that_number_rules_the_interpreter_out(
    catalog: MemoryCatalog,
) -> None:
    # "===" compares what is written, and no Python is written so. pip 26.3.1
    # gives a-2 up for it as well.
    catalog.add(
        "a-2-py3-none-any.whl",
        requires_python=absurd("===N"),
        page_requires_python="",
    )
    release(catalog, "a-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "1"}


@pytest.mark.parametrize("written", [">=N", ">=3.N", "!=N", "==N.*"])
async def test_a_python_requirement_of_a_page_that_cannot_be_read_limits_nothing(
    catalog: MemoryCatalog, written: str
) -> None:
    catalog.add(
        "a-2-py3-none-any.whl", requires=["b"], page_requires_python=absurd(written)
    )
    release(catalog, "a-1")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "2", "b": "1"}
    assert not found.patch_sensitive


def test_a_wheel_whose_build_number_cannot_be_read_is_no_file_to_install() -> None:
    # No release has a version with such a number: packaging makes none, and
    # the index leaves a file with one in its name out. The number of a build
    # is the other one in a file name.
    named = f"a-2-{ABSURD}-py3-none-any.whl"
    unreadable = replace(dist_file("a-2-py3-none-any.whl"), filename=named)
    older = dist_file("a-1-py3-none-any.whl")
    page = releases_of([unreadable, older])
    assert selector().pick(page, Version("2")).file is None
    assert selector().pick(page, Version("1")).file is older


# -- patch releases of the same Python ------------------------------------------


@pytest.mark.parametrize(
    ("interpreter", "pinned", "sensitive"),
    [
        pytest.param(NEWEST_3_12, ["a"], True, id="the newest 3.12"),
        pytest.param(FIRST_3_12, ["a", "b"], True, id="the first 3.12"),
        pytest.param(("3.12.4", 0), ["a"], False, id="3.12.4 alone"),
        pytest.param(("3.12.3", 0), ["a", "b"], False, id="3.12.3 alone"),
    ],
)
async def test_a_marker_on_the_patch_release_makes_the_answer_depend_on_it(
    catalog: MemoryCatalog,
    interpreter: tuple[str, int],
    pinned: list[str],
    *,
    sensitive: bool,
) -> None:
    release(catalog, "a-1", 'b; python_full_version < "3.12.4"')
    release(catalog, "b-1")
    found = await resolve(needs("a"), on(*interpreter), catalog)
    assert found.consistent
    assert [pin.project for pin in found.pins] == pinned
    assert found.patch_sensitive is sensitive


@pytest.mark.parametrize(
    "stated",
    [
        pytest.param((">=3.12.1", ">=3.12.1"), id="on the page and in the file"),
        pytest.param((">=3.12.1", ""), id="on the page only"),
        pytest.param(("", ">=3.12.1"), id="in the file only"),
    ],
)
@pytest.mark.parametrize(
    ("interpreter", "chosen", "sensitive"),
    [
        pytest.param(NEWEST_3_12, "2", True, id="the newest 3.12"),
        pytest.param(FIRST_3_12, "1", True, id="the first 3.12"),
        pytest.param(("3.12.4", 0), "2", False, id="3.12.4 alone"),
        pytest.param(("3.12.0", 0), "1", False, id="3.12.0 alone"),
    ],
)
async def test_a_python_requirement_on_the_patch_release_does_so_too(
    catalog: MemoryCatalog,
    stated: tuple[str, str],
    interpreter: tuple[str, int],
    chosen: str,
    *,
    sensitive: bool,
) -> None:
    on_page, in_file = stated
    catalog.add(
        "a-2-py3-none-any.whl",
        requires_python=in_file,
        page_requires_python=on_page,
    )
    release(catalog, "a-1")
    found = await resolve(needs("a"), on(*interpreter), catalog)
    assert found.consistent
    assert versions(found) == {"a": chosen}
    assert found.patch_sensitive is sensitive


async def test_what_no_patch_release_tells_apart_is_not_patch_sensitive(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-2-py3-none-any.whl", requires_python=">=3.13")
    catalog.add(
        "a-1-py3-none-any.whl",
        requires=['b; python_version >= "3.12"', 'c; python_full_version < "3.11.4"'],
        requires_python=">=3.11",
    )
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "1"}
    assert not found.patch_sensitive


async def test_patch_sensitivity_of_an_older_release_the_search_turns_to_is_reported(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1", 'c; python_full_version < "3.12.4"')
    release(catalog, "b-2")
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a", "b>=2"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "2"}
    assert found.patch_sensitive


async def test_patch_sensitivity_is_also_reported_when_there_is_no_solution(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", 'b; python_full_version >= "3.12.4"', "missing")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert not found.consistent
    assert versions(found) == {"a": "1", "b": "1"}
    assert found.patch_sensitive


async def test_patch_sensitivity_only_the_search_sees_is_reported_without_a_solution(
    catalog: MemoryCatalog,
) -> None:
    # Without a solution the pins are the newest releases, which tell no patch
    # release apart. The older release that the search tried does: the first
    # patch release of this Python can install it.
    release(catalog, "a-2", "missing")
    release(catalog, "a-1", 'missing; python_full_version >= "3.12.4"')
    newest = await resolve(needs("a"), on(*NEWEST_3_12), catalog)
    assert not newest.consistent
    assert versions(newest) == {"a": "2"}
    assert newest.patch_sensitive
    first = await resolve(needs("a"), on(*FIRST_3_12), catalog)
    assert first.consistent
    assert versions(first) == {"a": "1"}


async def test_patch_sensitivity_of_a_pin_the_search_never_tried_is_reported(
    catalog: MemoryCatalog,
) -> None:
    # There is no solution, because c-1 does not go with the b-1 that a-1
    # needs. The pins are then the newest release for every requirement, and
    # one of them is b-2, which the search never looked into.
    release(catalog, "a-1", "b<2", "c")
    release(catalog, "b-2", 'd; python_full_version >= "3.12.4"')
    release(catalog, "b-1")
    release(catalog, "c-1", "b>=2")
    release(catalog, "d-1")
    found = await resolve(needs("a"), on(*NEWEST_3_12), catalog)
    assert not found.consistent
    assert "b-2-py3-none-any.whl" in files(found)
    assert found.patch_sensitive


# -- the release of the operating system ----------------------------------------

AT_LEAST_20: Final = 'platform_release >= "20.0"'


async def test_a_requirement_for_one_release_of_the_system_is_followed_there(
    catalog: MemoryCatalog,
) -> None:
    for_one = ['b<2; platform_release == "10"', 'b>=2; platform_release != "10"']
    release(catalog, "a-1", *for_one)
    release(catalog, "b-2")
    release(catalog, "b-1")
    # The system of a target has no release, which is neither 10 nor another.
    untold = await resolve(needs("a"), selector(), catalog)
    assert versions(untold) == {"a": "1"}
    on_10 = await resolve(needs("a"), selector(system=System("10")), catalog)
    assert versions(on_10) == {"a": "1", "b": "1"}
    on_11 = await resolve(needs("a"), selector(system=System("11")), catalog)
    assert versions(on_11) == {"a": "1", "b": "2"}
    assert untold.consistent
    assert on_10.consistent
    assert on_11.consistent
    asked = {(marker.partition("; ")[2], ()) for marker in for_one}
    assert asking(untold) == asking(on_10) == asking(on_11) == asked


async def test_a_marker_that_asks_for_the_system_is_reported_with_its_extras(
    catalog: MemoryCatalog,
) -> None:
    on_ubuntu = 'extra == "x" and "Ubuntu" in platform_version'
    release(catalog, "a-1", f"b; {AT_LEAST_20}", "c[x]", 'd; sys_platform == "linux"')
    release(catalog, "b-1")
    release(catalog, "c-1", f"e; {on_ubuntu}")
    release(catalog, "d-1", 'e; python_version >= "3.13"')
    release(catalog, "e-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert versions(found) == {"a": "1", "c": "1", "d": "1"}
    # The release with the extra requires the same release without it, so the
    # file is asked both ways.
    assert asking(found) == {(AT_LEAST_20, ()), (on_ubuntu, ()), (on_ubuntu, ("x",))}


async def test_a_system_marker_of_a_release_that_the_search_gave_up_is_reported(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "b<2", f"c; {AT_LEAST_20}")
    release(catalog, "a-1")
    release(catalog, "b-2")
    release(catalog, "b-1")
    release(catalog, "c-1")
    found = await resolve(needs("a", "b>=2"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "2"}
    assert asking(found) == {(AT_LEAST_20, ())}


async def test_system_markers_are_also_reported_when_there_is_no_solution(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", f"b; {AT_LEAST_20}", "missing")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert not found.consistent
    assert versions(found) == {"a": "1"}
    assert asking(found) == {(AT_LEAST_20, ())}


async def test_a_system_marker_only_the_search_sees_is_reported_without_a_solution(
    catalog: MemoryCatalog,
) -> None:
    # Without a solution the pins are the newest releases, which do not ask
    # for the system. The older release that the search tried does.
    release(catalog, "a-2", "missing")
    release(catalog, "a-1", f"missing; {AT_LEAST_20}")
    found = await resolve(needs("a"), selector(system=System("20.0")), catalog)
    assert not found.consistent
    assert versions(found) == {"a": "2"}
    assert asking(found) == {(AT_LEAST_20, ())}
    # On the system of the target the older release installs.
    untold = await resolve(needs("a"), selector(), catalog)
    assert untold.consistent
    assert versions(untold) == {"a": "1"}
    assert asking(untold) == {(AT_LEAST_20, ())}


async def test_a_system_marker_of_a_pin_that_the_search_never_tried_is_reported(
    catalog: MemoryCatalog,
) -> None:
    # As above for the patch release: b-2 is a pin of the answer without a
    # solution, and the search never looked into it.
    release(catalog, "a-1", "b<2", "c")
    release(catalog, "b-2", f"d; {AT_LEAST_20}")
    release(catalog, "b-1")
    release(catalog, "c-1", "b>=2")
    release(catalog, "d-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert not found.consistent
    assert "b-2-py3-none-any.whl" in files(found)
    assert asking(found) == {(AT_LEAST_20, ())}


class Counting(Selector):
    """A selector that counts how often it works out what a file requires."""

    def __init__(self) -> None:
        super().__init__(TARGET, TARGET.interpreters[0], sdists=True)
        self.worked_out = 0

    @override
    def _expand(
        self, dependencies: Dependencies, extras: frozenset[NormalizedName]
    ) -> _Expansion:
        self.worked_out += 1
        return super()._expand(dependencies, extras)


async def test_what_a_file_asks_of_the_system_reaches_every_resolution_that_meets_it(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", f"b; {AT_LEAST_20}")
    release(catalog, "b-1")
    chooser = Counting()
    first = await resolve(needs("a"), chooser, catalog)
    later = await resolve(needs("a"), chooser, catalog)
    at_once = await asyncio.gather(
        *(resolve(needs("a"), chooser, catalog) for _ in range(3))
    )
    # What the one file requires was worked out for the first of them only.
    assert chooser.worked_out == 1
    for found in (first, later, *at_once):
        assert asking(found) == {(AT_LEAST_20, ())}


async def test_a_marker_on_the_system_alone_does_not_tell_patch_releases_apart(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", f"b; {AT_LEAST_20}")
    release(catalog, "b-1")
    for patch in (0, 1):
        untold = await resolve(needs("a"), selector(patch=patch), catalog)
        assert versions(untold) == {"a": "1"}
        assert not untold.patch_sensitive
        told = selector(patch=patch, system=System("20.0"))
        found = await resolve(needs("a"), told, catalog)
        assert versions(found) == {"a": "1", "b": "1"}
        assert not found.patch_sensitive


async def test_patch_releases_are_told_apart_on_the_system_that_is_installed_on(
    catalog: MemoryCatalog,
) -> None:
    # From release 20 of the system on, the first patch releases need b.
    early = f'python_full_version < "3.12.4" and {AT_LEAST_20}'
    release(catalog, "a-1", f"b; {early}")
    release(catalog, "b-1")
    for patch in (0, 1):
        untold = await resolve(needs("a"), selector(patch=patch), catalog)
        assert versions(untold) == {"a": "1"}
        assert not untold.patch_sensitive
    newest = await resolve(needs("a"), selector(system=System("20.0")), catalog)
    assert versions(newest) == {"a": "1"}
    assert newest.patch_sensitive
    oldest = selector(patch=1, system=System("20.0"))
    first = await resolve(needs("a"), oldest, catalog)
    assert versions(first) == {"a": "1", "b": "1"}
    assert first.patch_sensitive


# -- a page that could not be read ----------------------------------------------


class Unread(MemoryCatalog):
    """An index on which the page of the project called "lib" cannot be read."""

    @override
    async def releases(self, project: NormalizedName) -> Releases:
        if project == "lib":
            return UNAVAILABLE
        return await super().releases(project)


@pytest.mark.parametrize("requirement", ["lib", "lib>=2", "lib[x]", "lib[x]>=2"])
async def test_a_dependency_on_a_project_whose_page_could_not_be_read_is_left_out(
    requirement: str,
) -> None:
    catalog = Unread()
    release(catalog, "a-2", requirement, "b")
    release(catalog, "a-1")
    release(catalog, "b-1")
    found = await resolve(needs("a"), selector(), catalog)
    assert found.consistent
    assert versions(found) == {"a": "2", "b": "1"}


async def test_a_requirement_for_a_project_with_an_unread_page_is_left_out() -> None:
    catalog = Unread()
    release(catalog, "a-1")
    found = await resolve(needs("lib>=2", "a", "lib[x]"), selector(), catalog)
    assert found.consistent
    assert files(found) == ["a-1-py3-none-any.whl"]


async def test_only_projects_with_unread_pages_are_a_solution_without_pins() -> None:
    assert await resolve(needs("lib"), selector(), Unread()) == Resolution()


async def test_without_a_solution_projects_with_unread_pages_are_left_out_too() -> None:
    catalog = Unread()
    release(catalog, "a-2", "lib", "b", "missing")
    release(catalog, "a-1", "missing")
    release(catalog, "b-1")
    found = await resolve(needs("lib", "a"), selector(), catalog)
    assert not found.consistent
    assert files(found) == ["a-2-py3-none-any.whl", "b-1-py3-none-any.whl"]


# -- loading --------------------------------------------------------------------


class Waiting(MemoryCatalog):
    """An index that makes whoever asks wait, so that others get their turn first."""

    @override
    async def releases(self, project: NormalizedName) -> Releases:
        await asyncio.sleep(0)
        return await super().releases(project)

    @override
    async def dependencies(self, candidate: Candidate) -> Dependencies | None:
        await asyncio.sleep(0)
        return await super().dependencies(candidate)


class Noting(Selector):
    """A selector that notes what the search does in its thread.

    Attributes:
        threads: The names of the threads that a search ran on.
        looked_into: What each file requires that the search looked into, in
            the order in which it did.
    """

    def __init__(self) -> None:
        super().__init__(TARGET, TARGET.interpreters[0], sdists=True)
        self.threads: set[str] = set()
        self.looked_into: list[list[str]] = []

    @override
    def expand(
        self, dependencies: Dependencies, extras: frozenset[NormalizedName]
    ) -> _Expansion:
        thread = threading.current_thread()
        if thread is not threading.main_thread():
            self.threads.add(thread.name)
            self.looked_into.append([str(need) for need in dependencies.requires])
        return super().expand(dependencies, extras)


@pytest.fixture
def searching(monkeypatch: pytest.MonkeyPatch) -> Iterator[ThreadPoolExecutor]:
    """Give the searches one thread: it is free once a search has left it."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr("artiwarm.resolve._SEARCHES", pool)
        yield pool


async def left(searching: ThreadPoolExecutor) -> None:
    """Wait until the thread of the searches is free, and fail if it never is."""
    async with asyncio.timeout(10):
        await asyncio.get_running_loop().run_in_executor(searching, lambda: None)


async def test_what_two_requirements_need_at_the_same_moment_is_asked_for_once() -> (
    None
):
    catalog = Waiting()
    release(catalog, "a-1", "c>=1")
    release(catalog, "b-1", "c<3")
    release(catalog, "c-2")
    # Whoever waits for a load that never lets them know waits without end.
    # The time limit turns that into a failure; it is never reached else.
    async with asyncio.timeout(10):
        found = await resolve(needs("a", "b"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "1", "c": "2"}
    assert catalog.asked == {
        "a": 1,
        "a-1-py3-none-any.whl": 1,
        "b": 1,
        "b-1-py3-none-any.whl": 1,
        "c": 1,
        "c-2-py3-none-any.whl": 1,
    }


async def test_every_page_and_file_is_asked_for_once_as_the_search_goes_back() -> None:
    catalog = Waiting()
    for version in range(2, 5):
        release(catalog, f"a-{version}", "c")
    release(catalog, "a-1", "d")
    release(catalog, "c-1", "b<2")
    release(catalog, "b-2")
    release(catalog, "b-1")
    release(catalog, "d-1", "e")
    release(catalog, "e-1")
    found = await resolve(needs("a", "b>=2"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "2", "d": "1", "e": "1"}
    # The search had the releases of a loaded one after the other, and then
    # what only the oldest one needs. The walk before it had read the newest.
    asked = set(catalog.asked)
    assert {f"a-{version}-py3-none-any.whl" for version in range(1, 5)} <= asked
    assert {"d", "d-1-py3-none-any.whl", "e", "e-1-py3-none-any.whl"} <= asked
    assert set(catalog.asked.values()) == {1}


async def test_only_what_the_search_can_reach_is_asked_for(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-2", "b")
    release(catalog, "a-1", "c")
    release(catalog, "b-1")
    release(catalog, "c-1")
    await resolve(needs("a"), selector(), catalog)
    assert set(catalog.asked) == {
        "a",
        "a-2-py3-none-any.whl",
        "b",
        "b-1-py3-none-any.whl",
    }


async def test_the_search_goes_on_where_it_was_once_what_it_lacked_is_loaded(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-3", "b<2")
    release(catalog, "a-2", "b<1.5")
    release(catalog, "a-1")
    release(catalog, "b-2")
    release(catalog, "b-1")
    chooser = Noting()
    found = await resolve(needs("a", "b>=2"), chooser, catalog)
    assert versions(found) == {"a": "1", "b": "2"}
    # The search gave up a-3 and then a-2, and each time lacked the release
    # before. One that starts again from nothing looks into a-3 every time.
    assert chooser.looked_into.count(["b<2"]) == 1
    assert chooser.looked_into.count(["b<1.5"]) == 1


async def test_what_a_release_needs_is_loaded_with_it_while_the_search_waits() -> None:
    catalog = Slow("c", "d")
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1", "c", "d")
    release(catalog, "b-2")
    release(catalog, "b-1")
    release(catalog, "c-1")
    release(catalog, "d-1")
    task = asyncio.ensure_future(resolve(needs("a", "b>=2"), selector(), catalog))
    try:
        async with asyncio.timeout(10):
            await catalog.arrived.wait()
        # The search lacks what a-1 depends on and waits. Meanwhile the pages
        # of all that a-1 needs are asked for at once, as the walk does it.
        assert catalog.wanted == ["c", "d"]
    finally:
        catalog.answer.set()
    async with asyncio.timeout(10):
        found = await task
    assert versions(found) == {"a": "1", "b": "2", "c": "1", "d": "1"}


async def test_a_search_runs_on_a_thread_that_is_kept_for_searches(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1")
    chooser = Noting()
    await resolve(needs("a"), chooser, catalog)
    assert chooser.threads
    assert all(name.startswith("artiwarm-search") for name in chooser.threads)


class Parsing(MemoryCatalog):
    """An index that works its answers out on the event loop's default executor.

    The catalog of the tool parses its pages there.
    """

    @override
    async def dependencies(self, candidate: Candidate) -> Dependencies | None:
        found = await super().dependencies(candidate)
        return await asyncio.to_thread(lambda: found)


async def test_a_waiting_search_does_not_hold_the_thread_that_its_load_needs() -> None:
    catalog = Parsing()
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1")
    release(catalog, "b-2")
    release(catalog, "b-1")
    with ThreadPoolExecutor(max_workers=1) as only:
        asyncio.get_running_loop().set_default_executor(only)
        # A search on that executor would wait, on its one thread, for a load
        # that waits for the same thread. The time limit is never reached else.
        async with asyncio.timeout(10):
            found = await resolve(needs("a", "b>=2"), selector(), catalog)
    assert versions(found) == {"a": "1", "b": "2"}


class Failing(MemoryCatalog):
    """An index that is down for the project called "broken"."""

    @override
    async def releases(self, project: NormalizedName) -> Releases:
        if project == "broken":
            msg = "the index is down"
            raise ConnectionError(msg)
        return await super().releases(project)


async def test_an_error_from_the_catalog_ends_the_resolution() -> None:
    catalog = Failing()
    release(catalog, "a-1", "b", "broken")
    release(catalog, "b-1")
    with pytest.raises(ConnectionError, match="the index is down"):
        await resolve(needs("a"), selector(), catalog)


async def test_an_error_that_only_the_search_runs_into_ends_the_resolution(
    searching: ThreadPoolExecutor,
) -> None:
    catalog = Failing()
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1", "broken")
    release(catalog, "b-2")
    release(catalog, "b-1")
    with pytest.raises(ConnectionError, match="the index is down"):
        async with asyncio.timeout(10):
            await resolve(needs("a", "b>=2"), selector(), catalog)
    await left(searching)


class Dropping(MemoryCatalog):
    """An index that drops the question of what a-1 depends on, as cancelled."""

    @override
    async def dependencies(self, candidate: Candidate) -> Dependencies | None:
        if candidate.file.filename == "a-1-py3-none-any.whl":
            raise asyncio.CancelledError
        return await super().dependencies(candidate)


async def test_a_load_for_the_search_that_is_cancelled_ends_the_resolution_as_cancelled(
    searching: ThreadPoolExecutor,
) -> None:
    catalog = Dropping()
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1")
    release(catalog, "b-2")
    release(catalog, "b-1")
    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(10):
            await resolve(needs("a", "b>=2"), selector(), catalog)
    await left(searching)


def test_a_search_whose_event_loop_is_closed_stops_when_it_lacks_something(
    catalog: MemoryCatalog,
) -> None:
    async def supply() -> _Supply:
        return _Supply(_Workspace(catalog), selector(), threading.Event())

    orphaned = asyncio.run(supply())
    # Nothing can load the page any more. What would have loaded it is not
    # left behind either: Python warns of a coroutine that was never awaited.
    with pytest.raises(_AbandonedError):
        orphaned.releases(A)


# -- many resolutions at once ---------------------------------------------------


class Shared(Waiting):
    """An index that hands the same page to everyone, as the tool's catalog does."""

    def __init__(self) -> None:
        super().__init__()
        self._pages: dict[NormalizedName, Releases] = {}

    @override
    async def releases(self, project: NormalizedName) -> Releases:
        if project not in self._pages:
            self._pages[project] = await super().releases(project)
        return self._pages[project]


LIMITS: Final = ("", ">=2", "<3", "", "!=2", "<2", "", "==1", ">=3")
PYTHONS: Final = {4: ">=3.8", 10: ">=3.12.1"}


def crowd(catalog: MemoryCatalog) -> None:
    """Write down sixteen projects, in four groups whose members need each other."""
    for project in range(16):
        group = project - project % 4
        for version in (1, 2, 3):
            others = {
                group + (project + version) % 4,
                group + (2 * project + version + 1) % 4,
                group + (project + 3 * version + 5) % 4,
            } - {project}
            requires = [
                f"p{other}{LIMITS[(project + 5 * version + other) % len(LIMITS)]}"
                for other in sorted(others)
            ]
            # One more that does not apply on the system of the target.
            requires.append(f'p{group}; platform_release >= "{version}.{project}"')
            catalog.add(
                f"p{project}-{version}-py3-none-any.whl",
                requires=requires,
                requires_python=PYTHONS.get((project + version) % 11, ""),
            )


def requirements_in_a_crowd(number: int) -> list[Need]:
    """Make up one to three requirements on those projects, others each time."""
    projects = [5 * number, 7 * number + 1, 11 * number + 2][: 1 + number % 3]
    return needs(
        *(
            f"p{project % 16}{LIMITS[(number + 3 * project) % len(LIMITS)]}"
            for project in projects
        )
    )


@pytest.fixture
def restless() -> Iterator[None]:
    """Make threads take turns as often as they can, which brings out races."""
    usual = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(usual)


@pytest.mark.usefixtures("restless")
async def test_resolutions_at_once_on_one_selector_answer_as_each_does_alone() -> None:
    catalog = Shared()
    crowd(catalog)
    installs = [requirements_in_a_crowd(number) for number in range(36)]
    chooser = selector()
    async with asyncio.timeout(30):
        together = await asyncio.gather(
            *(resolve(roots, chooser, catalog) for roots in installs)
        )
    alone = [await resolve(roots, selector(), catalog) for roots in installs]
    assert together == alone
    # Some of them have a solution and some have none.
    assert {found.consistent for found in alone} == {True, False}
    # They met different markers that ask for the system.
    assert len({found.system_markers for found in alone}) > 4


async def test_sixteen_searches_run_at_the_same_time_and_a_seventeenth_waits(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1")
    choosers = [Held("a-1-py3-none-any.whl") for _ in range(17)]
    tasks = [
        asyncio.ensure_future(resolve(needs("a"), chooser, catalog))
        for chooser in choosers
    ]
    *first, last = choosers
    try:
        # The searches start in the order of the resolutions, and each is held
        # up in its thread. One of the first sixteen that had to wait for a
        # thread would never get there. The time limit turns that into a
        # failure; it is never reached else.
        async with asyncio.timeout(10):
            await asyncio.gather(*(chooser.reached.wait() for chooser in first))
        threads = [
            thread
            for thread in threading.enumerate()
            if thread.name.startswith("artiwarm-search")
        ]
        assert len(threads) == 16
        assert last.picks == 0
    finally:
        for chooser in choosers:
            chooser.go.set()
        found = await asyncio.gather(*tasks)
    assert [versions(each) for each in found] == [{"a": "1"}] * 17


# -- cancellation ---------------------------------------------------------------


class Slow(MemoryCatalog):
    """An index that has the pages of some projects only once the test says so.

    Attributes:
        wanted: Those of the projects whose page was asked for, had or not.
        arrived: Set once one of these pages was asked for.
        answer: Set by the test to let these pages be had.
    """

    def __init__(self, *projects: str) -> None:
        super().__init__()
        self._projects = projects
        self.wanted: list[str] = []
        self.arrived = asyncio.Event()
        self.answer = asyncio.Event()

    @override
    async def releases(self, project: NormalizedName) -> Releases:
        if project in self._projects:
            self.wanted.append(project)
            self.arrived.set()
            await self.answer.wait()
        return await super().releases(project)


class Held(Selector):
    """A selector that holds the search up, in its thread, until the test lets go.

    Attributes:
        reached: Set once the search got to the file at which it is held up.
        go: Set by the test to let the search go on.
        picks: How many files the search asked for.
    """

    def __init__(self, at: str) -> None:
        super().__init__(TARGET, TARGET.interpreters[0], sdists=True)
        self._at = at
        self._loop = asyncio.get_running_loop()
        self.reached = asyncio.Event()
        self.go = threading.Event()
        self.picks = 0

    @override
    def pick(self, releases: Releases, version: Version) -> _Pick:
        pick = super().pick(releases, version)
        if threading.current_thread() is not threading.main_thread():
            self.picks += 1
            if pick.file is not None and pick.file.filename == self._at:
                self._loop.call_soon_threadsafe(self.reached.set)
                self.go.wait(timeout=10)
        return pick


class Asking:
    """A stand-in for ``asyncio.run_coroutine_threadsafe`` that holds a search up.

    That is what the thread of a search asks the event loop for a load with,
    after it has looked whether anybody still waits for the search.

    Attributes:
        reached: Set once a search is about to ask.
        go: Set by the test to let the search ask.
    """

    def __init__(self) -> None:
        self._ask = asyncio.run_coroutine_threadsafe
        self._loop = asyncio.get_running_loop()
        self.reached = asyncio.Event()
        self.go = threading.Event()

    def __call__(
        self, coroutine: Coroutine[object, Never, None], loop: asyncio.AbstractEventLoop
    ) -> Future[None]:
        self._loop.call_soon_threadsafe(self.reached.set)
        self.go.wait(timeout=10)
        return self._ask(coroutine, loop)


def going_back(catalog: MemoryCatalog) -> list[Need]:
    """Write down an index on which the search has two files loaded for it.

    It gives up a-2 and lacks a-1, which needs c. Later it gives up c-2 and
    lacks c-1.

    Returns:
        The requirements to resolve.
    """
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1", "c")
    release(catalog, "c-2", "b<2")
    release(catalog, "c-1")
    release(catalog, "b-2")
    release(catalog, "b-1")
    return needs("a", "b>=2")


async def test_cancelling_a_resolution_cancels_what_it_was_loading() -> None:
    catalog = Slow("a", "b")
    release(catalog, "a-1", "c")
    release(catalog, "b-1")
    release(catalog, "c-1")
    task = asyncio.ensure_future(resolve(needs("a", "b"), selector(), catalog))
    async with asyncio.timeout(10):
        await catalog.arrived.wait()
        assert catalog.wanted == ["a", "b"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    # Nothing is left that would go on once the index answers.
    catalog.answer.set()
    await asyncio.sleep(0)
    assert not catalog.asked


async def test_cancelling_a_resolution_stops_the_search_in_its_thread(
    catalog: MemoryCatalog, searching: ThreadPoolExecutor
) -> None:
    release(catalog, "a-1", "b")
    release(catalog, "b-1")
    chooser = Held("a-1-py3-none-any.whl")
    task = asyncio.ensure_future(resolve(needs("a"), chooser, catalog))
    try:
        async with asyncio.timeout(10):
            await chooser.reached.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        chooser.go.set()
    await left(searching)
    # The search was let go with two projects left to pin, and asked for
    # nothing more.
    assert chooser.picks == 1


async def test_a_search_that_is_about_to_ask_for_a_load_when_nobody_waits_asks_for_none(
    catalog: MemoryCatalog, searching: ThreadPoolExecutor
) -> None:
    roots = going_back(catalog)
    chooser = Held("a-1-py3-none-any.whl")
    task = asyncio.ensure_future(resolve(roots, chooser, catalog))
    try:
        async with asyncio.timeout(10):
            await chooser.reached.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        chooser.go.set()
    # Let go, the search lacks what a-1 depends on. It ends instead of asking:
    # its thread comes free although the event loop, which is held up here,
    # answers nothing meanwhile.
    freed = searching.submit(lambda: None)
    try:
        freed.result(timeout=10)
    finally:
        # Had the search asked, this lets it go before the threads are joined.
        await left(searching)
    assert "a-1-py3-none-any.whl" not in catalog.asked


async def test_a_search_that_is_asking_for_a_load_when_nobody_waits_any_more_is_woken(
    catalog: MemoryCatalog,
    searching: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots = going_back(catalog)
    asking = Asking()
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", asking)
    task = asyncio.ensure_future(resolve(roots, selector(), catalog))
    try:
        async with asyncio.timeout(10):
            await asking.reached.wait()
            # The search has looked, and somebody still waited for it. It is
            # let go just as the event loop turns to the cancelled resolution,
            # which so finds the search between that look and its request.
            asyncio.get_running_loop().call_soon(asking.go.set)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        asking.go.set()
    # A request that the resolution did not wait for would not be cancelled,
    # and the search would wait for the event loop, which is held up here.
    # Its thread comes free all the same.
    freed = searching.submit(lambda: None)
    try:
        freed.result(timeout=10)
    finally:
        await left(searching)
    # The event loop finds the request cancelled when it turns to it.
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == {asyncio.current_task()}
    assert "a-1-py3-none-any.whl" not in catalog.asked


async def test_a_search_that_waits_for_a_load_when_nobody_waits_any_more_is_woken(
    searching: ThreadPoolExecutor,
) -> None:
    # The search lacks what a-1 depends on, which is loaded together with
    # what a-1 needs: the page of c, which the index does not have yet.
    catalog = Slow("c")
    task = asyncio.ensure_future(resolve(going_back(catalog), selector(), catalog))
    try:
        async with asyncio.timeout(10):
            await catalog.arrived.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        # The load has ended with the resolution.
        assert asyncio.all_tasks() == {asyncio.current_task()}
    finally:
        # Whatever was left waiting for the page would be let go by it.
        catalog.answer.set()
        await left(searching)
    assert "c" not in catalog.asked


class Cut(Slow):
    """An index that answers a question that is cancelled with an error."""

    @override
    async def releases(self, project: NormalizedName) -> Releases:
        try:
            return await super().releases(project)
        except asyncio.CancelledError:
            msg = "the connection was cut"
            raise ConnectionError(msg) from None


async def test_an_error_of_a_load_that_nobody_waits_for_any_more_is_not_left_behind(
    searching: ThreadPoolExecutor,
) -> None:
    catalog = Cut("c")
    left_behind: list[object] = []
    asyncio.get_running_loop().set_exception_handler(
        lambda _, context: left_behind.append(context["message"])
    )
    task = asyncio.ensure_future(resolve(going_back(catalog), selector(), catalog))
    async with asyncio.timeout(10):
        await catalog.arrived.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await left(searching)
    # The event loop reports an error that nobody took once the task that
    # ended with it is gone. The load goes with the resolution, and that with
    # the turn of the event loop in which it ended.
    del task
    await asyncio.sleep(0)
    gc.collect()
    assert not left_behind


async def test_a_search_that_just_got_its_load_when_nobody_waits_any_more_stops(
    catalog: MemoryCatalog, searching: ThreadPoolExecutor
) -> None:
    roots = going_back(catalog)
    # The search learns of c from what was loaded for it about a-1.
    chooser = Held("c-2-py3-none-any.whl")
    task = asyncio.ensure_future(resolve(roots, chooser, catalog))
    try:
        async with asyncio.timeout(10):
            await chooser.reached.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        chooser.go.set()
    await left(searching)
    # Let go, the search had c-2 to give up and c-1 to ask for.
    assert "a-1-py3-none-any.whl" in catalog.asked
    assert "c-1-py3-none-any.whl" not in catalog.asked


async def test_a_load_that_starts_when_nobody_waits_any_more_asks_for_nothing(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1")
    abandoned = threading.Event()
    supply = _Supply(_Workspace(catalog), selector(), abandoned)
    abandoned.set()
    # A search can ask for a load just before nobody waits for it any more.
    # Before Python 3.14 the event loop still starts what was cancelled that
    # early, and no test can bring that moment about: the start is made here.
    await supply._serve(_NotLoadedError(A))
    assert not catalog.asked


def test_a_search_that_nobody_waits_for_stops_at_its_next_round() -> None:
    watch = _Watch()
    watch.starting_round(0)
    watch.abandoned.set()
    with pytest.raises(_AbandonedError):
        watch.starting_round(1)


# -- running things together ----------------------------------------------------


async def test_coroutines_run_together_give_their_results_in_the_order_given() -> None:
    async def after(turns: int) -> int:
        for _ in range(turns):
            await asyncio.sleep(0)
        return turns

    assert await run_all(after(turns) for turns in (2, 0, 1)) == [2, 0, 1]


async def test_when_one_coroutine_fails_the_others_are_cancelled() -> None:
    cancelled: list[str] = []

    async def stuck(name: str) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(name)
            raise

    async def broken() -> None:
        await asyncio.sleep(0)
        msg = "no such page"
        raise LookupError(msg)

    with pytest.raises(LookupError, match="no such page"):
        # Coroutines that were left running would be waited for without end.
        # The time limit turns that into a failure; it is never reached else.
        async with asyncio.timeout(10):
            await run_all([stuck("first"), broken(), stuck("last")])
    assert cancelled == ["first", "last"]


# -- needs ----------------------------------------------------------------------


def test_a_need_takes_the_normalized_project_and_extras_of_a_requirement() -> None:
    need = Need.of(Requirement("Foo_Bar[Some.Extra,x]>=1.0,<3"))
    assert need == Need(
        canonicalize_name("foo-bar"),
        SpecifierSet(">=1.0,<3"),
        extras("some-extra", "x"),
    )
    assert need.exact is None
    assert need.below is None


@pytest.mark.parametrize(
    ("requirement", "identifier"),
    [("A", "a"), ("a>=2", "a"), ("a[x]", "a[x]"), ("a[Y_y,x]<3", "a[x,y-y]")],
)
def test_needs_are_grouped_by_project_and_extras(
    requirement: str, identifier: str
) -> None:
    assert Need.of(Requirement(requirement)).identifier == identifier


@pytest.mark.parametrize(
    ("requirement", "named"),
    [
        ("a", False),
        ("a>=2", False),
        ("a!=2.0rc1", False),
        ("a>=2.0rc1", True),
        ("a==2.0b1", True),
        ("a>=1,<3.0.dev0", True),
    ],
)
def test_a_need_names_a_pre_release_when_its_specifier_does(
    requirement: str, *, named: bool
) -> None:
    assert Need.of(Requirement(requirement)).names_prerelease is named


def test_a_need_for_one_exact_version_may_name_a_pre_release() -> None:
    assert Need(A, exact=Version("2.0rc1")).names_prerelease
    assert Need(A, exact=Version("2.0")).names_prerelease


@pytest.mark.parametrize(
    ("requirement", "pinned"),
    [
        ("a", False),
        ("a>=1", False),
        ("a~=1.0", False),
        ("a==1.*", False),
        ("a==1.0", True),
        ("a===1.0", True),
        ("a>=1,==1.5", True),
    ],
)
def test_a_need_is_pinned_when_it_names_one_version(
    requirement: str, *, pinned: bool
) -> None:
    assert Need.of(Requirement(requirement)).pinned is pinned


def test_a_need_for_one_exact_version_is_pinned() -> None:
    assert Need(A, exact=Version("1.0")).pinned


@pytest.mark.parametrize(
    ("version", "admitted"),
    [("0.9", False), ("1.0", True), ("2.0rc1", True), ("2.5", True), ("3.0", False)],
)
def test_a_need_admits_the_versions_in_its_specifier_pre_releases_included(
    version: str, *, admitted: bool
) -> None:
    (need,) = needs("a>=1,<3")
    assert need.admits(Version(version)) is admitted


def test_a_need_for_one_exact_version_admits_nothing_else() -> None:
    need = Need(A, SpecifierSet(">=5"), exact=Version("1.0"))
    assert need.admits(Version("1.0"))
    assert not need.admits(Version("1.0.1"))
    assert not need.admits(Version("5.0"))


def test_a_need_below_a_version_does_not_admit_that_version_or_newer_ones() -> None:
    need = Need(A, SpecifierSet(">=1"), below=Version("2.0"))
    assert need.admits(Version("1.9"))
    assert not need.admits(Version("2.0"))
    assert not need.admits(Version("3.0"))
    assert not need.admits(Version("0.5"))


@pytest.mark.parametrize("written", ABSURD_REQUIREMENTS)
def test_a_need_on_a_version_that_cannot_be_read_admits_no_version(
    written: str,
) -> None:
    requirement = Requirement(absurd(written))
    # However the need is made: from the requirement, or with its specifier.
    need = Need.of(requirement)
    plain = Need(canonicalize_name("b"), requirement.specifier)
    for version in ("0.dev0", "0", "0.0.1", "0.5", "1.0rc1", "1", "2!3"):
        assert not need.admits(Version(version))
        assert not plain.admits(Version(version))
    assert not need.names_prerelease
    # It is a need like any other: one of two that are equal is kept in a set.
    assert {plain, replace(need, extras=extras())} == {plain}


@pytest.mark.parametrize("requirement", ["a", "a>=2", "a[x]"])
def test_a_need_that_says_nothing_more_about_the_project_stays_whole(
    requirement: str,
) -> None:
    (need,) = needs(requirement)
    assert need.split() == (need,)


@pytest.mark.parametrize(
    "plain",
    [
        Need(A, SpecifierSet(">=2")),
        Need(A, exact=Version("2.0")),
        Need(A, below=Version("2.0")),
    ],
    ids=["specifier", "exact", "below"],
)
def test_a_limit_on_extras_is_put_on_the_project_itself_first(plain: Need) -> None:
    need = replace(plain, extras=extras("x"))
    assert need.split() == (plain, need)


# -- candidates and what a selector remembers -----------------------------------


def test_candidates_are_the_same_release_whichever_file_installs_it() -> None:
    wheel = dist_file("a-1-py3-none-any.whl")
    sdist = dist_file("a-1.tar.gz")
    from_wheel = Candidate(A, Version("1"), wheel, (wheel, sdist))
    from_sdist = Candidate(A, Version("1"), sdist, (sdist,))
    assert from_wheel == from_sdist
    assert hash(from_wheel) == hash(from_sdist)
    assert from_wheel != replace(from_wheel, version=Version("2"))
    assert from_wheel != replace(from_wheel, extras=extras("x"))


def test_a_candidate_satisfies_the_needs_for_its_project_and_extras() -> None:
    wheel = dist_file("a-1-py3-none-any.whl")
    candidate = Candidate(A, Version("1"), wheel, (wheel,))
    assert candidate.identifier == "a"
    assert replace(candidate, extras=extras("y", "x")).identifier == "a[x,y]"


def test_the_file_of_a_release_is_worked_out_once_per_page() -> None:
    old = dist_file("a-1-py3-none-any.whl")
    new = dist_file("a-2.tar.gz")
    page = releases_of([old, new])
    chooser = selector()
    first = chooser.pick(page, Version("2"))
    assert first.file is new
    assert chooser.pick(page, Version("1")).file is old
    assert chooser.pick(page, Version("2")) is first
    assert chooser.pick(releases_of([old, new]), Version("2")) == first


def test_a_selector_does_not_keep_a_page_in_memory() -> None:
    page = releases_of([dist_file("a-1-py3-none-any.whl")])
    chooser = selector()
    assert chooser.pick(page, Version("1")).file is not None
    gone = weakref.ref(page)
    del page
    gc.collect()
    assert gone() is None


def test_what_a_file_requires_is_worked_out_once_per_record_and_extras() -> None:
    record = Dependencies((Requirement("b"), Requirement('c>=2; extra == "x"')))
    chooser = selector()
    plain = chooser.expand(record, extras())
    assert plain.needs == tuple(needs("b"))
    assert chooser.expand(record, extras()) is plain
    with_extra = chooser.expand(record, extras("x"))
    assert with_extra.needs == tuple(needs("b", "c>=2"))
    assert chooser.expand(record, extras("x")) is with_extra


def test_what_a_file_asks_of_the_system_is_listed_once_with_the_extras() -> None:
    on_ubuntu = 'extra == "x" and "Ubuntu" in platform_version'
    record = Dependencies(
        (
            Requirement(f"b; {AT_LEAST_20}"),
            Requirement(f"c; {AT_LEAST_20}"),
            Requirement(f"d; {on_ubuntu}"),
            Requirement('e; sys_platform == "linux"'),
        )
    )
    chooser = selector()
    plain = chooser.expand(record, extras())
    assert plain.needs == tuple(needs("e"))
    assert [(marker.text, marker.extras) for marker in plain.system_markers] == [
        (AT_LEAST_20, extras()),
        (on_ubuntu, extras()),
    ]
    with_extra = chooser.expand(record, extras("x")).system_markers
    assert [(marker.text, marker.extras) for marker in with_extra] == [
        (AT_LEAST_20, extras("x")),
        (on_ubuntu, extras("x")),
    ]
    told = selector(system=System("23.4.0", "Ubuntu")).expand(record, extras("x"))
    assert told.needs == tuple(needs("b", "c", "d", "e"))
    assert told.system_markers == with_extra


def test_a_python_requirement_that_says_nothing_is_no_requirement() -> None:
    stated = selector().expand(Dependencies((), SpecifierSet(">=3.8")), extras())
    assert stated.python is not None
    assert stated.python.specifier == SpecifierSet(">=3.8")
    assert selector().expand(Dependencies((), SpecifierSet()), extras()).python is None
    assert selector().expand(Dependencies(), extras()).python is None


def test_a_file_that_limits_a_project_with_extras_limits_the_project_itself() -> None:
    record = Dependencies((Requirement("b[x]>=2"), Requirement("c[x]")))
    listed = selector().expand(record, extras()).needs
    assert [(need.identifier, str(need.specifier)) for need in listed] == [
        ("b", ">=2"),
        ("b[x]", ">=2"),
        ("c[x]", ""),
    ]
