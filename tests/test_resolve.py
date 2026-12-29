# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of the resolver: what pip would install for a set of requirements."""

import asyncio
import gc
import threading
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Final

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import NormalizedName, canonicalize_name
from packaging.version import Version
from typing_extensions import override

from artiwarm.index import Releases
from artiwarm.metadata import Dependencies
from artiwarm.resolve import (
    _PYTHON,
    Candidate,
    Need,
    Resolution,
    Selector,
    _AbandonedError,
    _Pick,
    _Provider,
    _Watch,
    _Workspace,
    resolve,
    run_all,
)
from artiwarm.targets import Target
from tests.fake_pypi import LINUX, MemoryCatalog, dist_file, releases_of

TARGET: Final = Target("3.12", LINUX)
A: Final = canonicalize_name("a")
MANYLINUX: Final = "a-1-cp312-cp312-manylinux_2_17_x86_64.whl"
WINDOWS: Final = "a-1-cp312-cp312-win_amd64.whl"
# The two patch releases that a target named "3.12" stands for: the Python
# version of the target, and which of its interpreters.
NEWEST_3_12: Final = ("3.12", 0)
FIRST_3_12: Final = ("3.12", 1)


def needs(*requirements: str) -> list[Need]:
    return [Need.of(Requirement(requirement)) for requirement in requirements]


def extras(*names: str) -> frozenset[NormalizedName]:
    return frozenset(canonicalize_name(name) for name in names)


def selector(
    target: Target = TARGET,
    *,
    patch: int = 0,
    sdists: bool = True,
    exclude: Sequence[str] = (),
) -> Selector:
    """Describe an installation on one of a target's patch releases."""
    return Selector(
        target, target.interpreters[patch], sdists=sdists, exclude=extras(*exclude)
    )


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


async def test_a_pre_release_asked_of_a_project_is_also_taken_for_its_extras(
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1.0")
    release(catalog, "a-2.0rc1", 'b; extra == "x"')
    release(catalog, "b-1")
    found = await resolve(needs("a>=2.0rc1", "a[x]"), selector(), catalog)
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


@pytest.mark.parametrize("requirements", [["a[x]==2"], ["a==2", "a[x]"]])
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
        pytest.param(["a-1.zip", "a-1.tar.gz"], "a-1.tar.gz", id="gz after zip"),
        pytest.param(["a-1.tar.gz", "a-1.zip"], "a-1.tar.gz", id="gz before zip"),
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
    assert chooser.sdist([zipped, wheel]) is zipped
    assert chooser.sdist([wheel]) is None
    assert chooser.sdist([]) is None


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


async def test_unreadable_files_are_also_named_when_there_is_no_solution(
    catalog: MemoryCatalog,
) -> None:
    catalog.add("a-1-py3-none-any.whl", readable=False)
    found = await resolve(needs("a", "missing"), selector(), catalog)
    assert not found.consistent
    assert files(found) == ["a-1-py3-none-any.whl"]
    assert found.unreadable == {"a-1-py3-none-any.whl"}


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


# -- loading --------------------------------------------------------------------


async def test_every_page_and_file_is_asked_for_once_however_often_the_search_restarts(
    catalog: MemoryCatalog,
) -> None:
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
    # The search read the releases of a one after the other, and then what only
    # the oldest one needs. The walk before it had read the newest alone.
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


async def test_an_error_that_only_the_search_runs_into_ends_the_resolution() -> None:
    catalog = Failing()
    release(catalog, "a-2", "b<2")
    release(catalog, "a-1", "broken")
    release(catalog, "b-2")
    release(catalog, "b-1")
    with pytest.raises(ConnectionError, match="the index is down"):
        await resolve(needs("a", "b>=2"), selector(), catalog)


# -- cancellation ---------------------------------------------------------------


class Slow(MemoryCatalog):
    """An index that answers only once the test says so.

    Attributes:
        wanted: The projects whose page was asked for, answered or not.
        arrived: Set once a page was asked for.
        answer: Set by the test to let every page be answered.
    """

    def __init__(self) -> None:
        super().__init__()
        self.wanted: list[str] = []
        self.arrived = asyncio.Event()
        self.answer = asyncio.Event()

    @override
    async def releases(self, project: NormalizedName) -> Releases:
        self.wanted.append(project)
        self.arrived.set()
        await self.answer.wait()
        return await super().releases(project)


class Held(Selector):
    """A selector that holds the search up, in its thread, until the test lets go.

    Attributes:
        reached: Set once the search asked for a file.
        go: Set by the test to let the search go on.
        picks: How many files the search asked for.
    """

    def __init__(self) -> None:
        super().__init__(TARGET, TARGET.interpreters[0], sdists=True)
        self._loop = asyncio.get_running_loop()
        self.reached = asyncio.Event()
        self.go = threading.Event()
        self.picks = 0

    @override
    def pick(self, releases: Releases, version: Version) -> _Pick:
        if threading.current_thread() is not threading.main_thread():
            self.picks += 1
            self._loop.call_soon_threadsafe(self.reached.set)
            self.go.wait(timeout=10)
        return super().pick(releases, version)


async def test_cancelling_a_resolution_cancels_what_it_was_loading() -> None:
    catalog = Slow()
    release(catalog, "a-1", "c")
    release(catalog, "b-1")
    release(catalog, "c-1")
    task = asyncio.ensure_future(resolve(needs("a", "b"), selector(), catalog))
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
    catalog: MemoryCatalog,
) -> None:
    release(catalog, "a-1", "b")
    release(catalog, "b-1")
    chooser = Held()
    with ThreadPoolExecutor(max_workers=1) as searching:
        asyncio.get_running_loop().set_default_executor(searching)
        task = asyncio.ensure_future(resolve(needs("a"), chooser, catalog))
        try:
            async with asyncio.timeout(10):
                await chooser.reached.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            chooser.go.set()
    # Leaving the block waited for the thread, which was let go on a search
    # that has two projects left to pin. It asked for nothing more.
    assert chooser.picks == 1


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


def test_a_file_that_limits_a_project_with_extras_limits_the_project_itself() -> None:
    record = Dependencies((Requirement("b[x]>=2"), Requirement("c[x]")))
    listed = selector().expand(record, extras()).needs
    assert [(need.identifier, str(need.specifier)) for need in listed] == [
        ("b", ">=2"),
        ("b[x]", ">=2"),
        ("c[x]", ""),
    ]


def test_the_interpreter_is_worked_on_before_any_project() -> None:
    # No search gets this far: a release that needs another Python is given up
    # before the interpreter is listed among what is left to pin.
    provider = _Provider(_Workspace(MemoryCatalog()), selector(), needs("a", "b"))
    left = ["a", _PYTHON, "b"]
    first = provider.narrow_requirement_selection(left, {}, {}, {}, [])
    assert list(first) == [_PYTHON]
