# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of install targets: which wheels and which requirements are theirs."""

import re

import pytest
from packaging.markers import Marker
from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag
from packaging.utils import NormalizedName, canonicalize_name

from artiwarm.targets import (
    MAX_DECISIONS,
    Interpreter,
    System,
    SystemMarker,
    Target,
    TargetError,
    TooManyTextsError,
)
from tests.fake_pypi import LINUX

MUSL = "linux-aarch64-musl1.2"
MAC = "macos-14-arm64"
OLD_MAC = "macos-10.13-x86_64"
WINDOWS = "windows-amd64"
# More digits than Python turns into a number.
ABSURD = "9" * 5000
# A version that can be read, and that no system has for its release.
LONG = "9" * 250
# As long a text that is no version.
WORDS = "k" * 250

# Each platform as the configuration names it and as the platform tag of a wheel.
SPELLINGS = [
    ("linux-x86_64-glibc2.28", "manylinux_2_28_x86_64"),
    ("linux-x86_64-glibc2.17", "manylinux2014_x86_64"),
    ("linux-x86_64-glibc2.12", "manylinux2010_x86_64"),
    ("linux-x86_64-glibc2.5", "manylinux1_x86_64"),
    ("linux-i686-glibc2.5", "manylinux1_i686"),
    ("linux-aarch64-glibc2.17", "manylinux2014_aarch64"),
    ("linux-aarch64-musl1.2", "musllinux_1_2_aarch64"),
    ("macos-14-arm64", "macosx_14_0_arm64"),
    ("macos-14.0-arm64", "macosx_14_0_arm64"),
    ("macos-10.13-x86_64", "macosx_10_13_x86_64"),
    ("windows-amd64", "win_amd64"),
    ("windows-arm64", "win_arm64"),
    ("windows-x86", "win32"),
]

# Wheels for every kind of machine, to see that two targets agree on all of them.
LINUX_CPUS = ("x86_64", "i686", "aarch64")
PLATFORM_TAGS = (
    "any",
    *(f"linux_{cpu}" for cpu in LINUX_CPUS),
    *(
        f"manylinux_2_{glibc}_{cpu}"
        for glibc in (4, 5, 12, 16, 17, 27, 28, 29)
        for cpu in LINUX_CPUS
    ),
    *(f"manylinux{year}_{cpu}" for year in (1, 2010, 2014) for cpu in LINUX_CPUS),
    *(f"musllinux_1_{musl}_{cpu}" for musl in range(4) for cpu in LINUX_CPUS),
    *(
        f"macosx_{macos}_{cpu}"
        for macos in ("10_9", "10_13", "10_14", "11_0", "14_0", "15_0")
        for cpu in ("x86_64", "arm64", "universal2", "intel")
    ),
    "win32",
    "win_amd64",
    "win_arm64",
)
WHEELS = tuple(
    f"{python}-{platform}"
    for python in ("cp312-cp312", "cp312-abi3", "cp38-abi3", "py3-none")
    for platform in PLATFORM_TAGS
)


def installs(target: Target, wheel: str) -> bool:
    """Say whether a wheel, named by the tags of its file name, installs."""
    return target.wheel_rank(parse_tag(wheel)) is not None


def rank(target: Target, wheel: str) -> int:
    """Rank a wheel that installs on the target."""
    found = target.wheel_rank(parse_tag(wheel))
    assert found is not None, f"{wheel} does not install on {target}"
    return found


def releases(target: Target) -> list[str]:
    """Name the patch releases a target is planned for, the preferred one first."""
    return [str(interpreter.version) for interpreter in target.interpreters]


def extras(*names: str) -> frozenset[NormalizedName]:
    """Return the extras that are asked of a project."""
    return frozenset(canonicalize_name(name) for name in names)


def answers(target: Target, marker: str, *asked: str) -> list[bool]:
    """Say for each patch release of a target whether a marker applies."""
    return [
        interpreter.applies(Marker(marker), extras(*asked))
        for interpreter in target.interpreters
    ]


def has(target: Target, name: str, value: str) -> bool:
    """Say whether a marker variable has exactly this value on a target."""
    return all(answers(target, f'{name} == "{value}"')) and not any(
        answers(target, f'{name} != "{value}"')
    )


def asking(marker: str, *asked: str) -> SystemMarker:
    """Return a marker that asks for the system, decided for some extras."""
    found = SystemMarker.of(Marker(marker), extras(*asked))
    assert found is not None, f"{marker} does not ask for the system"
    return found


def told_apart(first: Interpreter, *markers: SystemMarker) -> list[System]:
    """List the systems that are found after the first, one after the other."""
    machines = [first]
    while (system := first.another_system(markers, machines)) is not None:
        machines.append(first.on(system))
    return [machine.system for machine in machines[1:]]


def releases_apart(*markers: str) -> list[str]:
    """List the releases that some markers tell apart from the one of a target."""
    [first] = Target("3.12.4", MAC).interpreters
    found = told_apart(first, *(asking(marker) for marker in markers))
    assert all(system.version == "" for system in found)
    return [system.release for system in found]


def versions_apart(*markers: str) -> list[str]:
    """List the versions that some markers tell apart from the one of a target."""
    [first] = Target("3.12.4", LINUX).interpreters
    found = told_apart(first, *(asking(marker) for marker in markers))
    assert all(system.release == "" for system in found)
    return [system.version for system in found]


# -- the Python version ---------------------------------------------------------


def test_a_python_without_a_patch_number_is_its_newest_and_its_first_release() -> None:
    assert releases(Target("3.12", LINUX)) == ["3.12.99", "3.12.0"]


def test_a_python_with_a_patch_number_is_that_one_release() -> None:
    assert releases(Target("3.12.4", LINUX)) == ["3.12.4"]


def test_a_free_threaded_python_takes_the_wheels_built_for_it() -> None:
    free_threaded = Target("3.13t", LINUX)
    assert releases(free_threaded) == ["3.13.99", "3.13.0"]
    assert installs(free_threaded, "cp313-cp313t-manylinux_2_28_x86_64")
    assert installs(free_threaded, "py3-none-any")
    assert not installs(free_threaded, "cp313-cp313-manylinux_2_28_x86_64")
    # The stable ABI of 3.13 does not cover the free-threaded build.
    assert not installs(free_threaded, "cp313-abi3-manylinux_2_28_x86_64")


def test_an_ordinary_python_does_not_take_free_threaded_wheels() -> None:
    ordinary = Target("3.13", LINUX)
    assert installs(ordinary, "cp313-cp313-manylinux_2_28_x86_64")
    assert not installs(ordinary, "cp313-cp313t-manylinux_2_28_x86_64")


def test_a_free_threaded_python_may_have_a_patch_number() -> None:
    target = Target("3.13.1t", LINUX)
    assert releases(target) == ["3.13.1"]
    assert installs(target, "cp313-cp313t-manylinux_2_28_x86_64")


@pytest.mark.parametrize(
    ("python", "takes", "refuses"),
    [("3.7", "cp37-cp37m", "cp37-cp37"), ("3.8", "cp38-cp38", "cp38-cp38m")],
)
def test_the_abi_of_a_python_before_3_8_ends_in_m(
    python: str, takes: str, refuses: str
) -> None:
    target = Target(python, LINUX)
    assert installs(target, f"{takes}-manylinux_2_28_x86_64")
    assert not installs(target, f"{refuses}-manylinux_2_28_x86_64")


@pytest.mark.parametrize(
    "python",
    [
        "",
        "3",
        "2.7",
        "4.0",
        "3.12.",
        "3.x",
        "3.12.4.1",
        "3.12rc1",
        "3.12 ",
        "3.13T",
        "3.13tt",
        "cp312",
        "python3.12",
    ],
)
def test_an_unknown_python_version_is_an_error(python: str) -> None:
    with pytest.raises(TargetError, match=re.escape(repr(python))):
        Target(python, LINUX)


@pytest.mark.parametrize("python", ["3.12t", "3.12.4t", "3.7t"])
def test_a_free_threaded_python_before_3_13_is_an_error(python: str) -> None:
    with pytest.raises(
        TargetError,
        match=re.escape(f"{python!r}; free-threaded builds start with 3.13"),
    ):
        Target(python, LINUX)


# -- the platform ---------------------------------------------------------------


@pytest.mark.parametrize(("platform", "tag"), SPELLINGS)
def test_a_platform_may_be_named_by_the_platform_tag_of_a_wheel(
    platform: str, tag: str
) -> None:
    named, tagged = Target("3.12", platform), Target("3.12", tag)
    assert installs(tagged, f"cp312-cp312-{tag}")
    assert [named.wheel_rank(parse_tag(wheel)) for wheel in WHEELS] == [
        tagged.wheel_rank(parse_tag(wheel)) for wheel in WHEELS
    ]


@pytest.mark.parametrize(
    "platform",
    [
        "",
        "any",
        "linux",
        "linux-x86_64",
        "linux_x86_64",
        "linux-x86_64-glibc3.1",
        "linux-x86_64-glibc2",
        "Linux-x86_64-glibc2.28",
        "manylinux_3_1_x86_64",
        "manylinux_2_28",
        "macos-14",
        "macos-14-ppc64",
        "macosx_14_arm64",
        "macosx_10_9_universal2",
        "windows",
        "windows-ia64",
        "win64",
        "freebsd-14-amd64",
        # A name with something before or after it.
        "xlinux-x86_64-glibc2.28",
        "linux-x86_64-glibc2.28-extra",
        "linux-x86_64-glibc2.28 ",
        "linux-x86_64-musl1.2.3",
        "macos-14-arm64e",
        "windows-amd64 ",
        "windows-amd64x",
    ],
)
def test_an_unknown_platform_is_an_error_that_names_what_was_written(
    platform: str,
) -> None:
    with pytest.raises(TargetError, match=re.escape(f"platform {platform!r}")):
        Target("3.12", platform)


@pytest.mark.parametrize(
    "arch",
    [
        "x86_64",
        "i686",
        "aarch64",
        "armv7l",
        "ppc64",
        "ppc64le",
        "s390x",
        "riscv64",
        "loongarch64",
    ],
)
def test_linux_runs_on_every_architecture_that_manylinux_is_defined_for(
    arch: str,
) -> None:
    on_glibc = Target("3.12", f"linux-{arch}-glibc2.28")
    on_musl = Target("3.12", f"musllinux_1_2_{arch}")
    assert installs(on_glibc, f"cp312-cp312-manylinux_2_28_{arch}")
    assert installs(on_glibc, f"cp312-cp312-linux_{arch}")
    assert installs(on_musl, f"cp312-cp312-musllinux_1_2_{arch}")
    assert installs(on_musl, f"cp312-cp312-linux_{arch}")
    assert has(on_glibc, "platform_machine", arch)
    assert has(on_musl, "platform_machine", arch)


@pytest.mark.parametrize(
    "arch", ["armv6l", "armv5tel", "i586", "sparc64", "aarch64_be", "mips64"]
)
def test_on_another_architecture_the_wheels_of_the_machine_itself_install(
    arch: str,
) -> None:
    # piwheels builds such wheels for the Raspberry Pi, for one.
    on_glibc = Target("3.12", f"linux-{arch}-glibc2.28")
    assert installs(on_glibc, f"cp312-cp312-linux_{arch}")
    assert installs(on_glibc, f"cp312-abi3-linux_{arch}")
    assert installs(on_glibc, "py3-none-any")
    assert has(on_glibc, "platform_machine", arch)
    # manylinux is not defined there, so no wheel is tagged with it. A wheel
    # for musl or for another machine does not install either.
    others = [
        *(f"manylinux_2_{glibc}_{arch}" for glibc in range(30)),
        *(f"manylinux{year}_{arch}" for year in (1, 2010, 2014)),
        *(f"musllinux_1_{musl}_{arch}" for musl in range(4)),
        "linux_x86_64",
        "linux_i686",
        "linux_armv7l",
    ]
    assert not [tag for tag in others if installs(on_glibc, f"cp312-cp312-{tag}")]


@pytest.mark.parametrize(
    "arch", ["armv6l", "armv8l", "armv5tel", "i586", "sparc64", "aarch64_be", "mips64"]
)
def test_musllinux_wheels_install_on_any_architecture(arch: str) -> None:
    for platform in (f"linux-{arch}-musl1.2", f"musllinux_1_2_{arch}"):
        on_musl = Target("3.12", platform)
        assert rank(on_musl, f"cp312-cp312-linux_{arch}") < rank(
            on_musl, f"cp312-cp312-musllinux_1_2_{arch}"
        )
        assert rank(on_musl, f"cp312-cp312-musllinux_1_2_{arch}") < rank(
            on_musl, f"cp312-cp312-musllinux_1_0_{arch}"
        )
        assert not installs(on_musl, f"cp312-cp312-musllinux_1_3_{arch}")
        assert not installs(on_musl, f"cp312-cp312-manylinux_2_28_{arch}")
        assert has(on_musl, "platform_machine", arch)


def test_on_armv8l_the_wheels_of_armv7l_install_as_well() -> None:
    # A 32-bit Python on a 64-bit ARM kernel. Wheels are built for armv7l, and
    # pip lists every tag of armv8l before the same tag of armv7l.
    for platform in ("linux-armv8l-glibc2.28", "manylinux_2_28_armv8l"):
        on_glibc = Target("3.12", platform)
        best_first = [
            "linux_armv8l",
            "linux_armv7l",
            "manylinux_2_28_armv8l",
            "manylinux_2_17_armv8l",
            "manylinux2014_armv8l",
            "manylinux_2_28_armv7l",
            "manylinux_2_17_armv7l",
            "manylinux2014_armv7l",
        ]
        ranks = [rank(on_glibc, f"cp312-cp312-{tag}") for tag in best_first]
        assert ranks == sorted(set(ranks))
        others = [
            "manylinux_2_29_armv7l",
            "manylinux_2_16_armv7l",
            "manylinux2010_armv7l",
            "musllinux_1_2_armv7l",
            "linux_armv6l",
            "linux_aarch64",
            "manylinux_2_28_aarch64",
        ]
        assert not [tag for tag in others if installs(on_glibc, f"cp312-cp312-{tag}")]
        assert has(on_glibc, "platform_machine", "armv8l")
    for platform in ("linux-armv8l-musl1.2", "musllinux_1_2_armv8l"):
        on_musl = Target("3.12", platform)
        best_first = [
            "linux_armv8l",
            "linux_armv7l",
            "musllinux_1_2_armv8l",
            "musllinux_1_0_armv8l",
            "musllinux_1_2_armv7l",
            "musllinux_1_0_armv7l",
        ]
        ranks = [rank(on_musl, f"cp312-cp312-{tag}") for tag in best_first]
        assert ranks == sorted(set(ranks))
        others = ["musllinux_1_3_armv7l", "manylinux_2_28_armv7l", "linux_aarch64"]
        assert not [tag for tag in others if installs(on_musl, f"cp312-cp312-{tag}")]
        assert has(on_musl, "platform_machine", "armv8l")


def test_the_wheels_of_armv8l_do_not_install_on_armv7l() -> None:
    target = Target("3.12", "linux-armv7l-glibc2.28")
    assert installs(target, "cp312-cp312-manylinux_2_28_armv7l")
    assert not installs(target, "cp312-cp312-linux_armv8l")
    assert not installs(target, "cp312-cp312-manylinux_2_28_armv8l")


def test_a_platform_written_as_a_manylinux_tag_of_another_architecture_is_taken() -> (
    None
):
    # As on master: the name tells the machine, whatever wheels exist for it.
    target = Target("3.12", "manylinux_2_28_armv6l")
    assert installs(target, "cp312-cp312-linux_armv6l")
    assert not installs(target, "cp312-cp312-manylinux_2_28_armv6l")


@pytest.mark.parametrize(
    ("platform", "meant"),
    [
        ("linux-arm64-glibc2.28", "aarch64, not arm64"),
        ("linux-arm64-musl1.2", "aarch64, not arm64"),
        ("manylinux_2_28_arm64", "aarch64, not arm64"),
        ("linux-amd64-glibc2.28", "x86_64, not amd64"),
        ("musllinux_1_2_amd64", "x86_64, not amd64"),
        ("manylinux2014_amd64", "x86_64, not amd64"),
        ("linux-x64-glibc2.28", "x86_64, not x64"),
        ("linux-x86-musl1.2", "i686, not x86"),
    ],
)
def test_a_linux_architecture_under_the_name_of_another_system_is_an_error(
    platform: str, meant: str
) -> None:
    told = f"platform {platform!r}; Linux wheels call the architecture {meant}"
    with pytest.raises(TargetError, match=re.escape(told)):
        Target("3.12", platform)


@pytest.mark.parametrize(
    ("platform", "meant"),
    [
        ("linux-X86_64-glibc2.28", "x86_64, not X86_64"),
        ("manylinux_2_28_X86_64", "x86_64, not X86_64"),
        ("manylinux2014_Aarch64", "aarch64, not Aarch64"),
        ("linux-ARMV6L-musl1.2", "armv6l, not ARMV6L"),
        ("musllinux_1_2_S390X", "s390x, not S390X"),
        # As Windows reports them.
        ("linux-AMD64-glibc2.28", "x86_64, not AMD64"),
        ("linux-ARM64-musl1.2", "aarch64, not ARM64"),
    ],
)
def test_a_linux_architecture_that_is_not_in_lower_case_is_an_error(
    platform: str, meant: str
) -> None:
    # No Linux machine reports such a name. Taken as written, the target would
    # get no manylinux wheel and no requirement for the machine that is meant.
    told = f"platform {platform!r}; Linux wheels call the architecture {meant}"
    with pytest.raises(TargetError, match=re.escape(told)):
        Target("3.12", platform)


def test_a_target_is_shown_as_it_was_written() -> None:
    assert str(Target("3.12", LINUX)) == "py3.12/linux-x86_64-glibc2.28"
    assert str(Target("3.13t", "win_amd64")) == "py3.13t/win_amd64"


def test_targets_are_the_same_when_python_and_platform_are() -> None:
    assert Target("3.12", LINUX) == Target("3.12", LINUX)
    assert Target("3.12", LINUX) != Target("3.12.4", LINUX)
    assert Target("3.12", LINUX) != Target("3.12", WINDOWS)
    assert len({Target("3.12", LINUX), Target("3.12", LINUX)}) == 1


# -- wheels ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("platform", "best_first"),
    [
        (
            LINUX,
            [
                "cp312-cp312-linux_x86_64",
                "cp312-cp312-manylinux_2_28_x86_64",
                "cp312-cp312-manylinux_2_27_x86_64",
                "cp312-cp312-manylinux_2_17_x86_64",
                "cp312-cp312-manylinux2014_x86_64",
                "cp312-cp312-manylinux_2_16_x86_64",
                "cp312-cp312-manylinux_2_12_x86_64",
                "cp312-cp312-manylinux2010_x86_64",
                "cp312-cp312-manylinux_2_11_x86_64",
                "cp312-cp312-manylinux_2_5_x86_64",
                "cp312-cp312-manylinux1_x86_64",
                "cp312-abi3-manylinux_2_28_x86_64",
                "cp312-abi3-manylinux1_x86_64",
                "cp312-none-manylinux_2_28_x86_64",
                "cp311-abi3-manylinux_2_28_x86_64",
                "cp38-abi3-manylinux_2_28_x86_64",
                "py312-none-manylinux_2_28_x86_64",
                "py3-none-manylinux_2_28_x86_64",
                "cp312-none-any",
                "py312-none-any",
                "py3-none-any",
                "py311-none-any",
            ],
        ),
        (
            MUSL,
            [
                "cp312-cp312-linux_aarch64",
                "cp312-cp312-musllinux_1_2_aarch64",
                "cp312-cp312-musllinux_1_1_aarch64",
                "cp312-cp312-musllinux_1_0_aarch64",
                "cp312-abi3-musllinux_1_2_aarch64",
                "py3-none-musllinux_1_2_aarch64",
                "py3-none-any",
            ],
        ),
        (
            MAC,
            [
                "cp312-cp312-macosx_14_0_arm64",
                "cp312-cp312-macosx_14_0_universal2",
                "cp312-cp312-macosx_13_0_arm64",
                "cp312-cp312-macosx_11_0_arm64",
                "cp312-cp312-macosx_11_0_universal2",
                "cp312-cp312-macosx_10_9_universal2",
                "cp312-abi3-macosx_11_0_arm64",
                "py3-none-any",
            ],
        ),
        (
            OLD_MAC,
            [
                "cp312-cp312-macosx_10_13_x86_64",
                "cp312-cp312-macosx_10_13_universal2",
                "cp312-cp312-macosx_10_9_x86_64",
                "cp312-cp312-macosx_10_9_universal2",
                "cp312-abi3-macosx_10_9_x86_64",
                "py3-none-any",
            ],
        ),
        (
            WINDOWS,
            [
                "cp312-cp312-win_amd64",
                "cp312-abi3-win_amd64",
                "cp312-none-win_amd64",
                "cp311-abi3-win_amd64",
                "py3-none-win_amd64",
                "py3-none-any",
            ],
        ),
    ],
)
def test_a_better_wheel_has_a_lower_rank(platform: str, best_first: list[str]) -> None:
    target = Target("3.12", platform)
    ranks = [rank(target, wheel) for wheel in best_first]
    assert ranks == sorted(set(ranks))


def test_a_wheel_for_several_platforms_is_ranked_by_the_best_of_them() -> None:
    target = Target("3.12", LINUX)
    both = "cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64"
    assert rank(target, both) == rank(target, "cp312-cp312-manylinux_2_17_x86_64")
    assert rank(target, both) < rank(target, "cp312-cp312-manylinux2014_x86_64")
    assert rank(target, "py2.py3-none-any") == rank(target, "py3-none-any")
    # One tag that fits is enough, whatever the others are.
    assert rank(target, "cp312-cp312-manylinux_2_28_x86_64.win_amd64") == rank(
        target, "cp312-cp312-manylinux_2_28_x86_64"
    )


@pytest.mark.parametrize(
    ("python", "platform", "wheel"),
    [
        # Another operating system or another C library.
        ("3.12", LINUX, "cp312-cp312-win_amd64"),
        ("3.12", LINUX, "cp312-cp312-macosx_11_0_x86_64"),
        ("3.12", LINUX, "cp312-cp312-musllinux_1_2_x86_64"),
        ("3.12", MUSL, "cp312-cp312-manylinux_2_28_aarch64"),
        ("3.12", MAC, "cp312-cp312-manylinux_2_28_aarch64"),
        ("3.12", WINDOWS, "cp312-cp312-manylinux_2_28_x86_64"),
        # A newer system than the target has.
        ("3.12", LINUX, "cp312-cp312-manylinux_2_29_x86_64"),
        ("3.12", "manylinux2014_x86_64", "cp312-cp312-manylinux_2_28_x86_64"),
        ("3.12", MUSL, "cp312-cp312-musllinux_1_3_aarch64"),
        ("3.12", MAC, "cp312-cp312-macosx_15_0_arm64"),
        ("3.12", OLD_MAC, "cp312-cp312-macosx_10_14_x86_64"),
        # A system from before manylinux, which starts later away from x86.
        ("3.12", LINUX, "cp312-cp312-manylinux_2_4_x86_64"),
        ("3.12", "linux-aarch64-glibc2.28", "cp312-cp312-manylinux_2_16_aarch64"),
        ("3.12", "linux-aarch64-glibc2.28", "cp312-cp312-manylinux1_aarch64"),
        # Another processor.
        ("3.12", LINUX, "cp312-cp312-manylinux_2_28_aarch64"),
        ("3.12", "linux-aarch64-glibc2.28", "cp312-cp312-manylinux_2_28_x86_64"),
        ("3.12", MAC, "cp312-cp312-macosx_10_9_x86_64"),
        ("3.12", OLD_MAC, "cp312-cp312-macosx_11_0_arm64"),
        ("3.12", WINDOWS, "cp312-cp312-win32"),
        ("3.12", WINDOWS, "cp312-cp312-win_arm64"),
        ("3.12", "win32", "cp312-cp312-win_amd64"),
        ("3.12", "win_arm64", "cp312-cp312-win_amd64"),
        # Another Python.
        ("3.12", LINUX, "cp311-cp311-manylinux_2_28_x86_64"),
        ("3.12", LINUX, "cp313-cp313-manylinux_2_28_x86_64"),
        ("3.12", LINUX, "cp313-abi3-manylinux_2_28_x86_64"),
        ("3.12", LINUX, "py313-none-any"),
        ("3.12", LINUX, "py2-none-any"),
        ("3.12", LINUX, "pp312-pypy312_pp73-manylinux_2_28_x86_64"),
    ],
)
def test_a_wheel_built_for_something_else_does_not_install(
    python: str, platform: str, wheel: str
) -> None:
    assert Target(python, platform).wheel_rank(parse_tag(wheel)) is None


def test_a_file_without_tags_does_not_install() -> None:
    assert Target("3.12", LINUX).wheel_rank(frozenset()) is None


@pytest.mark.parametrize(
    ("platform", "wheel"),
    [
        (LINUX, "cp312-cp312-manylinux_2_5_x86_64"),
        (LINUX, "cp312-cp312-manylinux1_x86_64"),
        (LINUX, "cp32-abi3-manylinux1_x86_64"),
        ("linux-i686-glibc2.28", "cp312-cp312-manylinux1_i686"),
        ("linux-aarch64-glibc2.28", "cp312-cp312-manylinux_2_17_aarch64"),
        ("linux-aarch64-glibc2.28", "cp312-cp312-manylinux2014_aarch64"),
        (MUSL, "cp312-cp312-musllinux_1_0_aarch64"),
        (MAC, "cp312-cp312-macosx_10_9_universal2"),
        (MAC, "cp312-cp312-macosx_11_0_arm64"),
        (OLD_MAC, "cp312-cp312-macosx_10_9_universal2"),
        (OLD_MAC, "cp312-cp312-macosx_10_9_intel"),
        ("win32", "cp312-cp312-win32"),
        ("win_arm64", "cp312-cp312-win_arm64"),
    ],
)
def test_a_wheel_for_an_older_or_a_wider_system_installs(
    platform: str, wheel: str
) -> None:
    assert installs(Target("3.12", platform), wheel)


# -- Requires-Python ------------------------------------------------------------


def test_a_file_that_states_no_python_suits_every_python() -> None:
    [interpreter] = Target("3.12.4", LINUX).interpreters
    assert interpreter.supports(None)


@pytest.mark.parametrize(
    ("python", "requires_python", "supported"),
    [
        ("3.12", ">=3.8", [True, True]),
        ("3.12", ">=3.8,<4", [True, True]),
        ("3.12", "==3.12.*", [True, True]),
        ("3.12", "<3.12", [False, False]),
        ("3.12", ">=3.13", [False, False]),
        ("3.12", ">=3.12.4", [True, False]),
        ("3.12", "!=3.12.0", [True, False]),
        ("3.12", "<3.12.1", [False, True]),
        ("3.12.4", ">=3.12.4", [True]),
        ("3.12.4", ">3.12.4", [False]),
        ("3.12.4", "<3.12.4", [False]),
        ("3.13t", ">=3.13", [True, True]),
    ],
)
def test_requires_python_is_decided_by_the_complete_version(
    python: str, requires_python: str, supported: list[bool]
) -> None:
    target = Target(python, LINUX)
    stated = SpecifierSet(requires_python)
    # The second time each interpreter answers from what it worked out before.
    for _ in range(2):
        assert [
            interpreter.supports(stated) for interpreter in target.interpreters
        ] == supported


def test_one_interpreter_answers_each_question_for_its_own_requires_python() -> None:
    [interpreter] = Target("3.12.4", LINUX).interpreters
    asked = [">=3.13", ">=3.8", ">=3.13", "<3.12", ">=3.8"]
    assert [interpreter.supports(SpecifierSet(stated)) for stated in asked] == [
        False,
        True,
        False,
        False,
        True,
    ]


@pytest.mark.parametrize(
    "requires_python",
    [f">={ABSURD}", f"=={ABSURD}.*", f">=3.8,!={ABSURD}"],
    ids=[">=absurd", "==absurd.*", ">=3.8,!=absurd"],
)
def test_a_requires_python_that_python_refuses_to_read_limits_nothing(
    requires_python: str,
) -> None:
    target = Target("3.12", LINUX)
    stated = SpecifierSet(requires_python)
    for _ in range(2):
        assert [
            interpreter.supports(stated) for interpreter in target.interpreters
        ] == [True, True]


# -- environment markers --------------------------------------------------------


def test_a_requirement_without_a_marker_is_always_needed() -> None:
    [interpreter] = Target("3.12.4", LINUX).interpreters
    assert interpreter.applies(None)
    assert interpreter.applies(None, extras("a"))


@pytest.mark.parametrize(
    ("platform", "os_name", "sys_platform", "system", "machine"),
    [
        ("linux-x86_64-glibc2.28", "posix", "linux", "Linux", "x86_64"),
        ("manylinux_2_28_x86_64", "posix", "linux", "Linux", "x86_64"),
        ("linux-aarch64-glibc2.28", "posix", "linux", "Linux", "aarch64"),
        ("linux-aarch64-musl1.2", "posix", "linux", "Linux", "aarch64"),
        ("musllinux_1_2_x86_64", "posix", "linux", "Linux", "x86_64"),
        ("macos-14-arm64", "posix", "darwin", "Darwin", "arm64"),
        ("macosx_14_0_arm64", "posix", "darwin", "Darwin", "arm64"),
        ("macos-10.13-x86_64", "posix", "darwin", "Darwin", "x86_64"),
        ("windows-amd64", "nt", "win32", "Windows", "AMD64"),
        ("win_amd64", "nt", "win32", "Windows", "AMD64"),
        ("windows-arm64", "nt", "win32", "Windows", "ARM64"),
        ("win_arm64", "nt", "win32", "Windows", "ARM64"),
        ("windows-x86", "nt", "win32", "Windows", "x86"),
        ("win32", "nt", "win32", "Windows", "x86"),
    ],
)
def test_markers_see_the_platform_of_the_target(
    platform: str, os_name: str, sys_platform: str, system: str, machine: str
) -> None:
    target = Target("3.12", platform)
    assert has(target, "os_name", os_name)
    assert has(target, "sys_platform", sys_platform)
    assert has(target, "platform_system", system)
    assert has(target, "platform_machine", machine)


@pytest.mark.parametrize("platform", [LINUX, MUSL, MAC, WINDOWS])
def test_markers_see_cpython_of_the_version_of_the_target(platform: str) -> None:
    target = Target("3.12.4", platform)
    assert has(target, "implementation_name", "cpython")
    assert has(target, "platform_python_implementation", "CPython")
    assert has(target, "python_version", "3.12")
    assert has(target, "python_full_version", "3.12.4")
    assert has(target, "implementation_version", "3.12.4")


@pytest.mark.parametrize(
    ("python", "platform", "marker", "applies"),
    [
        ("3.12", LINUX, 'python_version >= "3.12"', [True, True]),
        ("3.12", LINUX, 'python_version < "3.12"', [False, False]),
        ("3.12", LINUX, 'python_version == "3.12"', [True, True]),
        ("3.9", LINUX, 'python_version < "3.10"', [True, True]),
        ("3.10", LINUX, 'python_version < "3.9"', [False, False]),
        ("3.13t", LINUX, 'python_version >= "3.13"', [True, True]),
        ("3.12", LINUX, 'python_full_version >= "3.12.4"', [True, False]),
        ("3.12", LINUX, 'python_full_version < "3.12.1"', [False, True]),
        ("3.12", LINUX, 'python_full_version >= "3.12.0"', [True, True]),
        ("3.12.4", LINUX, 'python_full_version == "3.12.4"', [True]),
        ("3.12.4", LINUX, 'python_full_version > "3.12.4"', [False]),
        ("3.12", LINUX, 'sys_platform == "win32"', [False, False]),
        ("3.12", LINUX, 'sys_platform != "win32"', [True, True]),
        ("3.12", WINDOWS, 'sys_platform == "win32"', [True, True]),
        ("3.12", MAC, 'sys_platform == "darwin"', [True, True]),
        ("3.12", MAC, 'sys_platform == "linux" or os_name == "nt"', [False, False]),
        ("3.12", MAC, 'platform_machine in "arm64 aarch64"', [True, True]),
        ("3.12", WINDOWS, 'os_name == "nt" and python_version < "3.13"', [True, True]),
        ("3.12", LINUX, 'platform_python_implementation == "PyPy"', [False, False]),
        # A backslash in a text stands for itself: this is not "darwin".
        ("3.12", MAC, r'sys_platform == "dar\\x77in"', [False, False]),
        ("3.12", MAC, r'sys_platform != "dar\\x77in"', [True, True]),
        ("3.12", WINDOWS, r'os_name == "nt\\"', [False, False]),
    ],
)
def test_a_marker_is_decided_for_each_patch_release_of_the_target(
    python: str, platform: str, marker: str, applies: list[bool]
) -> None:
    assert answers(Target(python, platform), marker) == applies


@pytest.mark.parametrize(
    ("marker", "asked"),
    [
        ('extra == "a"', ["a"]),
        ('extra == "a"', ["a", "b"]),
        ('extra == "a" or extra == "b"', ["b"]),
        ('extra == "Big_Extra"', ["big-extra"]),
        ('extra == "a" and sys_platform == "linux"', ["a", "b"]),
        ('extra != "a"', []),
        ('extra != "a"', ["a", "b"]),
        ('sys_platform == "linux"', ["a", "b"]),
    ],
)
def test_a_marker_applies_when_one_of_the_extras_asked_for_satisfies_it(
    marker: str, asked: list[str]
) -> None:
    [interpreter] = Target("3.12.4", LINUX).interpreters
    assert interpreter.applies(Marker(marker), extras(*asked))


@pytest.mark.parametrize(
    ("marker", "asked"),
    [
        ('extra == "a"', []),
        ('extra == "a"', ["b"]),
        ('extra == "a"', ["b", "c"]),
        # pip asks once for each extra, so no single answer has both.
        ('extra == "a" and extra == "b"', ["a", "b"]),
        ('extra == "a" and sys_platform == "win32"', ["a", "b"]),
        ('extra != "a"', ["a"]),
        ('sys_platform == "win32"', ["a", "b"]),
    ],
)
def test_a_marker_that_no_extra_asked_for_satisfies_does_not_apply(
    marker: str, asked: list[str]
) -> None:
    [interpreter] = Target("3.12.4", LINUX).interpreters
    assert not interpreter.applies(Marker(marker), extras(*asked))


def test_one_interpreter_answers_each_question_for_its_own_extras() -> None:
    [interpreter] = Target("3.12.4", LINUX).interpreters
    marker = Marker('extra == "a"')
    asked = [(), ("a",), ("b",), ("a",), (), ("a", "b"), ("b", "c")]
    assert [interpreter.applies(marker, extras(*names)) for names in asked] == [
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("platform", [LINUX, MUSL, MAC, WINDOWS])
@pytest.mark.parametrize("name", ["platform_release", "platform_version"])
def test_the_release_and_the_version_of_the_system_are_empty_on_a_target(
    platform: str, name: str
) -> None:
    # A target tells neither, and the first machine that is planned has none.
    target = Target("3.12", platform)
    assert has(target, name, "")
    assert [interpreter.system for interpreter in target.interpreters] == [
        System(),
        System(),
    ]


@pytest.mark.parametrize(
    ("marker", "applies"),
    [
        # packaging compares the release as a version, and none is no version.
        ('platform_release >= "20.0"', False),
        ('platform_release < "20.0"', False),
        ('platform_release == "10"', False),
        ('platform_release != "10"', False),
        ('sys_platform == "darwin" and platform_release >= "25.0"', False),
        ('sys_platform == "darwin" or platform_release >= "25.0"', True),
        # Texts are compared as they are.
        ('"generic" in platform_release', False),
        ('"generic" not in platform_release', True),
        ('platform_version == "10"', False),
        ('platform_version != "10"', True),
        ('"Ubuntu" in platform_version', False),
    ],
)
def test_a_marker_about_the_release_is_decided_as_where_the_system_tells_none(
    marker: str, *, applies: bool
) -> None:
    assert answers(Target("3.12", MAC), marker) == [applies, applies]


@pytest.mark.parametrize("name", ["platform_release", "platform_version"])
@pytest.mark.parametrize(
    ("one", "other"),
    [
        ('{name} == "10"', '{name} != "10"'),
        ('{name} < "20.0"', '{name} >= "20.0"'),
        ('{name} <= "20.0"', '{name} > "20.0"'),
        ('"generic" in {name}', '"generic" not in {name}'),
        ('{name} in "10 11"', '{name} not in "10 11"'),
    ],
)
def test_a_condition_on_the_release_and_its_opposite_never_both_apply(
    name: str, one: str, other: str
) -> None:
    # A requirement for one release and another for every other release are
    # alternatives. Taken together they may fit no release of a package.
    first, second = Marker(one.format(name=name)), Marker(other.format(name=name))
    systems = [
        System(),
        System("10", "10"),
        System("20.0", "20.0"),
        System("23.4.0", "generic"),
        System("5.15.0-91-generic", "#101-Ubuntu SMP"),
    ]
    for platform in (LINUX, MAC, WINDOWS):
        for interpreter in Target("3.12", platform).interpreters:
            for system in systems:
                machine = interpreter.on(system)
                assert not (machine.applies(first) and machine.applies(second))


def test_extras_still_decide_a_marker_about_the_release_of_the_system() -> None:
    [interpreter] = Target("3.12.4", MAC).interpreters
    marker = Marker('extra == "a" and "generic" not in platform_release')
    assert interpreter.applies(marker, extras("a"))
    assert interpreter.applies(marker, extras("a", "b"))
    assert not interpreter.applies(marker, extras("b"))
    assert not interpreter.applies(marker)


@pytest.mark.parametrize(
    ("marker", "applies"),
    [
        # packaging cannot write such a text, and need not to compare it.
        (r'os_name == "\x27\x22"', False),
        (r'os_name != "\x27\x22"', True),
        (r"os_name == 'posix' and '\x27\x22' not in sys_platform", True),
    ],
)
def test_a_text_with_both_quotation_marks_is_compared_like_any_other(
    marker: str, *, applies: bool
) -> None:
    assert answers(Target("3.12", LINUX), marker) == [applies, applies]


@pytest.mark.parametrize(
    "marker",
    [
        # No such comparison of two texts.
        'os_name ~= "posix"',
        'sys_platform ~= "linux"',
        # Names that only mean something in a lock file.
        '"docs" in extras',
        '"dev" in dependency_groups',
        # A number that Python refuses to read.
        pytest.param(f'python_version == "{ABSURD}"', id="python_version == absurd"),
        pytest.param(f'python_full_version > "{ABSURD}"', id="full version > absurd"),
        pytest.param(f'"{ABSURD}" < implementation_version', id="absurd < version"),
    ],
)
def test_a_marker_that_cannot_be_decided_counts_as_needed(marker: str) -> None:
    target = Target("3.12", LINUX)
    assert answers(target, marker) == [True, True]
    assert answers(target, marker, "a", "b") == [True, True]


def test_the_same_python_on_two_platforms_is_two_interpreters() -> None:
    [on_linux] = Target("3.12.4", LINUX).interpreters
    [on_windows] = Target("3.12.4", WINDOWS).interpreters
    assert on_linux.version == on_windows.version
    assert on_linux != on_windows
    assert len({on_linux, on_windows}) == 2
    windows_only = Marker('sys_platform == "win32"')
    assert on_windows.applies(windows_only)
    assert not on_linux.applies(windows_only)


# -- the release and the version of the operating system ------------------------


def test_an_interpreter_on_another_system_sees_its_release_and_its_version() -> None:
    system = System("23.4.0", "Darwin Kernel Version 23.4.0")
    for first in Target("3.12", MAC).interpreters:
        twin = first.on(system)
        assert twin.system == system
        assert twin.applies(Marker('platform_release == "23.4.0"'))
        assert twin.applies(Marker('platform_release >= "20.0"'))
        assert not twin.applies(Marker('platform_release < "20.0"'))
        assert twin.applies(Marker('"Darwin" in platform_version'))
        assert not twin.applies(Marker('platform_version == ""'))
        # The interpreter it was asked of is as it was.
        assert first.system == System()
        assert not first.applies(Marker('platform_release >= "20.0"'))
        assert first.applies(Marker('platform_version == ""'))


def test_an_interpreter_on_another_system_is_the_same_python_on_the_same_platform() -> (
    None
):
    newest, oldest = Target("3.12", MAC).interpreters
    system = System("23.4.0")
    assert newest.on(system).version == newest.version
    assert oldest.on(system).version == oldest.version
    assert newest.on(system) is not oldest.on(system)
    for twin in (newest.on(system), oldest.on(system)):
        assert twin.applies(Marker('sys_platform == "darwin"'))
        assert twin.applies(Marker('platform_machine == "arm64"'))
        assert twin.applies(Marker(f'python_full_version == "{twin.version}"'))
        assert twin.applies(Marker('extra == "a"'), extras("a"))
        assert not twin.applies(Marker('extra == "a"'), extras("b"))
    stated = SpecifierSet(">=3.12.4")
    assert newest.on(system).supports(stated)
    assert not oldest.on(system).supports(stated)


def test_the_twin_on_a_system_is_the_same_interpreter_whichever_twin_is_asked() -> None:
    [first] = Target("3.12.4", MAC).interpreters
    one, other = System("23.4.0"), System("24.0.0", "a build")
    twin = first.on(one)
    assert twin is not first
    assert first.on(one) is twin
    assert first.on(System("23.4.0", "")) is twin
    # The twin of a twin is the twin.
    assert twin.on(one) is twin
    assert twin.on(other) is first.on(other)
    assert first.on(other).on(one) is twin
    assert twin.on(System()) is first
    assert first.on(System()) is first


def test_equal_targets_do_not_share_their_twins() -> None:
    [here] = Target("3.12.4", MAC).interpreters
    [there] = Target("3.12.4", MAC).interpreters
    system = System("23.4.0")
    assert here.on(system) is not there.on(system)
    assert here.on(system).on(System()) is here


@pytest.mark.parametrize(
    "marker",
    [
        'platform_release >= "20.0"',
        '"Ubuntu" in platform_version',
        "platform.version == 'x'",
        'sys_platform == "darwin" and (extra == "a" or platform_release < "9")',
    ],
)
def test_a_marker_that_names_the_release_or_the_version_asks_for_the_system(
    marker: str,
) -> None:
    parsed = Marker(marker)
    found = SystemMarker.of(parsed, extras("a", "b"))
    assert found is not None
    assert found.marker is parsed
    assert found.text == str(parsed)
    assert found.extras == extras("a", "b")


@pytest.mark.parametrize(
    "marker",
    [
        'sys_platform == "darwin"',
        'platform_system == "Linux" and platform_machine == "x86_64"',
        'platform_python_implementation == "CPython"',
        'python_full_version >= "3.12.4"',
        'extra == "a"',
    ],
)
def test_a_marker_that_names_neither_does_not_ask_for_the_system(marker: str) -> None:
    assert SystemMarker.of(Marker(marker)) is None
    assert SystemMarker.of(Marker(marker), extras("a")) is None


def test_a_requirement_without_a_marker_does_not_ask_for_the_system() -> None:
    assert SystemMarker.of(None) is None
    assert SystemMarker.of(None, extras("a")) is None


def test_a_marker_that_cannot_be_written_out_does_not_ask_for_the_system() -> None:
    marker = Marker(r'platform_release >= "20.0" and os_name != "\x27\x22"')
    with pytest.raises(ValueError, match="both quote characters"):
        str(marker)
    assert SystemMarker.of(marker) is None
    # It is decided as it is, on whichever system.
    [first] = Target("3.12.4", MAC).interpreters
    assert not first.applies(marker)
    assert first.on(System("23.4.0")).applies(marker)


def test_markers_with_the_same_text_and_the_same_extras_are_one() -> None:
    marker = 'platform_release >= "20.0"'
    assert asking(marker) == asking("platform_release>='20.0'")
    assert len({asking(marker), asking("platform_release>='20.0'")}) == 1
    assert asking(marker, "a", "b") == asking(marker, "b", "a")
    assert asking(marker) != asking(marker, "a")
    assert asking(marker) != asking('platform_release > "20.0"')


@pytest.mark.parametrize(
    ("markers", "releases"),
    [
        (['platform_release == "10"', 'platform_release != "10"'], ["000", "10"]),
        (['platform_release < "20.0"', 'platform_release >= "20.0"'], ["000", "999"]),
        (['platform_release <= "20.0"', 'platform_release > "20.0"'], ["000", "999"]),
        (['platform_release ~= "20.1"'], ["20.1"]),
        (['platform_release === "5.15.0-91-generic"'], ["5.15.0-91-generic"]),
        # Any version that begins so: the text itself is none.
        (['platform_release == "20.*"', 'platform_release != "20.*"'], ["000", "20"]),
        (
            ['"generic" in platform_release', '"generic" not in platform_release'],
            ["generic"],
        ),
        (
            ['platform_release in "10 11"', 'platform_release not in "10 11"'],
            ["000"],
        ),
        # Either of the two alone tells as much as both.
        (['"generic" not in platform_release'], ["generic"]),
        (['platform_release not in "10 11"'], ["000"]),
        # No version to compare with, so the texts are compared: as equal or not.
        (['platform_release >= "5.15.0-91-generic"'], ["5.15.0-91-generic"]),
        # The text with ".1" appended is no version, and nothing else that
        # comes from the text is above it.
        (['platform_release > "20.0.post1"'], ["999"]),
    ],
)
def test_each_answer_to_a_comparison_with_the_release_has_a_system(
    markers: list[str], releases: list[str]
) -> None:
    assert releases_apart(*markers) == releases
    [first] = Target("3.12.4", MAC).interpreters
    machines = [first, *(first.on(System(release)) for release in releases)]
    for marker in markers:
        decided = {machine.applies(Marker(marker)) for machine in machines}
        assert decided == {True, False}


@pytest.mark.parametrize(
    ("markers", "versions"),
    [
        (['platform_version == "#1 SMP"', 'platform_version != "#1 SMP"'], ["#1 SMP"]),
        (
            ['"Ubuntu" in platform_version', '"Ubuntu" not in platform_version'],
            ["Ubuntu"],
        ),
        (
            ['platform_version in "Ubuntu"', 'platform_version not in "Ubuntu"'],
            ["0"],
        ),
        # Either of the two alone tells as much as both.
        (['"Ubuntu" not in platform_version'], ["Ubuntu"]),
        (['platform_version not in "Ubuntu 22"'], ["000"]),
        # The version is a text, and of two texts one is not above the other.
        (['platform_version <= "5"', 'platform_version >= "5.1"'], ["5", "5.1"]),
        # A text with one of the quotation marks is written in the other.
        (["platform_version == 'say \"hi\"'"], ['say "hi"']),
        (
            ['"it\'s" in platform_version', "'say \"hi\"' in platform_version"],
            ["it's", 'say "hi"'],
        ),
        # A backslash in a text stands for itself, also where the text is tried.
        ([r'platform_version == "C:\\x77"'], [r"C:\x77"]),
        ([r'"\\" in platform_version'], ["\\"]),
    ],
)
def test_each_answer_to_a_comparison_with_the_version_has_a_system(
    markers: list[str], versions: list[str]
) -> None:
    assert versions_apart(*markers) == versions
    [first] = Target("3.12.4", LINUX).interpreters
    machines = [first, *(first.on(System("", version)) for version in versions)]
    for marker in markers:
        decided = {machine.applies(Marker(marker)) for machine in machines}
        assert decided == {True, False}


@pytest.mark.parametrize(
    "marker",
    [
        # No such comparison of two texts: it counts as needed everywhere.
        'platform_version ~= "5"',
        # No text is below or above another.
        'platform_version < "5" or platform_version > "5"',
        # Another platform decides.
        'sys_platform == "win32" and platform_release >= "20.0"',
        'sys_platform == "darwin" or platform_release >= "20.0"',
        # An extra that is not asked for.
        'extra == "a" and platform_release >= "20.0"',
        # A text that merely holds the name of the variable.
        'os_name == "platform_release"',
        'platform_machine == "arm64" or "platform_version" in sys_platform',
        # Another variable where a text would be: there is no text to try.
        "platform_release == os_name",
        "os_name == platform_version",
    ],
)
def test_a_marker_that_every_system_decides_alike_tells_none_apart(marker: str) -> None:
    [first] = Target("3.12.4", MAC).interpreters
    assert told_apart(first, asking(marker)) == []
    assert told_apart(first, asking(marker, "b")) == []


def test_a_variable_that_is_compared_with_another_is_tried_without_their_texts() -> (
    None
):
    # packaging takes the name on the right for a text, which holds no "0".
    assert versions_apart("platform_version in sys_platform") == ["0"]


def test_without_markers_no_system_is_told_apart() -> None:
    [first] = Target("3.12.4", MAC).interpreters
    assert first.another_system([], [first]) is None


def test_the_extras_that_a_marker_is_decided_for_count() -> None:
    [first] = Target("3.12.4", MAC).interpreters
    marker = 'extra == "a" and platform_release >= "20.0"'
    assert told_apart(first, asking(marker, "b")) == []
    assert told_apart(first, asking(marker, "a")) == [System("999")]
    assert told_apart(first, asking(marker, "b", "a")) == [System("999")]
    # Asked of one project with the extra and of another without it.
    assert told_apart(first, asking(marker), asking(marker, "a")) == [System("999")]


def test_thresholds_get_one_system_for_each_answer_that_differs() -> None:
    # As pyobjc has them. Four texts, of which two are the same version. The
    # release above them all stands for those from 20 on.
    assert releases_apart(
        'platform_release >= "9.0"',
        'platform_release >= "10.0"',
        'platform_release >= "20.0"',
        'platform_release >= "20"',
        'platform_release >= "9.0" and platform_release < "20.0"',
    ) == ["999", "10.0", "9.0"]


@pytest.mark.parametrize(
    ("listed", "older"),
    [
        ('platform_release in "10 11"', 'platform_release < "10"'),
        ('platform_release in "23.4.0 23.5.0 23.6.0"', 'platform_release < "23.4"'),
    ],
)
def test_the_release_below_every_text_is_none_that_a_text_holds(
    listed: str, older: str
) -> None:
    # "0" is below every version, and it is a part of "10 11" as well. No
    # release that a machine tells is both in that list and before 10.
    [first] = Target("3.12.4", MAC).interpreters
    found = told_apart(first, asking(listed), asking(older))
    machines = [first, *(first.on(system) for system in found)]
    decided = [
        (machine.applies(Marker(listed)), machine.applies(Marker(older)))
        for machine in machines
    ]
    # Where the system tells no release, then below the texts, then above.
    assert decided == [(True, False), (False, True), (False, False)]


@pytest.mark.parametrize(
    "within", ['platform_release == "23.*"', 'platform_release ~= "23.0"']
)
def test_a_release_behind_a_range_of_releases_gets_a_system(within: str) -> None:
    # Every release that comes from the texts is inside the range or before it.
    after = 'platform_release >= "23.4"'
    [first] = Target("3.12.4", MAC).interpreters
    found = told_apart(first, asking(within), asking(after))
    machines = [first, *(first.on(system) for system in found)]
    assert (False, True) in {
        (machine.applies(Marker(within)), machine.applies(Marker(after)))
        for machine in machines
    }


def test_markers_on_the_release_and_on_the_version_get_every_pair_of_answers() -> None:
    [first] = Target("3.12.4", LINUX).interpreters
    markers = [
        asking('platform_release >= "5.4"'),
        asking('"Ubuntu" in platform_version'),
    ]
    found = told_apart(first, *markers)
    # Either alone before both together.
    assert found == [System("99"), System("", "Ubuntu"), System("99", "Ubuntu")]
    machines = [first, *(first.on(system) for system in found)]
    assert {
        tuple(machine.applies(marker.marker) for marker in markers)
        for machine in machines
    } == {(False, False), (False, True), (True, False), (True, True)}


def test_every_value_of_one_variable_is_tried_before_any_pair_of_values() -> None:
    # A pair for every release and every version is many more systems than
    # what waits for one of the two alone takes.
    [first] = Target("3.12.4", LINUX).interpreters
    markers = [
        *(asking(f'platform_release == "{release}"') for release in (4, 5, 6)),
        *(asking(f'"{name}" in platform_version') for name in ("Debian", "Ubuntu")),
    ]
    found = told_apart(first, *markers)
    alone = [
        System("4"),
        System("5"),
        System("6"),
        System("", "Debian"),
        System("", "Ubuntu"),
    ]
    assert found[: len(alone)] == alone
    together = {
        System(release, version)
        for release in ("4", "5", "6")
        for version in ("Debian", "Ubuntu")
    }
    assert set(found[len(alone) :]) == together
    assert len(found) == len(alone) + len(together)


def test_one_marker_on_both_gets_a_system_on_which_it_holds() -> None:
    [first] = Target("3.12.4", LINUX).interpreters
    marker = asking('platform_release >= "5.4" and "Ubuntu" in platform_version')
    assert told_apart(first, marker) == [System("99", "Ubuntu")]


def test_a_variable_that_no_marker_names_keeps_its_value() -> None:
    [first] = Target("3.12.4", LINUX).interpreters
    here = first.on(System("4.19", "#1 SMP Debian"))
    on_release = asking('platform_release >= "5.4"')
    on_version = asking('"Ubuntu" in platform_version')
    assert here.another_system([on_release], [here]) == System("99", "#1 SMP Debian")
    assert here.another_system([on_version], [here]) == System("4.19", "Ubuntu")


def test_a_text_that_is_empty_is_tried_like_any_other() -> None:
    # The empty text is also the value that tells nothing, and it is tried once.
    assert releases_apart('platform_release == ""', 'platform_release >= "3"') == [
        "00",
        "99",
    ]
    [first] = Target("3.12.4", LINUX).interpreters
    markers = [asking('platform_release == ""'), asking('platform_version == ""')]
    assert told_apart(first, *markers) == [
        System("0"),
        System("", "0"),
        System("0", "0"),
    ]


def test_the_same_markers_tell_the_same_systems_apart_in_whichever_order() -> None:
    [first] = Target("3.12.4", MAC).interpreters
    markers = [
        asking(f'platform_release >= "{release}"')
        for release in ("21.4", "9.0", "20.0", "10.0")
    ]
    expected = [System("999"), System("10.0"), System("20.0"), System("9.0")]
    assert told_apart(first, *markers) == expected
    assert told_apart(first, *reversed(markers)) == expected
    assert told_apart(first, *markers, *markers) == expected


def test_a_system_that_is_only_tried_is_not_kept() -> None:
    [first] = Target("3.12.4", MAC).interpreters
    marker = asking('platform_release >= "20.0"')
    assert first.another_system([marker], [first]) == System("999")
    assert first._twins == {System(): first}
    twin = first.on(System("999"))
    assert first.another_system([marker], [first, twin]) is None
    assert first._twins == {System(): first, System("999"): twin}


def test_a_number_that_python_refuses_to_read_is_no_reason_to_fail() -> None:
    [first] = Target("3.12.4", MAC).interpreters
    marker = asking(f'platform_release >= "{ABSURD}"')
    # Where the release is no version nothing is compared. Where it is one,
    # the comparison cannot be made, and the requirement counts as needed.
    assert not first.applies(marker.marker)
    assert first.on(System("23.4.0")).applies(marker.marker)
    [found] = told_apart(first, marker)
    assert first.on(found).applies(marker.marker)


def decisions_counted(monkeypatch: pytest.MonkeyPatch) -> list[Marker | None]:
    """Return a list that fills with every marker that an interpreter decides."""
    decided: list[Marker | None] = []
    applies = Interpreter.applies

    def counted(
        self: Interpreter,
        marker: Marker | None,
        extras: frozenset[NormalizedName] = frozenset(),
    ) -> bool:
        decided.append(marker)
        return applies(self, marker, extras)

    monkeypatch.setattr(Interpreter, "applies", counted)
    return decided


@pytest.mark.parametrize(
    ("marker", "asked", "planned", "decisions"),
    [
        # The one planned, the release below the text and the one above it,
        # which is told apart.
        ('platform_release >= "20.0"', [], [System()], 3),
        # Both planned, and each of the five values: none is told apart.
        ('platform_release >= "20.0"', [], [System(), System("999")], 7),
        # Once for each extra.
        ('platform_release >= "20.0"', ["a", "b"], [System()], 6),
        # Three comparisons on each of three systems.
        (
            'platform_release >= "20.0" and (extra == "a" or "x" in platform_release)',
            ["a"],
            [System()],
            9,
        ),
        # Two comparisons on the two planned and on five values for each of
        # the two variables: four releases without a version, four versions
        # without a release, sixteen pairs, and neither.
        (
            'platform_release >= "20.0" or "x" in platform_version',
            [],
            [System(), System("999")],
            54,
        ),
        # A long text counts once more for every hundred characters: twice
        # for the marker on each of three systems, and twice on each of the
        # two releases that are as long.
        (f'platform_release >= "{LONG}"', [], [System()], 13),
        # And so on each of the seven systems that are planned or tried, of
        # which five are as long.
        (f'platform_release >= "{LONG}"', [], [System(), System(LONG)], 31),
        # The same for a text that the version is compared with: the one
        # planned, two short versions and the text.
        (f'"{WORDS}" in platform_version', [], [System()], 14),
        # A planned system counts for the length of its version as well, also
        # where no marker names the version.
        ('platform_release >= "20.0"', [], [System(), System("1", WORDS)], 6),
        # A long text counts once more for each comparison of the marker
        # that is decided with it: for each extra,
        (f'platform_release >= "{LONG}"', ["a", "b"], [System()], 26),
        # and for each of three comparisons, whichever of them has the text.
        (
            f'platform_release >= "{LONG}" or os_name == "a" or os_name == "b"',
            [],
            [System()],
            30,
        ),
        # A pair counts for both its texts. Five comparisons' worth for the
        # marker on the one planned, on four releases without a version, on
        # four versions without a release and on seven pairs, and twice two
        # more on each of the five systems whose version is the long text.
        (
            f'"{WORDS}" in platform_version and platform_release >= "20.0"',
            [],
            [System()],
            100,
        ),
    ],
)
def test_finding_a_system_takes_no_more_comparisons_than_it_may(
    monkeypatch: pytest.MonkeyPatch,
    marker: str,
    asked: list[str],
    planned: list[System],
    decisions: int,
) -> None:
    [first] = Target("3.12.4", MAC).interpreters
    machines = [first.on(system) for system in planned]
    found = first.another_system([asking(marker, *asked)], machines)
    decided = decisions_counted(monkeypatch)
    # With just enough of them the search ends as it does with plenty.
    monkeypatch.setattr("artiwarm.targets.MAX_DECISIONS", decisions)
    assert first.another_system([asking(marker, *asked)], machines) == found
    enough = len(decided)
    # With one less, the system that would take the last one is not tried.
    monkeypatch.setattr("artiwarm.targets.MAX_DECISIONS", decisions - 1)
    with pytest.raises(TooManyTextsError):
        first.another_system([asking(marker, *asked)], machines)
    assert len(decided) == 2 * enough - 1


def test_the_systems_that_a_search_can_afford_are_found_before_it_is_given_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Six comparisons for each system that is planned or tried, of which ten
    # are afforded. The fourth search has four planned, and the six values
    # before the next release are as many again.
    monkeypatch.setattr("artiwarm.targets.MAX_DECISIONS", 60)
    [first] = Target("3.12.4", MAC).interpreters
    markers = [asking(f'platform_release == "{release}"') for release in range(1, 7)]
    machines = [first]
    for release in ("1", "2", "3"):
        assert first.another_system(markers, machines) == System(release)
        machines.append(first.on(System(release)))
    with pytest.raises(TooManyTextsError):
        first.another_system(markers, machines)
    assert set(first._twins) == {machine.system for machine in machines}


@pytest.mark.parametrize(
    ("markers", "comparisons", "found"),
    [
        pytest.param(
            [f'platform_release >= "{number}.0"' for number in range(3000)],
            3000,
            System("00000"),
            id="thousands of markers",
        ),
        pytest.param(
            [" or ".join(f'platform_release == "{n}.0"' for n in range(3000))],
            3000,
            System("00000"),
            id="one marker with thousands of texts",
        ),
        pytest.param(
            [
                f'platform_release == "a{number}" or "b{number}" in platform_version'
                for number in range(40)
            ],
            80,
            System("a0"),
            id="pairs of forty texts",
        ),
        pytest.param(
            [
                f'platform_release == "a{number}" and platform_release == "b{number}"'
                for number in range(300)
            ],
            600,
            None,
            id="hundreds of markers that every system decides alike",
        ),
    ],
)
def test_however_many_texts_there_are_a_search_decides_no_more_than_it_may(
    monkeypatch: pytest.MonkeyPatch,
    markers: list[str],
    comparisons: int,
    found: System | None,
) -> None:
    [first] = Target("3.12.4", MAC).interpreters
    asked = [asking(marker) for marker in markers]
    decided = decisions_counted(monkeypatch)
    if found is None:
        # Whether a system is told apart is not known when the search ends.
        with pytest.raises(TooManyTextsError):
            first.another_system(asked, [first])
    else:
        assert first.another_system(asked, [first]) == found
    systems = len(decided) // len(asked)
    assert 1 < systems <= MAX_DECISIONS // comparisons
    assert first._twins == {System(): first}


@pytest.mark.parametrize(
    "markers",
    [
        pytest.param(
            [
                f'platform_release >= "{"9" * 100_000}"',
                *(f'platform_release >= "{number}.0"' for number in range(20)),
            ],
            id="a few texts and a very long one",
        ),
        pytest.param(
            [f'platform_release >= "{"9" * 1_000_000}"'],
            id="one text of a million digits",
        ),
    ],
)
def test_a_text_that_is_too_long_to_try_is_decided_on_no_further_system(
    monkeypatch: pytest.MonkeyPatch, markers: list[str]
) -> None:
    [first] = Target("3.12.4", MAC).interpreters
    asked = [asking(marker) for marker in markers]
    decided = decisions_counted(monkeypatch)
    with pytest.raises(TooManyTextsError):
        first.another_system(asked, [first])
    # Only on the one that is planned, where the release is no version.
    assert len(decided) == len(asked)
    assert first._twins == {System(): first}


def test_as_many_thresholds_as_pyobjc_has_are_far_from_too_many() -> None:
    releases = [f"{major}.{minor}" for major in range(9, 27) for minor in (0, 4)]
    markers = [f'platform_release >= "{release}"' for release in releases]
    # The release above them all stands for those from the last one on.
    assert sorted(releases_apart(*markers)) == sorted([*releases[:-1], "999"])
