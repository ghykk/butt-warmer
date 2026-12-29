# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of install targets: which wheels and which requirements are theirs."""

import re

import pytest
from packaging.markers import Marker
from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag
from packaging.utils import NormalizedName, canonicalize_name

from artiwarm.targets import Target, TargetError
from tests.fake_pypi import LINUX

MUSL = "linux-aarch64-musl1.2"
MAC = "macos-14-arm64"
OLD_MAC = "macos-10.13-x86_64"
WINDOWS = "windows-amd64"
# More digits than Python turns into a number.
ABSURD = "9" * 5000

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
def test_the_release_and_the_version_of_the_system_are_empty(
    platform: str, name: str
) -> None:
    # A machine that is only described has neither.
    assert has(Target("3.12", platform), name, "")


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
    # alternatives. Taken together they may fit no release of a package. With
    # no release to go by, one of the two applies or neither does.
    for platform in (LINUX, MAC, WINDOWS):
        target = Target("3.12", platform)
        both = zip(
            answers(target, one.format(name=name)),
            answers(target, other.format(name=name)),
            strict=True,
        )
        assert not any(first and second for first, second in both)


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
