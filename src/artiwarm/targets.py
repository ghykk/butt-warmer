# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Install targets: a Python version on a platform, and what installs there."""

import re
from collections.abc import Iterator, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Final

from packaging import tags
from packaging.markers import Marker, UndefinedEnvironmentName
from packaging.specifiers import SpecifierSet
from packaging.utils import NormalizedName
from packaging.version import Version

_PYTHON: Final = re.compile(r"3\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?(?P<free>t?)")
_GLIBC: Final = re.compile(r"linux-(?P<arch>\w+)-glibc2\.(?P<minor>\d+)")
_MUSL: Final = re.compile(r"linux-(?P<arch>\w+)-musl1\.(?P<minor>\d+)")
_MACOS: Final = re.compile(
    r"macos-(?P<major>\d+)(?:\.(?P<minor>\d+))?-(?P<arch>arm64|x86_64)"
)
_WINDOWS: Final = re.compile(r"windows-(?P<arch>amd64|arm64|x86)")
# The same platforms written as the platform tag of a wheel, as pip takes them.
_TAG_FORMS: Final = (
    (re.compile(r"manylinux_2_(\d+)_(\w+)"), r"linux-\2-glibc2.\1"),
    (re.compile(r"manylinux2014_(\w+)"), r"linux-\1-glibc2.17"),
    (re.compile(r"manylinux2010_(\w+)"), r"linux-\1-glibc2.12"),
    (re.compile(r"manylinux1_(\w+)"), r"linux-\1-glibc2.5"),
    (re.compile(r"musllinux_1_(\d+)_(\w+)"), r"linux-\2-musl1.\1"),
    (re.compile(r"macosx_(\d+)_(\d+)_(arm64|x86_64)"), r"macos-\1.\2-\3"),
    (re.compile(r"win_(amd64|arm64)"), r"windows-\1"),
    (re.compile(r"win32"), "windows-x86"),
)

# The wheel tag and the value of platform.machine() per Windows architecture.
_WINDOWS_ARCH: Final = {
    "amd64": ("win_amd64", "AMD64"),
    "arm64": ("win_arm64", "ARM64"),
    "x86": ("win32", "x86"),
}
# glibc minor versions that also have a name from before PEP 600.
_LEGACY_MANYLINUX: Final = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}
# manylinux starts at glibc 2.5 on x86 and at 2.17 everywhere else.
_OLDEST_GLIBC_X86: Final = 5
_OLDEST_GLIBC: Final = 17
_X86: Final = frozenset({"x86_64", "i686"})
# The architectures that manylinux is defined for, as packaging knows them. On
# any other one a wheel has the tag of the machine itself or a musllinux tag.
_MANYLINUX_ARCHS: Final = frozenset(
    {
        "x86_64",
        "i686",
        "aarch64",
        "armv7l",
        "ppc64",
        "ppc64le",
        "s390x",
        "riscv64",
        "loongarch64",
    }
)
# A 32-bit Python on a 64-bit ARM kernel calls its machine armv8l. Wheels are
# built for armv7l, and packaging lists the tags of both there, those of
# armv8l first.
_ALSO_INSTALLS: Final = {"armv8l": ("armv8l", "armv7l")}
# What Docker, macOS and Windows call three architectures, in lower case. No
# Linux machine calls itself so and no Linux wheel is tagged with these names,
# so a target under one would only get pure wheels.
_LINUX_ARCH_ELSEWHERE: Final = {
    "arm64": "aarch64",
    "amd64": "x86_64",
    "x64": "x86_64",
    "x86": "i686",
}
# CPython dropped the "m" ABI flag in 3.8.
_FIRST_WITHOUT_M: Final = 8
# The first CPython that has a free-threaded build.
_FIRST_FREE_THREADED: Final = 13
# A patch number above any real one: "3.12" then stands for the newest 3.12.
_NEWEST_PATCH: Final = 99


class TargetError(ValueError):
    """A Python version or platform name is not understood."""


@dataclass(frozen=True, slots=True, eq=False)
class Interpreter:
    """One patch release of a target's Python.

    Environment markers and ``Requires-Python`` are decided by a complete
    version such as 3.12.4, which a target named "3.12" leaves open. Two
    interpreters are only equal when they are the same object, because the
    same version on another platform evaluates markers differently.
    """

    version: Version
    _environment: Mapping[str, str] = field(repr=False)
    _prepared: dict[str, dict[str, str]] = field(
        default_factory=dict, init=False, repr=False
    )
    _supported: dict[SpecifierSet, bool] = field(
        default_factory=dict, init=False, repr=False
    )

    def supports(self, requires_python: SpecifierSet | None) -> bool:
        """Say whether a ``Requires-Python`` value admits this interpreter.

        A value that cannot be read limits nothing, as when none is stated.
        """
        if requires_python is None:
            return True
        try:
            known = self._supported.get(requires_python)
            if known is None:
                known = requires_python.contains(self.version, prereleases=True)
                self._supported[requires_python] = known
        except ValueError:
            # packaging reads the versions of a specifier when it first needs
            # them, and Python refuses a number with thousands of digits.
            return True
        return known

    def applies(
        self,
        marker: Marker | None,
        extras: frozenset[NormalizedName] = frozenset(),
    ) -> bool:
        """Say whether a requirement with this marker is needed here.

        As in pip, the marker is tried with each extra in turn, and without
        any when none is asked for. ``platform_release`` and
        ``platform_version`` are empty, because a machine that is only
        described has neither: a comparison with them is decided as pip
        decides it on a machine that does not tell them. A marker that cannot
        be decided at all counts as needed: one file too many in the cache is
        the cheaper mistake.

        Args:
            marker: The requirement's environment marker, if it has one.
            extras: The extras asked of the project that states the requirement.
        """
        if marker is None:
            return True
        return any(self._evaluate(marker, extra) for extra in extras or ("",))

    def _evaluate(self, marker: Marker, extra: str) -> bool:
        environment = self._prepared.get(extra)
        if environment is None:
            environment = self._prepared[extra] = {**self._environment, "extra": extra}
        try:
            return marker.evaluate_prepared(environment)
        except (ValueError, UndefinedEnvironmentName):
            # A ValueError is packaging's for a comparison it does not define,
            # and Python's for a number with thousands of digits. The other is
            # for a name that only means something elsewhere, such as in a
            # lock file.
            return True


@dataclass(frozen=True)
class Target:
    """A Python version on a platform.

    Attributes:
        python: "3.12", "3.12.4" for one exact patch release, or "3.13t" for
            a free-threaded build, which Python has from 3.13 on.
        platform: For example "linux-x86_64-glibc2.28", "linux-aarch64-musl1.2",
            "windows-amd64" or "macos-14-arm64". The platform tag of a wheel
            means the same machine: "manylinux_2_28_x86_64", "win_amd64". The
            architecture of a Linux platform is written as Linux wheels write
            it, in lower case: "aarch64" and "x86_64", not "arm64", "amd64" or
            "X86_64". On one that manylinux is not defined for, such as
            "armv6l", the wheels that install are those with the tag of the
            machine itself ("linux_armv6l"), those with a musllinux tag on a
            musl platform, and pure ones. On "armv8l", a 32-bit Python on a
            64-bit ARM kernel, the wheels of "armv7l" install as well, as
            they do with pip.
        interpreters: The patch releases to plan for, the preferred one first.
            A target without a patch number covers its newest and its first
            release, because a marker may tell them apart.
    """

    python: str
    platform: str
    interpreters: tuple[Interpreter, ...] = field(init=False, repr=False, compare=False)
    _ranks: Mapping[tags.Tag, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Work out the wheel tags and marker environments of the target.

        Raises:
            TargetError: The Python version or the platform is not understood.
        """
        match = _PYTHON.fullmatch(self.python)
        if match is None:
            msg = (
                f"unknown Python version {self.python!r}; "
                "use for example 3.12, 3.12.4 or 3.13t"
            )
            raise TargetError(msg)
        minor = int(match["minor"])
        if match["free"] and minor < _FIRST_FREE_THREADED:
            msg = (
                f"unknown Python version {self.python!r}; "
                f"free-threaded builds start with 3.{_FIRST_FREE_THREADED}"
            )
            raise TargetError(msg)
        platforms, environment = _platform(self.platform)
        interpreter = f"cp3{minor}"
        abi = interpreter + (match["free"] or ("m" if minor < _FIRST_WITHOUT_M else ""))
        ranks: dict[tags.Tag, int] = {}
        for rank, tag in enumerate(_tags((3, minor), interpreter, abi, platforms)):
            ranks.setdefault(tag, rank)
        patches = (
            (int(match["patch"]),) if match["patch"] is not None else (_NEWEST_PATCH, 0)
        )
        interpreters = tuple(
            Interpreter(
                Version(f"3.{minor}.{patch}"),
                {
                    **environment,
                    "python_version": f"3.{minor}",
                    "python_full_version": f"3.{minor}.{patch}",
                    "implementation_version": f"3.{minor}.{patch}",
                },
            )
            for patch in patches
        )
        object.__setattr__(self, "interpreters", interpreters)
        object.__setattr__(self, "_ranks", ranks)

    def __str__(self) -> str:
        """Name the target the way log lines and statistics show it."""
        return f"py{self.python}/{self.platform}"

    def wheel_rank(self, wheel_tags: AbstractSet[tags.Tag]) -> int | None:
        """Rank a wheel by its tags, as pip does: lower is better.

        Returns:
            None when the wheel does not install on this target.
        """
        ranks = [self._ranks[tag] for tag in wheel_tags if tag in self._ranks]
        return min(ranks, default=None)


def _tags(
    version: tuple[int, int], interpreter: str, abi: str, platforms: list[str]
) -> Iterator[tags.Tag]:
    yield from tags.cpython_tags(version, abis=[abi], platforms=platforms)
    yield from tags.compatible_tags(version, interpreter, platforms)


def _platform(name: str) -> tuple[list[str], dict[str, str]]:
    """Return a platform's wheel tags, best first, and its marker environment."""
    written = name
    for tag_form, platform_form in _TAG_FORMS:
        if tag_form.fullmatch(name):
            name = tag_form.sub(platform_form, name)
            break
    if match := _GLIBC.fullmatch(name):
        arch = _linux_arch(match["arch"], written)
        return _manylinux(arch, int(match["minor"])), _environment(
            "posix", "linux", "Linux", arch
        )
    if match := _MUSL.fullmatch(name):
        arch = _linux_arch(match["arch"], written)
        archs = _ALSO_INSTALLS.get(arch, (arch,))
        musllinux = [
            f"musllinux_1_{minor}_{each}"
            for each in archs
            for minor in range(int(match["minor"]), -1, -1)
        ]
        return [*(f"linux_{each}" for each in archs), *musllinux], _environment(
            "posix", "linux", "Linux", arch
        )
    if match := _MACOS.fullmatch(name):
        version = (int(match["major"]), int(match["minor"] or 0))
        arch = match["arch"]
        return list(tags.mac_platforms(version, arch)), _environment(
            "posix", "darwin", "Darwin", arch
        )
    if match := _WINDOWS.fullmatch(name):
        tag, machine = _WINDOWS_ARCH[match["arch"]]
        return [tag], _environment("nt", "win32", "Windows", machine)
    msg = (
        f"unknown platform {written!r}; use for example linux-x86_64-glibc2.28, "
        "linux-aarch64-musl1.2, windows-amd64 or macos-14-arm64"
    )
    raise TargetError(msg)


def _linux_arch(arch: str, written: str) -> str:
    """Return the architecture of a Linux platform as Linux wheels write it.

    Any architecture is taken, also one that only wheels with the tag of the
    machine itself are built for, such as armv6l.

    Raises:
        TargetError: The architecture is written as another system calls it,
            or not in lower case. No Linux machine reports such a name and no
            manylinux tag is listed for it, so the target would miss wheels
            of the machine that is meant, and the requirements whose marker
            asks for the ``platform_machine`` of that machine.
    """
    lower = arch.lower()
    known = _LINUX_ARCH_ELSEWHERE.get(lower, lower)
    if known != arch:
        msg = (
            f"unknown platform {written!r}; "
            f"Linux wheels call the architecture {known}, not {arch}"
        )
        raise TargetError(msg)
    return arch


def _manylinux(arch: str, glibc_minor: int) -> list[str]:
    """List the tags of a glibc 2.x machine, as packaging orders them.

    The tag of the machine itself comes first. The manylinux tags follow on
    the architectures that manylinux is defined for. Where the wheels of a
    second architecture install as well, each list holds those of the
    machine's own first, and manylinux counts for both if it is defined for
    either.
    """
    archs = _ALSO_INSTALLS.get(arch, (arch,))
    platforms = [f"linux_{each}" for each in archs]
    if _MANYLINUX_ARCHS.isdisjoint(archs):
        return platforms
    oldest = _OLDEST_GLIBC if _X86.isdisjoint(archs) else _OLDEST_GLIBC_X86
    for each in archs:
        for minor in range(glibc_minor, oldest - 1, -1):
            platforms.append(f"manylinux_2_{minor}_{each}")
            if legacy := _LEGACY_MANYLINUX.get(minor):
                platforms.append(f"{legacy}_{each}")
    return platforms


def _environment(
    os_name: str, sys_platform: str, system: str, machine: str
) -> dict[str, str]:
    """Build the marker values that the platform decides.

    The release and version of the operating system are not known for a machine
    that is only described, so they stay empty.
    """
    return {
        "os_name": os_name,
        "sys_platform": sys_platform,
        "platform_system": system,
        "platform_machine": machine,
        "platform_release": "",
        "platform_version": "",
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
    }
