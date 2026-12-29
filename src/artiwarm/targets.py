# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Install targets: a Python version on a platform, and what installs there."""

import re
from collections.abc import Iterator, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Final

from packaging import tags
from packaging.markers import InvalidMarker, Marker, UndefinedEnvironmentName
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
# The architectures that manylinux and musllinux wheels are built for.
_LINUX_ARCHS: Final = (
    "x86_64",
    "i686",
    "aarch64",
    "armv7l",
    "ppc64",
    "ppc64le",
    "s390x",
    "riscv64",
    "loongarch64",
)
# What Docker, macOS and Windows call two of them.
_LINUX_ARCH_ELSEWHERE: Final = {"arm64": "aarch64", "amd64": "x86_64"}
# CPython dropped the "m" ABI flag in 3.8.
_FIRST_WITHOUT_M: Final = 8
# The first CPython that has a free-threaded build.
_FIRST_FREE_THREADED: Final = 13
# A patch number above any real one: "3.12" then stands for the newest 3.12.
_NEWEST_PATCH: Final = 99

# One comparison of a marker as packaging writes it: a name or a quoted text on
# each side of the operator, with one space between them.
_OPERAND: Final = r"""("[^"]*"|'[^']*'|\w+)"""
_COMPARISON: Final = re.compile(
    rf"{_OPERAND} (?:===|[=!~<>]=|[<>]|(?:not )?in) {_OPERAND}"
)
# The kernel release and the build of the operating system, which no
# description of a machine tells.
_ONLY_KNOWN_ON_THE_MACHINE: Final = frozenset({"platform_release", "platform_version"})
_ALWAYS_TRUE: Final = 'python_version >= "0"'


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
        any when none is asked for. A comparison of ``platform_release`` or
        ``platform_version`` cannot be decided for a machine that is only
        described, so it counts as true and the rest of the marker decides.
        A marker that cannot be decided at all counts as needed: one file too
        many in the cache is the cheaper mistake.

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
            return _decidable(marker).evaluate_prepared(environment)
        except (ValueError, UndefinedEnvironmentName):
            # A ValueError is packaging's for a comparison it does not define
            # and for a marker it cannot write or does not read back as
            # written, and Python's for a number with thousands of digits. The
            # other is for a name that only means something elsewhere, such as
            # in a lock file.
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
            it: "aarch64" and "x86_64", not "arm64" and "amd64".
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


@lru_cache(maxsize=4096)
def _decidable(marker: Marker) -> Marker:
    """Return a marker without the comparisons that no target can decide.

    Each comparison of the release or the version of the operating system is
    replaced by one that is always true. packaging does not show the parts of
    a marker, so this is done in the marker's text, which packaging writes in
    one fixed form. A marker without such a comparison is returned as it is.

    packaging writes a quoted text as it stands, and reads a backslash in one
    as the start of an escape, so what it wrote may be read back as another
    marker or as none. The rewritten marker is therefore only used when it is
    written as the text that it was read from.

    Raises:
        InvalidMarker: packaging does not read the rewritten text back as it
            was written: a quoted text in it has a backslash or a line break.
        ValueError: packaging cannot write the marker: a quoted text in it has
            both quotation marks.
    """
    written = str(marker)
    settled = _COMPARISON.sub(_settle, written)
    if settled == written:
        return marker
    decided = Marker(settled)
    if str(decided) != settled:
        msg = f"{settled!r} is read back as {str(decided)!r}"
        raise InvalidMarker(msg)
    return decided


def _settle(comparison: re.Match[str]) -> str:
    if _ONLY_KNOWN_ON_THE_MACHINE.isdisjoint(comparison.groups()):
        return comparison[0]
    return _ALWAYS_TRUE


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
        musllinux = [
            f"musllinux_1_{minor}_{arch}"
            for minor in range(int(match["minor"]), -1, -1)
        ]
        return [f"linux_{arch}", *musllinux], _environment(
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
    """Return the architecture of a Linux platform if wheels are built for it.

    Raises:
        TargetError: No Linux wheel names the architecture, so nothing but pure
            wheels would install on the target.
    """
    if arch in _LINUX_ARCHS:
        return arch
    if known := _LINUX_ARCH_ELSEWHERE.get(arch):
        hint = f"Linux wheels call the architecture {known}, not {arch}"
    else:
        hint = (
            "the architecture of a Linux platform is one of "
            f"{', '.join(_LINUX_ARCHS)}, not {arch}"
        )
    msg = f"unknown platform {written!r}; {hint}"
    raise TargetError(msg)


def _manylinux(arch: str, glibc_minor: int) -> list[str]:
    """List the manylinux tags of a glibc 2.x machine, as packaging orders them."""
    oldest = _OLDEST_GLIBC_X86 if arch in _X86 else _OLDEST_GLIBC
    platforms = [f"linux_{arch}"]
    for minor in range(glibc_minor, oldest - 1, -1):
        platforms.append(f"manylinux_2_{minor}_{arch}")
        if legacy := _LEGACY_MANYLINUX.get(minor):
            platforms.append(f"{legacy}_{arch}")
    return platforms


def _environment(
    os_name: str, sys_platform: str, system: str, machine: str
) -> dict[str, str]:
    """Build the marker values that the platform decides.

    The release and version of the operating system are not known for a machine
    that is only described, so they are left out: no marker is decided by them.
    """
    return {
        "os_name": os_name,
        "sys_platform": sys_platform,
        "platform_system": system,
        "platform_machine": machine,
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
    }
