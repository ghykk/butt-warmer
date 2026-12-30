# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Install targets: a Python version on a platform, and what installs there."""

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from itertools import chain
from typing import Final, Self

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
# The marker variables for the release and the version of the operating system.
_RELEASE: Final = "platform_release"
_VERSION: Final = "platform_version"
# One side of a comparison in a marker as packaging writes it: a text in the
# quotation mark that it does not hold, or a name. The four words are what
# else a marker has of letters.
_OPERAND: Final = re.compile(r""""[^"]*"|'[^']*'|[\w.]+""")
_NOT_OPERANDS: Final = frozenset({"and", "or", "in", "not"})
_DIGITS: Final = re.compile(r"[0-9]+")
# How much is decided at most to find one more system. Every comparison of
# every marker counts once on each system that is planned or tried, and once
# more for every hundred characters of the marker and of the system's texts,
# which take about as long to read as a short comparison takes to decide.
# pyobjc, which asks for the release in 22 ways, comes to about 1,500 where
# every value has to be tried. Spending all of it takes up to a fifth of a
# second: that long for "~=", and a quarter of that for most other markers.
MAX_DECISIONS: Final = 20_000
_LONG: Final = 100


class TargetError(ValueError):
    """A Python version or platform name is not understood."""


class TooManyTextsError(Exception):
    """Markers compare the system with more texts, or longer ones, than are tried.

    Finding one more system would take more decisions than one search makes.
    """


@dataclass(frozen=True, slots=True)
class System:
    """What a target leaves open about its operating system.

    A target names a platform, and not which release of the operating system
    runs on it. A marker can ask for that, so a machine has a value for each
    of the two variables that do. Both are empty on the first machine that is
    planned for a target, as on a system that tells neither.

    Attributes:
        release: The value of ``platform_release``: the release of the kernel,
            such as "23.4.0" on macOS 14.4 or "5.15.0-91-generic" on Linux.
        version: The value of ``platform_version``: a description of the
            kernel's build.
    """

    release: str = ""
    version: str = ""


_UNTOLD: Final = System()


@dataclass(frozen=True, slots=True)
class SystemMarker:
    """A marker that asks for the release or the version of the system.

    Attributes:
        text: The marker as packaging writes it. Two with the same text and
            the same extras are the same question.
        extras: The extras that the marker is decided for.
        marker: The marker.
    """

    text: str
    extras: frozenset[NormalizedName]
    marker: Marker = field(compare=False, repr=False)

    @classmethod
    def of(
        cls, marker: Marker | None, extras: frozenset[NormalizedName] = frozenset()
    ) -> Self | None:
        """Take a marker if it names the release or the version of the system.

        Whether it does is read from its text. A text in quotation marks that
        merely holds one of the two names is taken as well, which costs
        nothing: such a marker is decided alike on every system.

        Args:
            marker: The environment marker of a requirement, if it has one.
            extras: The extras that the marker is decided for.

        Returns:
            None for a marker that names neither, and for one that compares
            with a text that holds both quotation marks. packaging cannot
            write such a marker out. It is decided as it is on every machine
            that is planned, and no machine is planned because of it.
        """
        if marker is None:
            return None
        try:
            text = str(marker)
        except ValueError:
            return None
        if _RELEASE in text or _VERSION in text:
            return cls(text, extras, marker)
        return None


@dataclass(frozen=True, slots=True, eq=False)
class Interpreter:
    """One patch release of a target's Python on one release of its system.

    Environment markers and ``Requires-Python`` are decided by a complete
    version such as 3.12.4, which a target named "3.12" leaves open. Markers
    may also ask for the release and the version of the operating system,
    which no target tells. An interpreter stands for one machine, which has a
    value for each of them. Two interpreters are only equal when they are the
    same object, because the same version on another platform evaluates
    markers differently.

    Attributes:
        version: The patch release.
        system: The release and the version of the operating system. Both are
            empty for the interpreters that a target is made with.
    """

    version: Version
    _environment: Mapping[str, str] = field(repr=False)
    system: System = _UNTOLD
    # The interpreters of this patch release on this platform by their
    # system, this one among them. All of them share the one mapping.
    _twins: dict[System, "Interpreter"] = field(default_factory=dict, repr=False)
    # The version alone decides these answers, so twins share them as well.
    _supported: dict[SpecifierSet, bool] = field(default_factory=dict, repr=False)
    _prepared: dict[str, dict[str, str]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        """Stand for the system among the twins, where none does yet."""
        self._twins.setdefault(self.system, self)

    def on(self, system: System) -> "Interpreter":
        """Return the twin on another release and version of the system.

        That is the same patch release on the same platform. The twin for one
        value is the same object every time, whichever of the twins is asked,
        so that what is kept for an interpreter is found again. Every twin
        that is asked for is kept for as long as the target is, so only a
        machine that is planned should be asked for.
        """
        twin = self._twins.get(system)
        if twin is None:
            twin = self._described(system, self._twins)
        return twin

    def _described(
        self, system: System, twins: dict[System, "Interpreter"]
    ) -> "Interpreter":
        """Describe this patch release on a system, as one of the given twins."""
        environment = {
            **self._environment,
            _RELEASE: system.release,
            _VERSION: system.version,
        }
        return Interpreter(self.version, environment, system, twins, self._supported)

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
        ``platform_version`` have the values of this interpreter's system, and
        packaging alone decides a comparison with them, as pip does on a
        machine that tells these values. On the interpreters that a target is
        made with both are empty, as on a machine that tells neither. A marker
        that cannot be decided at all counts as needed: one file too many in
        the cache is the cheaper mistake.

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

    def another_system(
        self, markers: Iterable[SystemMarker], planned: Sequence["Interpreter"]
    ) -> System | None:
        """Find a system on which a marker is decided unlike on all planned ones.

        The values that are tried come from the texts that the markers compare
        the release and the version of the system with. For each variable they
        are a run of zeros, which as a version is 0 and so below every other
        release, a run of nines, which is above every version among the texts
        that has no epoch, then every such text, the text with ".1" appended,
        which as a version is just above it, the text without ".*" where it
        ends so, which is a version that it matches, and the empty text, which
        is no version at all. Both runs are one digit longer than any number
        in the texts, so that neither is one of the texts or a part of one. A
        variable that no marker names keeps the value it has here. Where
        markers name both, each value of one is first tried with the other
        one empty, so that what waits for one of them alone is found before
        the many pairs, and then every pair of values.

        A value is only tried, never trusted: what counts is how packaging
        decides every marker on it. Values on which all markers are decided
        alike are one machine. The same markers give the same answer in
        whichever order they were met.

        The values do not stand for every release that there is. Comparisons
        may hold together only on a release that is none of them: one behind
        the end of a range such as ``== "23.*"`` or ``~= "23.0"`` and before
        a later text, one between two texts that are closer together than
        ".1", the same version as a text written otherwise, one of several
        that a single text lists, as "11" in ``in "10 11"``, or one that
        holds two of the texts that markers look for in it. What only such a
        release gets is not found.

        Args:
            markers: The markers met so far that ask for the system, each with
                the extras it was decided for.
            planned: The interpreters that the install was planned on: twins
                of this one, or of another patch release on the same platform
                to learn whether this one is told more than that one was.

        Returns:
            The first value tried on which this patch release decides at least
            one marker unlike each of the planned interpreters does, or None
            if on no value it is told more than they were.

        Raises:
            TooManyTextsError: Deciding every marker on the planned
                interpreters and on the values, up to one that is told apart
                or to the last, takes more than ``MAX_DECISIONS`` comparisons,
                long texts counted for what they take. Whether another system
                is told apart is then not known. No more than that was
                decided.
        """
        asked = sorted(
            set(markers), key=lambda marker: (marker.text, sorted(marker.extras))
        )
        compared, comparisons, once = _compared(asked)
        releases = _values(compared.get(_RELEASE), self.system.release)
        versions = _values(compared.get(_VERSION), self.system.version)
        # Not as twins of this one: such a value may never be planned.
        tried = (self._described(system, {}) for system in _systems(releases, versions))
        known: set[tuple[bool, ...]] = set()
        spent = 0
        for count, machine in enumerate(chain(planned, tried)):
            system = machine.system
            spent += once + comparisons * _hundreds((system.release, system.version))
            if spent > MAX_DECISIONS:
                raise TooManyTextsError
            answers = _answers(asked, machine)
            if count < len(planned):
                known.add(answers)
            elif answers not in known:
                return system
        return None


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

    The release and the version of the operating system are empty here: a
    platform does not tell them, and an interpreter has them from its system.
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


def _compared(
    markers: Iterable[SystemMarker],
) -> tuple[dict[str, list[str]], int, int]:
    """Read what some markers compare the release and the version with.

    Returns:
        The texts that each of the two variables is compared with, in the
        order of the markers, for the variables that are named at all. Then
        how many comparisons deciding all the markers once takes, where a
        marker is decided once for each of its extras. Then what that costs:
        the comparisons, and one more for every ``_LONG`` characters of a
        marker.
    """
    texts: dict[str, list[str]] = {}
    comparisons = cost = 0
    for marker in markers:
        sides = [
            found.group()
            for found in _OPERAND.finditer(marker.text)
            if found.group() not in _NOT_OPERANDS
        ]
        # A comparison has two sides and a marker nothing else of its kind.
        pairs = list(zip(sides[::2], sides[1::2], strict=False))
        times = max(len(marker.extras), 1)
        comparisons += len(pairs) * times
        cost += (len(pairs) + len(marker.text) // _LONG) * times
        for left, right in pairs:
            for name, other in ((left, right), (right, left)):
                if name in (_RELEASE, _VERSION):
                    compared = texts.setdefault(name, [])
                    if other[0] in "\"'":
                        compared.append(other[1:-1])
    return texts, comparisons, cost


def _values(texts: Sequence[str] | None, untold: str) -> list[str]:
    """List the values to try for a variable that markers compare with some texts.

    The last of them is the one that tells nothing: the empty text, or the
    only value of a variable that no marker names.

    Args:
        texts: What the variable is compared with, or None if no marker names it.
        untold: The value that the variable keeps where no marker names it.
    """
    if texts is None:
        return [untold]
    # One digit more than any number in the texts has: such a run is none of
    # the texts and no part of one. With "0" for it, a release that is looked
    # up in "10 11" would be found there and be below 10 as well, which is
    # true of no release.
    numbers = (len(number) for text in texts for number in _DIGITS.findall(text))
    digits = max(numbers, default=0) + 1
    values = ["0" * digits, "9" * digits]
    for text in texts:
        values += [text, f"{text}.1", text.removesuffix(".*")]
    return [*(value for value in dict.fromkeys(values) if value), ""]


def _systems(releases: Sequence[str], versions: Sequence[str]) -> Iterator[System]:
    """Yield every pair of a release and a version once, the plainest first.

    The last value of each variable is the one that tells nothing. First come
    the other releases with that version, then the other versions with that
    release, and only then the pairs of which both tell something. There are
    many more of those, and what waits for one variable alone does not need
    them. The pair that tells nothing is the last.
    """
    *told_releases, untold_release = releases
    *told_versions, untold_version = versions
    for release in told_releases:
        yield System(release, untold_version)
    for version in told_versions:
        yield System(untold_release, version)
    for release in told_releases:
        for version in told_versions:
            yield System(release, version)
    yield System(untold_release, untold_version)


def _hundreds(texts: Iterable[str]) -> int:
    """Count what the length of some texts adds to each comparison with them."""
    return sum(len(text) // _LONG for text in texts)


def _answers(
    markers: Iterable[SystemMarker], interpreter: Interpreter
) -> tuple[bool, ...]:
    """Say for each marker whether its requirement is needed on an interpreter."""
    return tuple(
        interpreter.applies(marker.marker, marker.extras) for marker in markers
    )
