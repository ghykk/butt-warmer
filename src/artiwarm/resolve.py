# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Dependency resolution for one interpreter on one platform, by pip's rules.

``resolve`` answers what pip would download for a set of requirements: one
version of every project that is needed, chosen so that all requirements hold
at once, going back to older releases where the newest ones cannot be combined.
The search is resolvelib's, the library pip uses, with pip's rules for
pre-releases, yanked files, extras, ``Requires-Python`` and wheel choice.

The search runs once, in a thread, on data in memory. Most of what it needs is
loaded before it starts, by a walk over the newest release of every
requirement, which reads many pages at once and is also the answer of last
resort when no consistent set of versions exists. What the search needs beyond
that is loaded while its thread waits, as pip downloads inside its search.

A project whose page could not be read takes no part: requirements on it are
left out, so that what requires it is still resolved to its newest releases.
"""

import asyncio
import concurrent.futures
import math
import threading
from collections import Counter, deque
from collections.abc import Coroutine, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar, Final, Never, Protocol, Self, TypeAlias, TypeVar
from weakref import WeakKeyDictionary

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import BuildTag, NormalizedName, canonicalize_name
from packaging.version import Version
from resolvelib import AbstractProvider, BaseReporter, ResolutionError, resolvers
from resolvelib.structs import Matches, RequirementInformation
from typing_extensions import override

from artiwarm.index import UNAVAILABLE, DistFile, Releases
from artiwarm.metadata import Dependencies
from artiwarm.targets import Interpreter, SystemMarker, Target

# How many pins and unpins one search may try. Ordinary projects need one per
# package; a search that needs more than this is treated as having no answer.
MAX_ROUNDS: Final = 10_000
# The searches have threads of their own. A search that waits for something to
# be loaded keeps its thread, and the loading needs the event loop's default
# executor itself: the catalog parses pages there, and host names are looked
# up there. On that executor, waiting searches could take every thread from
# the very loads they wait for.
_SEARCHES: Final = concurrent.futures.ThreadPoolExecutor(
    16, thread_name_prefix="artiwarm-search"
)
# pip moves a project to the front once it was part of this many conflicts.
_CONFLICT_PRIORITY_THRESHOLD: Final = 5
_ANY: Final = SpecifierSet()
_NO_EXTRAS: Final[frozenset[NormalizedName]] = frozenset()
# The project that stands for the interpreter itself, as in pip: a release
# whose own metadata states a Requires-Python requires it.
_PYTHON: Final = NormalizedName("<python>")
_UPPER_BOUNDS: Final = frozenset({"<", "<=", "~="})
# What no version satisfies: none is both older and newer than another.
_NOTHING: Final = SpecifierSet("<0,>0")
_SOME_VERSION: Final = Version("0")

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Need:
    """A requirement on one project.

    Attributes:
        project: The normalized project name.
        specifier: The versions that are acceptable. A specifier whose
            versions cannot be compared is replaced by one that no version
            satisfies: pip cannot install such a requirement either.
        extras: The extras that are asked of the project.
        exact: If set, the only acceptable version, whatever the specifier says.
        below: If set, an upper limit that excludes this version itself.
    """

    project: NormalizedName
    specifier: SpecifierSet = _ANY
    extras: frozenset[NormalizedName] = _NO_EXTRAS
    exact: Version | None = None
    below: Version | None = None

    def __post_init__(self) -> None:
        """Let a specifier whose versions cannot be compared admit no version."""
        if not _comparable(self.specifier):
            object.__setattr__(self, "specifier", _NOTHING)

    @classmethod
    def of(cls, requirement: Requirement) -> Self:
        """Take the project, versions and extras of a parsed requirement."""
        return cls(
            canonicalize_name(requirement.name),
            requirement.specifier,
            frozenset(canonicalize_name(extra) for extra in requirement.extras),
        )

    @property
    def identifier(self) -> str:
        """What the resolver groups requirements by: the project and its extras."""
        return _identifier(self.project, self.extras)

    @property
    def names_prerelease(self) -> bool:
        """Whether the requirement itself asks for a pre-release (PEP 440)."""
        if self.exact is not None:
            return True
        try:
            return bool(self.specifier.prereleases)
        except ValueError:
            # "===" with a number that Python refuses to read. Versions are
            # not compared with it, but packaging reads it to answer this,
            # and no release is written so.
            return False

    @property
    def pinned(self) -> bool:
        """Whether one exact version is asked for, which admits a yanked file."""
        return self.exact is not None or any(
            spec.operator == "==="
            or (spec.operator == "==" and not spec.version.endswith(".*"))
            for spec in self.specifier
        )

    def admits(self, version: Version) -> bool:
        """Say whether a version satisfies the requirement."""
        if self.exact is not None:
            return version == self.exact
        if self.below is not None and version >= self.below:
            return False
        return self.specifier.contains(version, prereleases=True)

    def split(self) -> tuple[Self, ...]:
        """Put the requirement on the project itself before one on its extras.

        ``name[extra]>=2`` also limits ``name``. Saying so, as pip does, lets
        the search rule versions of the project out before it looks at extras.
        """
        limited = (
            bool(self.specifier) or self.exact is not None or self.below is not None
        )
        if self.extras and limited:
            return (replace(self, extras=_NO_EXTRAS), self)
        return (self,)


@dataclass(frozen=True, slots=True)
class Candidate:
    """One release of a project, with the file that installs on the target.

    Attributes:
        project: The normalized project name.
        version: The release.
        file: The wheel that pip would pick, or the sdist when no wheel fits.
        release: Every file of the release.
        extras: The extras this candidate stands for; empty for the project
            itself. As in pip, a candidate with extras depends on the one
            without, so that both always have the same version.
    """

    project: NormalizedName
    version: Version
    file: DistFile = field(compare=False)
    release: tuple[DistFile, ...] = field(compare=False, repr=False)
    extras: frozenset[NormalizedName] = _NO_EXTRAS

    @property
    def identifier(self) -> str:
        """The identifier of the requirements this candidate can satisfy."""
        return _identifier(self.project, self.extras)


@dataclass(frozen=True, slots=True)
class _Python:
    """The interpreter, which the search pins like a release of a project.

    As in pip, it is the one candidate of a project of its own, required by
    every release whose metadata states ``Requires-Python``. An interpreter
    that a release rules out is then a conflict like any other, and counts
    when the search works out how far to go back.
    """

    version: Version
    identifier: ClassVar[str] = _PYTHON


# What the search pins. Only the releases become the pins of a resolution.
_Pinned: TypeAlias = Candidate | _Python


@dataclass(frozen=True, slots=True)
class Resolution:
    """What installing a set of requirements on one interpreter downloads.

    Attributes:
        pins: One candidate per file to install, without extras: the files of
            the requirements themselves first, then outwards by dependency.
        consistent: Whether the pins are a solution. If not, no solution was
            found and the pins are the newest release that the interpreter
            can install for every requirement.
        unreadable: Names of the pinned files whose dependencies no source
            could give.
        patch_sensitive: Whether another patch release of the same Python could
            get a different answer.
        system_markers: The markers that were met on the way and ask for the
            release or the version of the operating system. On a system that
            decides one of them differently the answer could be another.
    """

    pins: tuple[Candidate, ...] = ()
    consistent: bool = True
    unreadable: frozenset[str] = frozenset()
    patch_sensitive: bool = False
    system_markers: frozenset[SystemMarker] = frozenset()


class Catalog(Protocol):
    """Where the resolver gets index pages and dependency metadata from."""

    async def releases(self, project: NormalizedName) -> Releases:
        """Return a project's releases.

        Returns:
            No releases for a project that does not exist, and
            ``artiwarm.index.UNAVAILABLE`` for one whose page could not be
            read, which leaves the project out of the resolution.
        """
        ...

    async def dependencies(self, candidate: Candidate) -> Dependencies | None:
        """Return what a candidate's file depends on, or None if unknown."""
        ...


class _NotLoadedError(Exception):
    """A page or a metadata record was read that is not in memory yet."""

    def __init__(self, wanted: NormalizedName | Candidate) -> None:
        super().__init__(wanted)
        self.wanted = wanted


class _Workspace:
    """What one resolution has loaded, kept for as long as it runs.

    The catalog is asked once for each page and each metadata record that it
    gives: who needs what is being loaded waits for that load. A load that
    fails is not shared, so that whoever waited for it asks again.
    """

    def __init__(self, catalog: Catalog) -> None:
        self._catalog = catalog
        self._releases: dict[NormalizedName, Releases] = {}
        self._dependencies: dict[str, Dependencies | None] = {}
        self._loading: dict[str, asyncio.Event] = {}

    def releases(self, project: NormalizedName) -> Releases:
        try:
            return self._releases[project]
        except KeyError:
            raise _NotLoadedError(project) from None

    def dependencies(self, candidate: Candidate) -> Dependencies | None:
        try:
            return self._dependencies[candidate.file.filename]
        except KeyError:
            raise _NotLoadedError(candidate) from None

    async def load(self, missing: _NotLoadedError) -> None:
        """Ask the catalog for what is missing, or wait for who already does.

        Whoever waited has to look again: the other load may have failed.
        """
        wanted = missing.wanted
        # A file name is never a project name as well: it has a dot in it.
        key = wanted.file.filename if isinstance(wanted, Candidate) else wanted
        loading = self._loading.get(key)
        if loading is not None:
            await loading.wait()
            return
        loading = self._loading[key] = asyncio.Event()
        try:
            if isinstance(wanted, Candidate):
                self._dependencies[key] = await self._catalog.dependencies(wanted)
            else:
                self._releases[wanted] = await self._catalog.releases(wanted)
        finally:
            self._loading.pop(key).set()


@dataclass(frozen=True, slots=True)
class _Pick:
    file: DistFile | None
    patch_sensitive: bool


@dataclass(frozen=True, slots=True)
class _Expansion:
    """What a file requires on one interpreter, for some extras.

    Attributes:
        needs: The requirements on other projects that apply.
        python: The file's ``Requires-Python`` as a requirement on the
            interpreter, if it states one.
        patch_sensitive: Whether another patch release of the same Python
            could be told something else.
        system_markers: The markers of the file's requirements that ask for
            the release or the version of the operating system, each once.
    """

    needs: tuple[Need, ...]
    python: Need | None
    patch_sensitive: bool
    system_markers: tuple[SystemMarker, ...] = ()


class Selector:
    """What installs on one interpreter of one target.

    It picks the file of a release and the requirements of a file that apply.
    Both are remembered for as long as the page or the metadata record they
    were worked out from is in memory, because thousands of resolutions for
    the same target ask about the same popular projects.
    """

    def __init__(
        self,
        target: Target,
        interpreter: Interpreter,
        *,
        sdists: bool,
        exclude: frozenset[NormalizedName] = frozenset(),
    ) -> None:
        """Describe the installation.

        Args:
            target: The Python version and platform.
            interpreter: One of the target's patch releases, on any release
                of its system.
            sdists: Whether a release without a fitting wheel is installed
                from its sdist. Without this it is not installable at all.
            exclude: Projects that are never followed as dependencies.
        """
        self.target = target
        self.interpreter = interpreter
        self._sdists = sdists
        self._exclude = exclude
        # The other patch releases, on the same release of the system.
        twins = (other.on(interpreter.system) for other in target.interpreters)
        self._others = tuple(other for other in twins if other is not interpreter)
        self._picks: WeakKeyDictionary[Releases, dict[Version, _Pick]] = (
            WeakKeyDictionary()
        )
        self._expansions: WeakKeyDictionary[
            Dependencies, dict[frozenset[NormalizedName], _Expansion]
        ] = WeakKeyDictionary()

    def pick(self, releases: Releases, version: Version) -> _Pick:
        """Choose the file pip installs for a release: best wheel, else sdist.

        A file that was yanked is chosen only when the release has no other.
        """
        picks: dict[Version, _Pick] | None = self._picks.get(releases)
        if picks is None:
            picks = {}
            self._picks[releases] = picks
        pick = picks.get(version)
        if pick is None:
            pick = picks[version] = self._pick(releases.files[version])
        return pick

    def _pick(self, files: Sequence[DistFile]) -> _Pick:
        mine = self.interpreter
        usable = [file for file in files if mine.supports(file.requires_python)]
        sensitive = any(
            other.supports(file.requires_python) != (file in usable)
            for other in self._others
            for file in files
        )
        ranked = [
            (rank, file) for file in usable if (rank := self._rank(file)) is not None
        ]
        # pip sorts stably and takes the last of the best: the file that the
        # page lists last wins a tie.
        best = max(reversed(ranked), key=lambda entry: entry[0], default=None)
        return _Pick(None if best is None else best[1], sensitive)

    def _rank(self, file: DistFile) -> tuple[bool, float, BuildTag] | None:
        """Rank a file among those of its release as pip does: higher is better.

        A file that was not yanked comes before one that was, a wheel before
        an sdist, and a better tag before a higher build number.

        Returns:
            None when the file does not install here.
        """
        if not file.is_wheel:
            return (not file.yanked, -math.inf, ()) if self._sdists else None
        rank = self.target.wheel_rank(file.tags)
        return None if rank is None else (not file.yanked, -rank, file.build)

    def sdist(self, files: Sequence[DistFile]) -> DistFile | None:
        """Choose the sdist of a release, if it has one this interpreter may use.

        As pip does, of several the one listed last, and one that was yanked
        only when there is no other.
        """
        sdists = [
            file
            for file in files
            if not file.is_wheel and self.interpreter.supports(file.requires_python)
        ]
        return max(reversed(sdists), key=lambda file: not file.yanked, default=None)

    def expand(
        self, dependencies: Dependencies, extras: frozenset[NormalizedName]
    ) -> _Expansion:
        """List the requirements of a file that apply here, for some extras."""
        by_extras: dict[frozenset[NormalizedName], _Expansion] | None
        by_extras = self._expansions.get(dependencies)
        if by_extras is None:
            by_extras = {}
            self._expansions[dependencies] = by_extras
        expansion = by_extras.get(extras)
        if expansion is None:
            expansion = by_extras[extras] = self._expand(dependencies, extras)
        return expansion

    def _expand(
        self, dependencies: Dependencies, extras: frozenset[NormalizedName]
    ) -> _Expansion:
        mine = self.interpreter
        python_ok = mine.supports(dependencies.requires_python)
        sensitive = any(
            other.supports(dependencies.requires_python) != python_ok
            for other in self._others
        )
        needs: list[Need] = []
        asking: dict[SystemMarker, None] = {}
        for requirement in dependencies.requires:
            applies = mine.applies(requirement.marker, extras)
            sensitive = sensitive or any(
                other.applies(requirement.marker, extras) != applies
                for other in self._others
            )
            asks = SystemMarker.of(requirement.marker, extras)
            if asks is not None:
                asking[asks] = None
            if not applies or requirement.url is not None:
                continue
            need = Need.of(requirement)
            if need.project not in self._exclude:
                needs.extend(need.split())
        # Like pip, no requirement for a Requires-Python that says nothing. One
        # that cannot be read limits nothing either, as on an index page.
        stated = dependencies.requires_python
        python = Need(_PYTHON, stated) if stated and _comparable(stated) else None
        return _Expansion(tuple(needs), python, sensitive, tuple(asking))


class _Supply:
    """The workspace of a resolution, as the search reads it from its thread.

    What is not in memory is loaded on the event loop while the thread waits,
    and the search then goes on where it was.

    The thread and the event loop share the workspace and the selector, and
    that is safe. Only the event loop asks the catalog and writes to the
    workspace, and once the search has started it does so only when the
    thread asks, which then reads nothing until the load has ended. The
    selector's memos are filled from both sides, and by the searches of other
    resolutions: an entry follows from its key alone and never changes, so
    that at worst two threads work the same one out.

    A search is abandoned under the lock that its thread asks under. A request
    is therefore either never made, or it is known and cancelled: whenever the
    resolution ends, no thread is left waiting for the event loop.
    """

    def __init__(
        self, workspace: _Workspace, selector: Selector, abandoned: threading.Event
    ) -> None:
        self._workspace = workspace
        self._selector = selector
        self._abandoned = abandoned
        self._loop = asyncio.get_running_loop()
        self._lock = threading.Lock()
        self._asked: concurrent.futures.Future[None] | None = None
        # The load that the event loop began last for the search.
        self._serving: asyncio.Task[None] | None = None

    def releases(self, project: NormalizedName) -> Releases:
        try:
            return self._workspace.releases(project)
        except _NotLoadedError as missing:
            self._fetch(missing)
        return self._workspace.releases(project)

    def dependencies(self, candidate: Candidate) -> Dependencies | None:
        try:
            return self._workspace.dependencies(candidate)
        except _NotLoadedError as missing:
            self._fetch(missing)
        return self._workspace.dependencies(candidate)

    def _fetch(self, missing: _NotLoadedError) -> None:
        """Have the event loop load what is missing, and wait until it has.

        What the load raises is raised here, and so ends the search.

        Raises:
            _AbandonedError: Nobody waits for the search any more.
            concurrent.futures.CancelledError: The load was cancelled, as it
                is when the search is abandoned while it waits. This ends the
                search, and a resolution that still waits for it ends as
                cancelled.
        """
        with self._lock:
            if self._abandoned.is_set():
                raise _AbandonedError
            loading = self._serve(missing)
            try:
                asked = asyncio.run_coroutine_threadsafe(loading, self._loop)
            except RuntimeError:
                # The event loop is closed: nothing will ever run the load.
                loading.close()
                raise _AbandonedError from None
            self._asked = asked
        asked.result()

    async def _serve(self, missing: _NotLoadedError) -> None:
        if self._abandoned.is_set():
            # Asked for just before the search was abandoned, and cancelled
            # since. Before Python 3.14 such a request is still started.
            return
        self._serving = asyncio.current_task()
        await _load(missing, self._workspace, self._selector)

    async def abandon(self) -> None:
        """End the search for which nobody waits any more.

        Its thread stops at its next round, or at once if it waits for a load
        or asks for one. A load that the event loop has begun is cancelled,
        and has ended when this returns. None begins after that.
        """
        with self._lock:
            self._abandoned.set()
            asked = self._asked
        if asked is not None:
            asked.cancel()
        if self._serving is not None:
            # Nobody is left to take what the load ends with, which may be
            # an error although it was cancelled. It is taken here.
            await asyncio.gather(self._serving, return_exceptions=True)


class _Provider(AbstractProvider[Need, _Pinned, str]):
    """Tells resolvelib about Python packages, the way pip's provider does."""

    def __init__(
        self,
        workspace: _Workspace | _Supply,
        selector: Selector,
        roots: Sequence[Need] = (),
    ) -> None:
        self._workspace = workspace
        self._selector = selector
        self._python = _Python(selector.interpreter.version)
        self._order: dict[str, int] = {}
        for position, need in enumerate(roots):
            # As in pip, a requirement that is split has its place under its
            # first part alone. The part with extras is ordered like any
            # dependency.
            self._order.setdefault(need.split()[0].identifier, position)
        self._conflicts: Counter[str] = Counter()
        self._promoted: set[str] = set()
        # One requirement for every identifier that was asked about: it still
        # tells the project and the extras when no requirement is left.
        self._examples: dict[str, Need] = {}
        self.patch_sensitive = False
        self.system_markers: set[SystemMarker] = set()

    @override
    def identify(self, requirement_or_candidate: Need | _Pinned) -> str:
        return requirement_or_candidate.identifier

    @override
    def narrow_requirement_selection(
        self,
        identifiers: Iterable[str],
        resolutions: Mapping[str, _Pinned],
        candidates: Mapping[str, Iterator[_Pinned]],
        information: Mapping[str, Iterator[RequirementInformation[Need, _Pinned]]],
        backtrack_causes: Sequence[RequirementInformation[Need, _Pinned]],
    ) -> Iterable[str]:
        """Work on the interpreter first, then on what just conflicted, as pip does."""
        del candidates, information
        conflicting: set[str] = set()
        for cause in backtrack_causes:
            names = [cause.requirement.identifier]
            if cause.parent is not None:
                names.append(cause.parent.identifier)
            for name in names:
                conflicting.add(name)
                if name not in resolutions:
                    self._conflicts[name] += 1
                    if self._conflicts[name] >= _CONFLICT_PRIORITY_THRESHOLD:
                        self._promoted.add(name)
        known = list(identifiers)
        if _PYTHON in known:
            return [_PYTHON]
        return (
            [name for name in known if name in conflicting]
            or [name for name in known if name in self._promoted]
            or known
        )

    @override
    def get_preference(
        self,
        identifier: str,
        resolutions: Mapping[str, _Pinned],
        candidates: Mapping[str, Iterator[_Pinned]],
        information: Mapping[str, Iterator[RequirementInformation[Need, _Pinned]]],
        backtrack_causes: Sequence[RequirementInformation[Need, _Pinned]],
    ) -> tuple[bool, bool, bool, bool, float, bool, str]:
        """Order what to pin next by pip's key: the most constrained first.

        After what kept conflicting comes what a release with extras requires
        of its own project, then what is pinned to one version, what has an
        upper limit, the requirements in the order given, and what is limited
        at all. Like pip, pins and limits are read off the operators alone. A
        limit below a version counts as the operator ``<``, which is how the
        same requirement is written for pip.
        """
        del resolutions, candidates, backtrack_causes
        needs = [info.requirement for info in information[identifier]]
        operators = [
            (spec.operator, spec.version) for need in needs for spec in need.specifier
        ]
        operators += [
            ("<", str(need.below)) for need in needs if need.below is not None
        ]
        pinned = any(
            operator.startswith("==") and "*" not in version
            for operator, version in operators
        )
        upper_bounded = any(
            operator in _UPPER_BOUNDS or (operator == "==" and "*" in version)
            for operator, version in operators
        )
        return (
            identifier not in self._promoted,
            all(need.exact is None for need in needs),
            not pinned,
            not upper_bounded,
            self._order.get(identifier, math.inf),
            not operators,
            identifier,
        )

    @override
    def find_matches(
        self,
        identifier: str,
        requirements: Mapping[str, Iterator[Need]],
        incompatibilities: Mapping[str, Iterator[_Pinned]],
    ) -> Matches[_Pinned]:
        needs = self._deciding(identifier, requirements)
        if not needs:
            # Left behind by a release that was given up: nothing asks for
            # this any more, nor for the project if these are its extras, and
            # pip offers nothing for it either.
            return ()
        banned = frozenset(incompatibilities[identifier])
        if identifier == _PYTHON:
            python = self._python
            admitted = python not in banned and all(
                need.admits(python.version) for need in needs
            )
            return (python,) if admitted else ()
        # Releases the search gave up are taken out last, as in pip: they
        # still count when it is decided whether a yanked release may stand in.
        return lambda: (
            candidate for candidate in self.matches(needs) if candidate not in banned
        )

    def _deciding(
        self, identifier: str, requirements: Mapping[str, Iterator[Need]]
    ) -> tuple[Need, ...]:
        """List the requirements that decide the candidates of an identifier.

        What is asked of a project itself also holds for its extras. pip goes
        by that even when a release that was given up leaves nothing that
        asks for the extras: it then offers the release that a candidate with
        extras holds the project to, with these extras, or else the releases
        of the project itself, without them.
        """
        needs = tuple(requirements[identifier])
        if needs:
            self._examples[identifier] = needs[0]
        example = self._examples[identifier]
        if not example.extras:
            return needs
        of_project = tuple(requirements.get(example.project, ()))
        if needs:
            return needs + of_project
        exact = tuple(
            replace(need, extras=example.extras)
            for need in of_project
            if need.exact is not None
        )
        return exact or of_project

    def matches(self, needs: Sequence[Need]) -> Iterator[Candidate]:
        """Yield the releases that satisfy every requirement, best first.

        Follows pip: newest first, pre-releases only when a requirement names
        one or no final release fits (PEP 440), and yanked releases only when
        a requirement pins the version and every release that fits was yanked
        (PEP 592).
        """
        yanked: list[Candidate] = []
        all_yanked = True
        for candidate in self._finals_first(needs):
            if candidate.file.yanked:
                yanked.append(candidate)
            else:
                all_yanked = False
                yield candidate
        if all_yanked and any(need.pinned for need in needs):
            yield from yanked

    def _finals_first(self, needs: Sequence[Need]) -> Iterator[Candidate]:
        """Yield final releases, and pre-releases only where PEP 440 wants them."""
        named = any(need.names_prerelease for need in needs)
        held_back: list[Candidate] = []
        finals = 0
        for candidate in self._installable(needs):
            if candidate.version.is_prerelease and not named:
                held_back.append(candidate)
            else:
                finals += 1
                yield candidate
        if not finals:
            yield from held_back

    def _installable(self, needs: Sequence[Need]) -> Iterator[Candidate]:
        """Yield every release the requirements admit that has a file to install."""
        project, extras = needs[0].project, needs[0].extras
        releases = self._workspace.releases(project)
        for version in releases.versions:
            if not all(need.admits(version) for need in needs):
                continue
            pick = self._selector.pick(releases, version)
            self.patch_sensitive = self.patch_sensitive or pick.patch_sensitive
            if pick.file is not None:
                yield Candidate(
                    project, version, pick.file, releases.files[version], extras
                )

    @override
    def is_satisfied_by(self, requirement: Need, candidate: _Pinned) -> bool:
        return requirement.admits(candidate.version)

    @override
    def get_dependencies(self, candidate: _Pinned) -> Iterator[Need]:
        """Yield what a candidate requires, in pip's order.

        A release with extras requires the same release without them first. A
        release without extras requires the interpreter first, if its metadata
        states ``Requires-Python``: one that the interpreter cannot install is
        then given up before anything is asked about what else it requires.
        """
        if isinstance(candidate, _Python):
            return
        if candidate.extras:
            yield Need(candidate.project, exact=candidate.version)
        expansion = self._expansion(candidate)
        if expansion is None:
            return
        if expansion.python is not None and not candidate.extras:
            yield expansion.python
        for need in expansion.needs:
            if self.follows(need):
                yield need

    def follows(self, need: Need) -> bool:
        """Say whether a requirement on a project takes part in the search.

        One on a project whose page could not be read does not, as if the
        project were excluded: nothing is known about its releases, and that
        is no reason to hold what requires it at an older release.
        """
        return self._workspace.releases(need.project) is not UNAVAILABLE

    def newest(self, need: Need) -> tuple[Candidate | None, tuple[Need, ...]]:
        """Find the newest release for one requirement that installs here.

        A release whose own metadata rules the interpreter out is passed over
        for the next older one, as the search would give it up.

        Returns:
            The release, if there is one, and what it requires of projects.
        """
        for candidate in self.matches((need,)):
            expansion = self._expansion(candidate)
            if expansion is None:
                return candidate, ()
            python = expansion.python
            if python is None or self.is_satisfied_by(python, self._python):
                return candidate, expansion.needs
        return None, ()

    def _expansion(self, candidate: Candidate) -> _Expansion | None:
        """Return what a candidate's file requires here, if that can be read."""
        dependencies = self._workspace.dependencies(candidate)
        if dependencies is None:
            return None
        expansion = self._selector.expand(dependencies, candidate.extras)
        self.patch_sensitive = self.patch_sensitive or expansion.patch_sensitive
        self.system_markers.update(expansion.system_markers)
        return expansion


async def resolve(
    roots: Sequence[Need], selector: Selector, catalog: Catalog
) -> Resolution:
    """Work out what installing some requirements together downloads.

    The search waits in a thread for the event loop to load what it lacks. An
    event loop that stops for good has to cancel a resolution that is under
    way first, as ``asyncio.run`` does: the thread would wait without end
    otherwise, and keep the interpreter from exiting.

    Args:
        roots: The requirements to install into one environment.
        selector: The interpreter and platform to install on.
        catalog: Where index pages and dependency metadata come from.

    Returns:
        The consistent set of releases that pip would choose. When there is
        none, the newest release that the interpreter can install for every
        requirement instead, marked as not consistent, so that at least what
        can be known is cached.
    """
    parts = tuple(part for need in roots for part in need.split())
    workspace = _Workspace(catalog)
    walked = await _walk(parts, workspace, selector)
    watch = _Watch()
    supply = _Supply(workspace, selector, watch.abandoned)
    provider = _Provider(supply, selector, roots)
    # In a thread, because a hard search takes seconds and the event loop has
    # downloads to look after. Where the search leaves the path the walk
    # took, its thread waits for the event loop to load what it lacks.
    searching = asyncio.get_running_loop().run_in_executor(
        _SEARCHES, _solve, parts, provider, watch
    )
    try:
        pins = await searching
    finally:
        await supply.abandon()
    # The search looks into releases that the walk never sees, so what it
    # noticed counts whether or not it found a solution.
    sensitive = provider.patch_sensitive or walked.patch_sensitive
    asking = walked.system_markers | provider.system_markers
    if pins is None:
        return replace(walked, patch_sensitive=sensitive, system_markers=asking)
    return Resolution(
        pins,
        consistent=True,
        unreadable=_unreadable(pins, workspace),
        patch_sensitive=sensitive,
        system_markers=asking,
    )


class _AbandonedError(Exception):
    """Nobody waits for the result of this search any more."""


class _Watch(BaseReporter[Need, _Pinned, str]):
    """Stops a search in its thread once the task that started it is gone."""

    def __init__(self) -> None:
        self.abandoned = threading.Event()

    @override
    def starting_round(self, index: int) -> None:
        if self.abandoned.is_set():
            raise _AbandonedError


def _solve(
    roots: Sequence[Need], provider: _Provider, watch: _Watch
) -> tuple[Candidate, ...] | None:
    """Run the search; None when there is no consistent set of versions.

    Args:
        roots: The requirements, each already split, in the order given.
        provider: What the search asks about releases.
        watch: What ends the search when nobody waits for it any more.
    """
    followed = [need for need in roots if provider.follows(need)]
    # As in pip, the requirements with extras are handed over last: their
    # candidates are worked out from what is asked of the project itself,
    # which has to be known by then.
    ordered = sorted(followed, key=lambda need: bool(need.extras))
    try:
        search = resolvers.Resolution(provider, watch)
        state = search.resolve(ordered, max_rounds=MAX_ROUNDS)
    except ResolutionError:  # no solution, or none within MAX_ROUNDS
        return None
    # resolvelib's own Resolver goes on from here to a result by a recursion
    # that never ends on a cycle of dependencies that a given-up release left
    # behind. Its rule is followed here without recursion: a pin counts when
    # a requirement asks for it, or a candidate that is pinned now and counts
    # itself. resolvelib knows a candidate by the object, and pip has one
    # object for a release with some extras. So equal candidates are one
    # here, and one that is pinned under two identifiers counts as the later.
    pinned_as = {
        candidate: identifier for identifier, candidate in state.mapping.items()
    }
    children: dict[str, set[str]] = {}
    for identifier, criterion in state.criteria.items():
        for parent in criterion.iter_parent():
            # A parent that is not pinned any more is passed over, as it is
            # by resolvelib, although resolvelib 1.2.1 is not seen to leave
            # one behind.
            if parent is not None and parent in pinned_as:
                children.setdefault(pinned_as[parent], set()).add(identifier)
    # Requirements first, in the order given, then outwards by dependency,
    # and what one pin requires in the order of the names.
    queue = deque(dict.fromkeys(need.identifier for need in followed))
    seen = set(queue)
    pins: dict[tuple[NormalizedName, Version], Candidate] = {}
    while queue:
        identifier = queue.popleft()
        candidate = state.mapping[identifier]
        if isinstance(candidate, Candidate):  # and not the interpreter
            pins.setdefault(
                (candidate.project, candidate.version),
                replace(candidate, extras=_NO_EXTRAS),
            )
        for child in sorted(children.get(identifier, ())):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    if len({project for project, _ in pins}) < len(pins):
        # Two releases of one project are nothing to install. The search
        # comes to that when it pinned a release for extras that nothing
        # asked for, and something asks for them later: pip then ends on an
        # internal error.
        return None
    return tuple(pins.values())


async def _load(
    missing: _NotLoadedError, workspace: _Workspace, selector: Selector
) -> None:
    """Load what the search asked for, and what that is going to need in turn."""
    await workspace.load(missing)
    wanted = missing.wanted
    if isinstance(wanted, Candidate):
        dependencies = workspace.dependencies(wanted)
        if dependencies is not None:
            needs = selector.expand(dependencies, wanted.extras).needs
            await _walk(needs, workspace, selector)


async def _walk(
    roots: Sequence[Need], workspace: _Workspace, selector: Selector
) -> Resolution:
    """Take the newest release that installs for every requirement, level by level.

    This loads what the search is going to need, a whole level at a time, and
    its result stands in when the search finds no solution.
    """
    provider = _Provider(workspace, selector)
    seen = set(roots)
    level = list(dict.fromkeys(roots))
    pins: dict[tuple[NormalizedName, Version], Candidate] = {}
    while level:
        found = await run_all(_newest(need, provider, workspace) for need in level)
        level = []
        for candidate, needs in found:
            if candidate is None:
                continue
            pins.setdefault(
                (candidate.project, candidate.version),
                replace(candidate, extras=_NO_EXTRAS),
            )
            fresh = [need for need in dict.fromkeys(needs) if need not in seen]
            seen.update(fresh)
            level.extend(fresh)
    return Resolution(
        tuple(pins.values()),
        consistent=False,
        unreadable=_unreadable(pins.values(), workspace),
        patch_sensitive=provider.patch_sensitive,
        system_markers=frozenset(provider.system_markers),
    )


async def _newest(
    need: Need, provider: _Provider, workspace: _Workspace
) -> tuple[Candidate | None, tuple[Need, ...]]:
    """Find the newest release for one requirement, loading what that takes."""
    while True:
        try:
            return provider.newest(need)
        except _NotLoadedError as missing:
            await workspace.load(missing)


def _unreadable(pins: Iterable[Candidate], workspace: _Workspace) -> frozenset[str]:
    """Name the files among some pins whose dependencies no source could give."""
    return frozenset(
        pin.file.filename for pin in pins if workspace.dependencies(pin) is None
    )


async def run_all(coroutines: Iterable[Coroutine[object, Never, T]]) -> list[T]:
    """Run coroutines together; if one fails, cancel the others and raise it."""
    tasks = [asyncio.ensure_future(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _comparable(specifier: SpecifierSet) -> bool:
    """Say whether versions can be compared with every part of a specifier.

    packaging reads the version of a part when it first needs it, and Python
    refuses to read a number with thousands of digits. Whoever uploads a
    package can write one.
    """
    try:
        for part in specifier:
            # Each part is asked by itself: of all together, the answer of
            # one can spare the others.
            part.contains(_SOME_VERSION, prereleases=True)
    except ValueError:
        return False
    return True


def _identifier(project: NormalizedName, extras: frozenset[NormalizedName]) -> str:
    return f"{project}[{','.join(sorted(extras))}]" if extras else project
