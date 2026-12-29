# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Dependency resolution for one interpreter on one platform, by pip's rules.

``resolve`` answers what pip would download for a set of requirements: one
version of every project that is needed, chosen so that all requirements hold
at once, going back to older releases where the newest ones cannot be combined.
The search is resolvelib's, the library pip uses, with pip's rules for
pre-releases, yanked files, extras, ``Requires-Python`` and wheel choice.

The search runs on data in memory. Whatever it needs is first loaded by a walk
over the newest file of every requirement, which reads many pages at once and
is also the answer of last resort when no consistent set of versions exists.
"""

import asyncio
import math
import threading
from collections import Counter, deque
from collections.abc import Collection, Coroutine, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Protocol, Self, TypeVar
from weakref import WeakKeyDictionary

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import NormalizedName, canonicalize_name
from packaging.version import Version
from resolvelib import AbstractProvider, BaseReporter, ResolutionError, Resolver
from resolvelib.structs import Matches, RequirementInformation
from typing_extensions import override

from artiwarm.index import DistFile, Releases
from artiwarm.metadata import Dependencies
from artiwarm.targets import Interpreter, Target

# How many pins and unpins one search may try. Ordinary projects need one per
# package; a search that needs more than this is treated as having no answer.
MAX_ROUNDS: Final = 10_000
# pip moves a project to the front once it was part of this many conflicts.
_CONFLICT_PRIORITY_THRESHOLD: Final = 5
_ANY: Final = SpecifierSet()
_NO_EXTRAS: Final[frozenset[NormalizedName]] = frozenset()
# Stands for the interpreter itself, as in pip: a release whose own metadata
# rules the interpreter out depends on this, and nothing provides it.
_PYTHON: Final = NormalizedName("<python>")
_UPPER_BOUNDS: Final = frozenset({"<", "<=", "~="})

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Need:
    """A requirement on one project.

    Attributes:
        project: The normalized project name.
        specifier: The versions that are acceptable.
        extras: The extras that are asked of the project.
        exact: If set, the only acceptable version, whatever the specifier says.
        below: If set, an upper limit that excludes this version itself.
    """

    project: NormalizedName
    specifier: SpecifierSet = _ANY
    extras: frozenset[NormalizedName] = _NO_EXTRAS
    exact: Version | None = None
    below: Version | None = None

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
        return self.exact is not None or bool(self.specifier.prereleases)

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
class Resolution:
    """What installing a set of requirements on one interpreter downloads.

    Attributes:
        pins: One candidate per file to install, without extras: the files of
            the requirements themselves first, then outwards by dependency.
        consistent: Whether the pins are a solution. If not, no solution was
            found and the pins are the newest release for every requirement.
        unreadable: Names of files whose dependencies no source could give.
        patch_sensitive: Whether another patch release of the same Python could
            get a different answer.
    """

    pins: tuple[Candidate, ...] = ()
    consistent: bool = True
    unreadable: frozenset[str] = frozenset()
    patch_sensitive: bool = False


class Catalog(Protocol):
    """Where the resolver gets index pages and dependency metadata from."""

    async def releases(self, project: NormalizedName) -> Releases:
        """Return a project's releases; none at all if it cannot be had."""
        ...

    async def dependencies(self, candidate: Candidate) -> Dependencies | None:
        """Return what a candidate's file depends on, or None if unknown."""
        ...


class _NotLoadedError(Exception):
    """The search touched a page or a metadata record that is not in memory."""

    def __init__(self, wanted: NormalizedName | Candidate) -> None:
        super().__init__(wanted)
        self.wanted = wanted


class _Workspace:
    """What one resolution has loaded, kept for as long as it runs."""

    def __init__(self, catalog: Catalog) -> None:
        self._catalog = catalog
        self._releases: dict[NormalizedName, Releases] = {}
        self._dependencies: dict[str, Dependencies | None] = {}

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
        wanted = missing.wanted
        if isinstance(wanted, Candidate):
            found = await self._catalog.dependencies(wanted)
            self._dependencies[wanted.file.filename] = found
        else:
            self._releases[wanted] = await self._catalog.releases(wanted)


@dataclass(frozen=True, slots=True)
class _Pick:
    file: DistFile | None
    patch_sensitive: bool


@dataclass(frozen=True, slots=True)
class _Expansion:
    needs: tuple[Need, ...]
    patch_sensitive: bool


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
            interpreter: One of the target's patch releases.
            sdists: Whether a release without a fitting wheel is installed
                from its sdist. Without this it is not installable at all.
            exclude: Projects that are never followed as dependencies.
        """
        self.target = target
        self.interpreter = interpreter
        self._sdists = sdists
        self._exclude = exclude
        self._others = tuple(
            other for other in target.interpreters if other is not interpreter
        )
        self._picks: WeakKeyDictionary[Releases, dict[Version, _Pick]] = (
            WeakKeyDictionary()
        )
        self._expansions: WeakKeyDictionary[
            Dependencies, dict[frozenset[NormalizedName], _Expansion]
        ] = WeakKeyDictionary()

    def pick(self, releases: Releases, version: Version) -> _Pick:
        """Choose the file pip installs for a release: best wheel, else sdist."""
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
            (rank, file)
            for file in usable
            if file.is_wheel and (rank := self.target.wheel_rank(file.tags)) is not None
        ]
        if ranked:
            best = min(rank for rank, _ in ranked)
            wheels = [file for rank, file in ranked if rank == best]
            return _Pick(max(wheels, key=lambda file: file.build), sensitive)
        return _Pick(self.sdist(files) if self._sdists else None, sensitive)

    def sdist(self, files: Sequence[DistFile]) -> DistFile | None:
        """Choose the sdist of a release, if it has one this interpreter may use."""
        sdists = [
            file
            for file in files
            if not file.is_wheel and self.interpreter.supports(file.requires_python)
        ]
        return max(sdists, key=lambda file: file.filename.endswith(".gz"), default=None)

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
        needs = [] if python_ok else [Need(_PYTHON)]
        for requirement in dependencies.requires:
            applies = mine.applies(requirement.marker, extras)
            sensitive = sensitive or any(
                other.applies(requirement.marker, extras) != applies
                for other in self._others
            )
            if not applies or requirement.url is not None:
                continue
            need = Need.of(requirement)
            if need.project not in self._exclude:
                needs.extend(need.split())
        return _Expansion(tuple(needs), sensitive)


class _Provider(AbstractProvider[Need, Candidate, str]):
    """Tells resolvelib about Python packages, the way pip's provider does."""

    def __init__(
        self, workspace: _Workspace, selector: Selector, roots: Sequence[Need]
    ) -> None:
        self._workspace = workspace
        self._selector = selector
        self._order: dict[str, int] = {}
        for position, need in enumerate(roots):
            self._order.setdefault(need.identifier, position)
        self._conflicts: Counter[str] = Counter()
        self._promoted: set[str] = set()
        self.unreadable: set[str] = set()
        self.patch_sensitive = False

    @override
    def identify(self, requirement_or_candidate: Need | Candidate) -> str:
        return requirement_or_candidate.identifier

    @override
    def narrow_requirement_selection(
        self,
        identifiers: Iterable[str],
        resolutions: Mapping[str, Candidate],
        candidates: Mapping[str, Iterator[Candidate]],
        information: Mapping[str, Iterator[RequirementInformation[Need, Candidate]]],
        backtrack_causes: Sequence[RequirementInformation[Need, Candidate]],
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
        resolutions: Mapping[str, Candidate],
        candidates: Mapping[str, Iterator[Candidate]],
        information: Mapping[str, Iterator[RequirementInformation[Need, Candidate]]],
        backtrack_causes: Sequence[RequirementInformation[Need, Candidate]],
    ) -> tuple[bool, bool, bool, float, bool, str]:
        """Order what to pin next as pip does: the most constrained first."""
        del resolutions, candidates, backtrack_causes
        needs = [info.requirement for info in information[identifier]]
        operators = [
            (spec.operator, spec.version) for need in needs for spec in need.specifier
        ]
        upper_bounded = any(
            operator in _UPPER_BOUNDS or (operator == "==" and "*" in version)
            for operator, version in operators
        )
        return (
            identifier not in self._promoted,
            not any(need.pinned for need in needs),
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
        incompatibilities: Mapping[str, Iterator[Candidate]],
    ) -> Matches[Candidate]:
        needs = tuple(requirements[identifier])
        if needs[0].extras:
            # What is asked of the project itself also holds for its extras.
            needs += tuple(requirements.get(needs[0].project, ()))
        banned = frozenset(incompatibilities[identifier])
        return lambda: self.matches(needs, banned)

    def matches(
        self, needs: Sequence[Need], banned: Collection[Candidate] = ()
    ) -> Iterator[Candidate]:
        """Yield the releases that satisfy every requirement, best first.

        Follows pip: newest first, pre-releases only when a requirement names
        one or no final release fits (PEP 440), and yanked files only when a
        requirement pins the version and nothing else fits (PEP 592).
        """
        if needs[0].project == _PYTHON:
            return
        yanked: list[Candidate] = []
        offered = False
        for candidate in self._finals_first(needs):
            if candidate in banned:
                continue
            if candidate.file.yanked:
                yanked.append(candidate)
                continue
            offered = True
            yield candidate
        if not offered and any(need.pinned for need in needs):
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
    def is_satisfied_by(self, requirement: Need, candidate: Candidate) -> bool:
        return requirement.project != _PYTHON and requirement.admits(candidate.version)

    @override
    def get_dependencies(self, candidate: Candidate) -> Iterator[Need]:
        if candidate.extras:
            yield Need(candidate.project, exact=candidate.version)
        dependencies = self._workspace.dependencies(candidate)
        if dependencies is None:
            self.unreadable.add(candidate.file.filename)
            return
        expansion = self._selector.expand(dependencies, candidate.extras)
        self.patch_sensitive = self.patch_sensitive or expansion.patch_sensitive
        yield from expansion.needs


async def resolve(
    roots: Sequence[Need], selector: Selector, catalog: Catalog
) -> Resolution:
    """Work out what installing some requirements together downloads.

    Args:
        roots: The requirements to install into one environment.
        selector: The interpreter and platform to install on.
        catalog: Where index pages and dependency metadata come from.

    Returns:
        The consistent set of releases that pip would choose. When there is
        none, the newest release for every requirement instead, marked as not
        consistent, so that at least what can be known is cached.
    """
    roots = tuple(part for need in roots for part in need.split())
    workspace = _Workspace(catalog)
    walked = await _walk(roots, workspace, selector)
    watch = _Watch()
    try:
        while True:
            provider = _Provider(workspace, selector, roots)
            try:
                # In a thread, because a hard search takes seconds and the
                # event loop has downloads to look after.
                pins = await asyncio.to_thread(_solve, roots, provider, watch)
            except _NotLoadedError as missing:
                # The search left the path the walk took.
                await _load(missing, workspace, selector)
                continue
            if pins is None:
                return walked
            return Resolution(
                pins,
                consistent=True,
                unreadable=frozenset(provider.unreadable),
                patch_sensitive=provider.patch_sensitive or walked.patch_sensitive,
            )
    finally:
        watch.abandoned.set()


class _AbandonedError(Exception):
    """Nobody waits for the result of this search any more."""


class _Watch(BaseReporter[Need, Candidate, str]):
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
    """Run the search; None when there is no consistent set of versions."""
    try:
        result = Resolver(provider, watch).resolve(roots, max_rounds=MAX_ROUNDS)
    except ResolutionError:  # no solution, or none within MAX_ROUNDS
        return None
    # Requirements first, in the order given, then outwards by dependency.
    queue = deque(dict.fromkeys(need.identifier for need in roots))
    seen = set(queue)
    pins: dict[tuple[NormalizedName, Version], Candidate] = {}
    while queue:
        identifier = queue.popleft()
        candidate = result.mapping[identifier]
        pins.setdefault(
            (candidate.project, candidate.version),
            replace(candidate, extras=_NO_EXTRAS),
        )
        children = (child for child in result.graph.iter_children(identifier) if child)
        for child in sorted(children):
            if child not in seen:
                seen.add(child)
                queue.append(child)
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
    """Take the newest release for every requirement, level by level.

    This loads what the search is going to need, a whole level at a time, and
    its result stands in when the search finds no solution.
    """
    provider = _Provider(workspace, selector, roots)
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
        unreadable=frozenset(provider.unreadable),
        patch_sensitive=provider.patch_sensitive,
    )


async def _newest(
    need: Need, provider: _Provider, workspace: _Workspace
) -> tuple[Candidate | None, tuple[Need, ...]]:
    """Find the newest release for one requirement, and what that release needs."""
    while True:
        try:
            candidate = next(provider.matches((need,)), None)
            if candidate is None:
                return None, ()
            needs = tuple(provider.get_dependencies(candidate))
        except _NotLoadedError as missing:
            await workspace.load(missing)
        else:
            if any(found.project == _PYTHON for found in needs):
                return None, ()  # its own metadata rules this interpreter out
            return candidate, needs


async def run_all(coroutines: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """Run coroutines together; if one fails, cancel the others and raise it."""
    tasks = [asyncio.ensure_future(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _identifier(project: NormalizedName, extras: frozenset[NormalizedName]) -> str:
    return f"{project}[{','.join(sorted(extras))}]" if extras else project
