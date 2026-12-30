# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""The plan: every file that installing a tier's packages would download.

A tier names packages and targets. For each package on each target the planner
works out what ``pip install`` of that package fetches there: the package, its
dependencies and theirs, in versions that fit together, and for whatever is
installed from source also what building it needs. The requirements of a
requirements file are planned as one environment.

A target names a Python version and a platform, and a marker may ask for more:
for the patch release of that Python, or for the release of the operating
system. Every install is planned for one machine at a time, which has a value
for each, and again for every other machine that the markers it met decide
differently. The files of all of them together are the plan.
"""

import asyncio
from collections import Counter, deque
from collections.abc import AsyncGenerator, Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from typing import Final

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from artiwarm.artifactory import Artifactory
from artiwarm.catalog import Catalog, Memo, note
from artiwarm.config import Config, SdistPolicy, Tier
from artiwarm.http import Http
from artiwarm.index import DistFile
from artiwarm.metadata import DEFAULT_BUILD_REQUIRES
from artiwarm.resolve import Candidate, Need, Selector, resolve, run_all
from artiwarm.state import State
from artiwarm.targets import (
    Interpreter,
    System,
    SystemMarker,
    Target,
    TooManyTextsError,
)

# How many build environments are kept in memory, each a few pins.
MAX_BUILDS: Final = 50_000
# On how many releases of the operating system one install is planned for one
# patch release of a target's Python. Each is a resolution of its own, and what
# an index writes into its markers must not decide how many there are. pyobjc,
# which asks for the release of macOS in more ways than anything else that is
# known, takes 22.
MAX_SYSTEMS: Final = 32

NO_SOLUTION: Final = (
    "installs without a consistent set of versions (newest of each planned)"
)
NOT_INSTALLABLE: Final = "packages without any file for one of the targets"
SYSTEMS_LEFT_OUT: Final = (
    "installs whose markers may tell more releases of the operating system apart "
    "than were planned"
)


@dataclass(frozen=True, slots=True)
class Item:
    """One file to cache.

    Attributes:
        key: The file's identity, the same for every index it is listed in.
        url: Where Artifactory serves the file.
        project: The normalized project name.
        version: The release the file belongs to.
        filename: The file name.
        size: The size in bytes, or 0 when the index does not tell.
        sha256: The digest the index gives, or "".
        tier: The name of the tier that asked for the file first.
        metadata_url: Where Artifactory serves the file's metadata on its own
            (PEP 658), or "" when its index does not offer that. pip and uv
            fetch it instead of the file when they resolve, and fail if it
            cannot be had.
    """

    key: str
    url: str
    project: str
    version: str
    filename: str
    size: int
    sha256: str
    tier: str
    metadata_url: str = ""


@dataclass(frozen=True, slots=True)
class _Install:
    """Requirements that are installed into one environment together.

    Attributes:
        name: What log lines call the install.
        requirements: What is asked for.
        latest: How many releases to plan, newest first, each as an install
            of its own. More than one only makes sense for one requirement.
    """

    name: str
    requirements: tuple[Requirement, ...]
    latest: int = 1


@dataclass(frozen=True, slots=True)
class _Build:
    """What building one sdist needs on one machine.

    Attributes:
        sdist: The file name of the sdist.
        pins: One candidate per file of the build environment, without what
            the sdists among them need to be built.
        patch_sensitive: Whether another patch release of the same Python
            could get other files.
        unmet: The build requirements that got no file there: those that
            admit none of the pins. A pin of the same project in a version
            that the requirement does not admit, which another requirement
            or a dependency brought, is no file for it.
        conflict: Whether each of the build requirements has a file and
            there is still no consistent set of versions.
        system_markers: The markers that were met and ask for the release or
            the version of the operating system.
    """

    sdist: str
    pins: tuple[Candidate, ...] = ()
    patch_sensitive: bool = False
    unmet: tuple[Need, ...] = ()
    conflict: bool = False
    system_markers: frozenset[SystemMarker] = frozenset()


@dataclass(frozen=True, slots=True)
class _Planned:
    """What was planned for one machine, or for several of one patch release.

    A machine is one patch release of a target's Python on one release of its
    operating system.

    Attributes:
        pins: One candidate per file.
        patch_sensitive: Whether another patch release of the same Python
            could get other files.
        builds: The build environments that were worked out on the way.
        conflicts: How many of the releases that were planned have no
            consistent set of versions there. For several machines, the
            largest number that any one of them has.
        system_markers: The markers that were met and ask for the release or
            the version of the operating system.
        lacking: The requirements of the install on each machine that got
            nothing at all.
        systems_left_out: Whether the markers tell more systems apart than
            the install was planned on, or may do so: the limit on systems
            was reached, or a search for one more was given up.
    """

    pins: tuple[Candidate, ...] = ()
    patch_sensitive: bool = False
    builds: tuple[_Build, ...] = ()
    conflicts: int = 0
    system_markers: frozenset[SystemMarker] = frozenset()
    lacking: tuple[Need, ...] = ()
    systems_left_out: bool = False


class Planner:
    """Works out which files to cache for a tier."""

    def __init__(
        self,
        cfg: Config,
        art: Artifactory,
        state: State,
        pypi: Http | None = None,
        *,
        read_files: bool = False,
    ) -> None:
        """Set up a planner.

        Args:
            cfg: The configuration.
            art: The Artifactory repository that is being warmed.
            state: Where dependency metadata is kept between runs.
            pypi: A client for direct access to PyPI, if that is allowed. It
                is only read from, to learn what files depend on.
            read_files: Whether wheels and sdists may be read through
                Artifactory to learn their dependencies when no other source
                has them. That makes Artifactory cache them, so a command
                that must change nothing leaves this off.
        """
        self.stats: Counter[str] = Counter()
        self._exclude = cfg.exclude
        self._ahead = 2 * cfg.limits.lookups
        self._catalog = Catalog(
            cfg, art, state, pypi, read_files=read_files, stats=self.stats
        )
        # One for each machine that an install was planned on and each way
        # to treat sdists. An install adds at most MAX_SYSTEMS machines to
        # each patch release of a target, and installs whose markers compare
        # with the same texts share theirs.
        self._selectors: dict[tuple[Interpreter, bool], Selector] = {}
        self._builds: Memo[tuple[str, Selector], _Build] = Memo(MAX_BUILDS, lambda _: 1)
        # What was counted for build environments already: the kind of
        # trouble, the sdist and the target.
        self._noted: set[tuple[str, str, Target]] = set()

    async def aclose(self) -> None:
        """Stop whatever the planner still has running."""
        await self._builds.aclose()
        await self._catalog.aclose()

    async def plan(self, tier: Tier) -> AsyncGenerator[Item]:
        """Yield the files to cache for a tier, each once, in the tier's order.

        Several installs are worked on at once, ahead of the one whose files
        are being yielded.

        Raises:
            ArtifactoryError: Artifactory rejected the credentials, or serves
                no index page at all.
        """
        installs = _installs(tier)
        running: deque[asyncio.Task[list[tuple[Candidate, DistFile]]]] = deque()
        seen: set[str] = set()
        try:
            while True:
                while len(running) < self._ahead:
                    install = next(installs, None)
                    if install is None:
                        break
                    work = self._everywhere(install, tier)
                    running.append(asyncio.ensure_future(work))
                if not running:
                    return
                chosen = await running[0]
                running.popleft()
                for pin, file in chosen:
                    if file.key not in seen:
                        seen.add(file.key)
                        yield _item(pin, file, tier)
        finally:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)

    async def _everywhere(
        self, install: _Install, tier: Tier
    ) -> list[tuple[Candidate, DistFile]]:
        """Plan one install on every target of the tier."""
        per_target = await run_all(
            self._on_target(install, tier, target) for target in tier.targets
        )
        return [chosen for found in per_target for chosen in found]

    async def _on_target(
        self, install: _Install, tier: Tier, target: Target
    ) -> list[tuple[Candidate, DistFile]]:
        """Plan one install on one target, for each patch release that matters."""
        pins: list[Candidate] = []
        builds: list[_Build] = []
        conflicts: int | None = None
        lacking: list[Need] = []
        sensitive = systems_left_out = False
        for interpreter in target.interpreters:
            planned = await self._on_patch_release(install, tier, target, interpreter)
            pins += planned.pins
            builds += planned.builds
            lacking += planned.lacking
            systems_left_out = systems_left_out or planned.systems_left_out
            if conflicts is None and planned.pins:
                conflicts = planned.conflicts
            sensitive = sensitive or planned.patch_sensitive
            if not sensitive:
                break  # every patch release of this Python gets the same files
        # What cannot be had is only known once every machine was tried: a file
        # that installs on some of them only is missing for one and pinned for
        # another. So a machine that got nothing is no trouble when, for each
        # of its requirements, another one pinned a release of that project
        # that the requirement admits.
        # Whether an install fits is said once, by the newest patch release
        # that has anything of it to install: the target stands for that one,
        # and a real index keeps files from the first ones that install on
        # every later one.
        if not all(_met(need, pins) for need in lacking):
            self._note(NOT_INSTALLABLE, install.name, target)
        for _ in range(conflicts or 0):
            self._note(NO_SOLUTION, install.name, target)
        if systems_left_out:
            self._note(SYSTEMS_LEFT_OUT, install.name, target)
        self._judge_builds(builds, target)
        return [(pin, pin.file) for pin in pins]

    async def _on_patch_release(
        self, install: _Install, tier: Tier, target: Target, interpreter: Interpreter
    ) -> _Planned:
        """Plan one install on one patch release, for each system that matters.

        The first machine is the patch release as the target has it, on a
        system that tells neither its release nor its version. Each further
        one is a system on which a marker that was met so far is decided
        unlike on every machine before it: a marker of a requirement of the
        install itself, of anything that a search looked into, or of what
        building an sdist needs. That goes on until the markers tell no
        further system apart, for no more than ``MAX_SYSTEMS`` machines, and
        for as long as the next one is found with no more work than a search
        for it may take. Where it ends for one of the last two reasons, the
        install is planned on the machines so far and counted.

        An install fits on the patch release when it fits on each of these
        machines, since a real one may be any of them. So the conflicts of
        the patch release are those of the machine that has the most.

        Another patch release could get other files where it is told
        something else on one of these machines, which each resolution says
        for its own. It also could where it decides a marker on some system
        unlike all of these machines do: a requirement for the first patch
        releases from one release of the system on applies on none of the
        machines of the newest patch release.

        Args:
            install: What is installed.
            tier: The tier, which says when sdists are planned.
            target: The target.
            interpreter: The patch release, as the target has it.
        """
        pins: list[Candidate] = []
        builds: list[_Build] = []
        conflicts = 0
        lacking: list[Need] = []
        sensitive = systems_left_out = False
        markers = set(self._system_markers(install.requirements))
        others = [other for other in target.interpreters if other is not interpreter]
        machines: list[Interpreter] = []
        machine: Interpreter | None = interpreter
        while machine is not None:
            machines.append(machine)
            selector = self._selector(target, machine, tier.sdist)
            roots = self._needs(install.requirements, machine)
            planned = await self._newest_releases(install, tier, selector, roots)
            pins += planned.pins
            builds += planned.builds
            conflicts = max(conflicts, planned.conflicts)
            if not planned.pins:
                lacking += roots
            sensitive = (
                sensitive
                or planned.patch_sensitive
                or self._patch_decides(install.requirements, target, machine.system)
            )
            markers |= planned.system_markers
            try:
                system = await self._another_system(interpreter, markers, machines)
                if system is None and not sensitive:
                    for other in others:
                        told = await self._another_system(other, markers, machines)
                        sensitive = sensitive or told is not None
            except TooManyTextsError:
                # Whether the markers tell another system apart is not known.
                system, systems_left_out = None, True
            if system is not None and len(machines) == MAX_SYSTEMS:
                system, systems_left_out = None, True
            machine = None if system is None else interpreter.on(system)
        return _Planned(
            tuple(pins),
            sensitive,
            tuple(builds),
            conflicts,
            frozenset(markers),
            lacking=tuple(lacking),
            systems_left_out=systems_left_out,
        )

    async def _another_system(
        self,
        interpreter: Interpreter,
        markers: AbstractSet[SystemMarker],
        machines: Sequence[Interpreter],
    ) -> System | None:
        """Find a system on which a patch release is told more than some machines.

        That is ``Interpreter.another_system``, in a thread. One search may
        take as long as ``MAX_DECISIONS`` comparisons do, and where an install
        has nothing to resolve on a machine the next search follows at once:
        on the event loop, dozens of them would keep it from everything else
        for seconds. The thread decides markers on interpreters as the
        threads of the resolver do, and this task changes neither the markers
        nor the machines while it waits. An install that met no marker that
        asks for the system has nothing to search for and waits for no
        thread.

        Args:
            interpreter: The patch release, as the target has it.
            markers: The markers met so far that ask for the system.
            machines: The machines that the install was planned on.

        Raises:
            TooManyTextsError: The search was given up.
        """
        if not markers:
            return None
        return await asyncio.to_thread(interpreter.another_system, markers, machines)

    async def _newest_releases(
        self, install: _Install, tier: Tier, selector: Selector, roots: tuple[Need, ...]
    ) -> _Planned:
        """Plan one install on one machine, for each release that is wanted.

        Args:
            install: What is installed, and in how many of its newest releases.
            tier: The tier, which says when sdists are planned.
            selector: The interpreter and platform to install on.
            roots: The requirements of the install that apply there.
        """
        if not roots:
            return _Planned()
        pins: list[Candidate] = []
        builds: list[_Build] = []
        conflicts = 0
        sensitive = False
        markers: set[SystemMarker] = set()
        for _ in range(install.latest):
            resolution = await resolve(roots, selector, self._catalog)
            sensitive = sensitive or resolution.patch_sensitive
            markers |= resolution.system_markers
            if not resolution.pins:
                break
            if not resolution.consistent:
                conflicts += 1
            found = [*resolution.pins]
            if tier.sdist is SdistPolicy.ALWAYS:
                found += _sdists_beside_wheels(resolution.pins, selector)
            built = await self._build_requirements(found, selector)
            pins += found
            pins += built.pins
            builds += built.builds
            sensitive = sensitive or built.patch_sensitive
            markers |= built.system_markers
            # Next the release before this one, as an install of its own.
            newest = resolution.pins[0].version
            roots = tuple(replace(need, below=newest) for need in roots)
        return _Planned(
            tuple(pins), sensitive, tuple(builds), conflicts, frozenset(markers)
        )

    async def _build_requirements(
        self, pins: Sequence[Candidate], selector: Selector
    ) -> _Planned:
        """Plan what building the sdists among some pins needs.

        pip builds each sdist in an environment of its own that holds nothing
        but the build requirements, so each set is resolved by itself. What
        is installed from source there is built the same way, and so on
        outwards. Each sdist is looked at once, which is also what ends the
        search where sdists need each other to be built.

        Args:
            pins: What is going to be installed.
            selector: The interpreter and platform the builds run on.
        """
        found: list[Candidate] = []
        builds: list[_Build] = []
        seen: set[str] = set()
        level = pins
        while level:
            sdists = {
                pin.file.filename: pin
                for pin in level
                if not pin.file.is_wheel and pin.file.filename not in seen
            }
            seen.update(sdists)
            environments = await run_all(
                self._build_environment(sdist, selector) for sdist in sdists.values()
            )
            builds += environments
            level = [pin for environment in environments for pin in environment.pins]
            found += level
        sensitive = any(build.patch_sensitive for build in builds)
        markers = frozenset(
            marker for build in builds for marker in build.system_markers
        )
        return _Planned(tuple(found), sensitive, tuple(builds), system_markers=markers)

    async def _build_environment(self, sdist: Candidate, selector: Selector) -> _Build:
        """Return what building one sdist needs, worked out once per machine.

        That is the sdist's own build environment, without what the sdists
        in it need to be built. An answer that waited for theirs would wait
        for itself where sdists need each other.
        """
        return await self._builds.get(
            (sdist.file.filename, selector),
            lambda: self._resolve_build(sdist, selector),
        )

    async def _resolve_build(self, sdist: Candidate, selector: Selector) -> _Build:
        """Resolve what building one sdist needs on one machine."""
        name = sdist.file.filename
        dependencies = await self._catalog.dependencies(sdist)
        requirements = (
            DEFAULT_BUILD_REQUIRES
            if dependencies is None
            else dependencies.build_requires
        )
        machine = selector.interpreter
        sensitive = self._patch_decides(requirements, selector.target, machine.system)
        markers = self._system_markers(requirements)
        roots = self._needs(requirements, machine)
        if not roots:
            return _Build(name, patch_sensitive=sensitive, system_markers=markers)
        resolution = await resolve(roots, selector, self._catalog)
        unmet = tuple(need for need in roots if not _met(need, resolution.pins))
        return _Build(
            name,
            resolution.pins,
            sensitive or resolution.patch_sensitive,
            unmet,
            # Where a file is missing, nothing tells whether the rest fits.
            conflict=not unmet and not resolution.consistent,
            system_markers=markers | resolution.system_markers,
        )

    def _judge_builds(self, builds: Sequence[_Build], target: Target) -> None:
        """Count the sdists whose build environment a target cannot have.

        Like an install, a build environment is judged by all the machines
        together that it was planned on, because a file that installs on some
        of them only is missing for one and pinned for another, and that is
        no missing requirement. So a build requirement that got no file on
        one machine is let pass when the same sdist's build environment on
        another one has a pin of that project in a version that the
        requirement admits. No other pin lets it pass, of whichever machine:
        ``maker<2`` for the later patch releases is still missing when the
        first ones build with maker 2.0, and when another requirement of the
        later ones brings them maker 2.0. The environment is missing as well
        if each machine lacks one requirement or another. Whether the build
        requirements fit together is said by the first machine that has a
        file of each: on the newest patch release that has one, the system
        that was planned first. Either is said once per sdist and target,
        however many installs lead to the sdist.

        Args:
            builds: The build environments of one install, on every machine
                that it was planned on: those of the newest patch release
                first, and for each patch release in the order in which its
                systems were planned.
            target: The target.
        """
        pins: dict[str, list[Candidate]] = {}
        for build in builds:
            pins.setdefault(build.sdist, []).extend(build.pins)
        whole = {build.sdist for build in builds if not build.unmet}
        judged: set[str] = set()
        for build in builds:
            if build.sdist not in whole or not all(
                _met(need, pins[build.sdist]) for need in build.unmet
            ):
                self._note_build(NOT_INSTALLABLE, build.sdist, target)
            if build.pins and not build.unmet and build.sdist not in judged:
                judged.add(build.sdist)
                if build.conflict:
                    self._note_build(NO_SOLUTION, build.sdist, target)

    def _note_build(self, what: str, sdist: str, target: Target) -> None:
        if (what, sdist, target) not in self._noted:
            self._noted.add((what, sdist, target))
            self._note(what, f"what building {sdist} needs,", target)

    def _needs(
        self, requirements: Sequence[Requirement], interpreter: Interpreter
    ) -> tuple[Need, ...]:
        """Keep the requirements that apply on an interpreter and can be planned."""
        return tuple(
            Need.of(requirement)
            for requirement in self._plannable(requirements)
            if interpreter.applies(requirement.marker)
        )

    def _plannable(self, requirements: Iterable[Requirement]) -> Iterator[Requirement]:
        """Yield the requirements that name a project that may be planned."""
        for requirement in requirements:
            excluded = canonicalize_name(requirement.name) in self._exclude
            if requirement.url is None and not excluded:
                yield requirement

    def _patch_decides(
        self, requirements: Sequence[Requirement], target: Target, system: System
    ) -> bool:
        """Say whether the patch release decides which requirements apply.

        Args:
            requirements: The requirements.
            target: The target, which has the patch releases.
            system: The release of the operating system that all of them
                are taken to run on.
        """
        kept = {
            self._needs(requirements, interpreter.on(system))
            for interpreter in target.interpreters
        }
        return len(kept) > 1

    def _system_markers(
        self, requirements: Iterable[Requirement]
    ) -> frozenset[SystemMarker]:
        """Collect the markers of some requirements that ask for the system."""
        asking = (
            SystemMarker.of(requirement.marker)
            for requirement in self._plannable(requirements)
        )
        return frozenset(marker for marker in asking if marker is not None)

    def _selector(
        self, target: Target, interpreter: Interpreter, policy: SdistPolicy
    ) -> Selector:
        sdists = policy is not SdistPolicy.NEVER
        selector = self._selectors.get((interpreter, sdists))
        if selector is None:
            selector = Selector(
                target, interpreter, sdists=sdists, exclude=self._exclude
            )
            self._selectors[interpreter, sdists] = selector
        return selector

    def _note(self, what: str, name: str, target: Target) -> None:
        note(self.stats, what, f"{name} on {target}")


def _item(pin: Candidate, file: DistFile, tier: Tier) -> Item:
    return Item(
        key=file.key,
        url=file.url,
        project=pin.project,
        version=str(pin.version),
        filename=file.filename,
        size=file.size,
        sha256=file.sha256,
        tier=tier.name,
        metadata_url=f"{file.url}.metadata" if file.has_metadata else "",
    )


def _met(need: Need, pins: Sequence[Candidate]) -> bool:
    """Say whether one of some pins is a release that a requirement admits.

    That is a release of the project that the requirement names, in a
    version that it accepts. The extras that it asks for play no part.
    """
    return any(pin.project == need.project and need.admits(pin.version) for pin in pins)


def _installs(tier: Tier) -> Iterator[_Install]:
    """List what a tier installs: requirements files first, then single packages."""
    for requirement_set in tier.requirement_sets:
        yield _Install(requirement_set.name, requirement_set.requirements)
    for seed in tier.seeds:
        yield _Install(_called(seed), (seed,), tier.latest)


def _called(seed: Requirement) -> str:
    """Return what log lines call the install of one requirement.

    That is the requirement as packaging writes it. packaging cannot write
    one that limits its versions in several parts, one of them with a number
    of more digits than Python reads: to write the parts it compares them.
    Such a requirement is called by its project.
    """
    try:
        return str(seed)
    except ValueError:
        return seed.name


def _sdists_beside_wheels(
    pins: Sequence[Candidate], selector: Selector
) -> list[Candidate]:
    """Return the sdist of every release that is installed from a wheel."""
    found: list[Candidate] = []
    for pin in pins:
        if pin.file.is_wheel:
            sdist = selector.sdist(pin.release)
            if sdist is not None:
                found.append(replace(pin, file=sdist))
    return found
