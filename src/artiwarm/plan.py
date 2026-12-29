# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""The plan: every file that installing a tier's packages would download.

A tier names packages and targets. For each package on each target the planner
works out what ``pip install`` of that package fetches there: the package, its
dependencies and theirs, in versions that fit together, and for whatever is
installed from source also what building it needs. The requirements of a
requirements file are planned as one environment.
"""

import asyncio
from collections import Counter, deque
from collections.abc import AsyncGenerator, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Final

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from artiwarm.artifactory import Artifactory
from artiwarm.catalog import Catalog, note
from artiwarm.config import Config, SdistPolicy, Tier
from artiwarm.http import Http
from artiwarm.index import DistFile
from artiwarm.metadata import DEFAULT_BUILD_REQUIRES
from artiwarm.resolve import Candidate, Need, Selector, resolve, run_all
from artiwarm.state import State
from artiwarm.targets import Interpreter, Target

NO_SOLUTION: Final = (
    "installs without a consistent set of versions (newest of each planned)"
)
NOT_INSTALLABLE: Final = "packages without any file for one of the targets"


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
        self._art = art
        self._exclude = cfg.exclude
        self._ahead = 2 * cfg.limits.lookups
        self._catalog = Catalog(
            cfg, art, state, pypi, read_files=read_files, stats=self.stats
        )
        self._selectors: dict[tuple[Interpreter, bool], Selector] = {}

    async def aclose(self) -> None:
        """Stop whatever the planner still has running."""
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
                        yield self._item(pin, file, tier)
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
        for interpreter in target.interpreters:
            preferred = interpreter is target.interpreters[0]
            selector = self._selector(target, interpreter, tier.sdist)
            roots = self._needs(install.requirements, interpreter)
            sensitive = False
            for release in range(install.latest):
                if not roots:
                    break
                resolution = await resolve(roots, selector, self._catalog)
                sensitive = sensitive or resolution.patch_sensitive
                if not resolution.pins:
                    if preferred and release == 0:
                        self._note(NOT_INSTALLABLE, install, target)
                    break
                if preferred and not resolution.consistent:
                    self._note(NO_SOLUTION, install, target)
                found = [*resolution.pins]
                if tier.sdist is SdistPolicy.ALWAYS:
                    found += _sdists_beside_wheels(resolution.pins, selector)
                pins += found
                pins += await self._build_requirements(found, selector, frozenset())
                # Next the release before this one, as an install of its own.
                newest = resolution.pins[0].version
                roots = tuple(replace(need, below=newest) for need in roots)
            if not sensitive:
                break  # every patch release of this Python gets the same files
        return [(pin, pin.file) for pin in pins]

    async def _build_requirements(
        self, pins: Sequence[Candidate], selector: Selector, building: frozenset[str]
    ) -> list[Candidate]:
        """Plan what building the sdists among some pins needs.

        pip builds each sdist in an environment of its own that holds nothing
        but the build requirements, so each set is resolved by itself.

        Args:
            pins: What is going to be installed.
            selector: The interpreter and platform the build runs on.
            building: The sdists whose build led here, which are not built again.
        """
        sdists = [
            pin
            for pin in pins
            if not pin.file.is_wheel and pin.file.filename not in building
        ]
        found = await run_all(
            self._build_environment(sdist, selector, building) for sdist in sdists
        )
        return [pin for environment in found for pin in environment]

    async def _build_environment(
        self, sdist: Candidate, selector: Selector, building: frozenset[str]
    ) -> list[Candidate]:
        dependencies = await self._catalog.dependencies(sdist)
        requirements = (
            DEFAULT_BUILD_REQUIRES
            if dependencies is None
            else dependencies.build_requires
        )
        roots = self._needs(requirements, selector.interpreter)
        if not roots:
            return []
        resolution = await resolve(roots, selector, self._catalog)
        inner = await self._build_requirements(
            resolution.pins, selector, building | {sdist.file.filename}
        )
        return [*resolution.pins, *inner]

    def _needs(
        self, requirements: Sequence[Requirement], interpreter: Interpreter
    ) -> tuple[Need, ...]:
        """Keep the requirements that apply on an interpreter and can be planned."""
        return tuple(
            Need.of(requirement)
            for requirement in requirements
            if requirement.url is None
            and canonicalize_name(requirement.name) not in self._exclude
            and interpreter.applies(requirement.marker)
        )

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

    def _note(self, what: str, install: _Install, target: Target) -> None:
        note(self.stats, what, f"{install.name} on {target}")

    def _item(self, pin: Candidate, file: DistFile, tier: Tier) -> Item:
        # A page that had to be read from PyPI links to PyPI. The file is
        # still fetched through Artifactory, where its path is the same.
        own = file.url.startswith(f"{self._art.cfg.url}/")
        return Item(
            key=file.key,
            url=file.url if own else self._art.file_url(file.key),
            project=pin.project,
            version=str(pin.version),
            filename=file.filename,
            size=file.size,
            sha256=file.sha256,
            tier=tier.name,
            metadata_url=f"{file.url}.metadata" if own and file.has_metadata else "",
        )


def _installs(tier: Tier) -> Iterator[_Install]:
    """List what a tier installs: requirements files first, then single packages."""
    for requirement_set in tier.requirement_sets:
        yield _Install(requirement_set.name, requirement_set.requirements)
    for seed in tier.seeds:
        yield _Install(str(seed), (seed,), tier.latest)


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
