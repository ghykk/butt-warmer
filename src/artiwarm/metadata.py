# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""What one distribution file depends on, and where that can be read.

For a wheel the answer is in its METADATA file. It is looked for in the state
file, then as the separate ``.metadata`` file of PEP 658 on Artifactory and on
PyPI, then inside the wheel itself with Range requests. For an sdist it is in
PKG-INFO, in the requires.txt that older setuptools wrote instead, and in
pyproject.toml, all of which are read from the archive without building it.

Reading from PyPI changes nothing. Reading a wheel or sdist through Artifactory
makes Artifactory cache that file, so it only happens when the caller allows it.
"""

import hashlib
import logging
import tomllib
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Self
from urllib.parse import quote

import httpx
from packaging.markers import InvalidMarker, Marker
from packaging.metadata import parse_email
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, Field, ValidationError

from artiwarm.archive import read_tar_members, read_zip_members
from artiwarm.artifactory import Artifactory
from artiwarm.http import Http
from artiwarm.index import DistFile
from artiwarm.state import State

log = logging.getLogger(__name__)

# What pip installs to build a project that names no build requirements.
DEFAULT_BUILD_REQUIRES: Final = (Requirement("setuptools>=40.8.0"),)
# From this metadata version on, an sdist's PKG-INFO says which fields may
# still change when a wheel is built (PEP 643). Requires-Dist can be trusted
# when it is not among them.
_STATIC_METADATA: Final = Version("2.2")
_PKG_INFO: Final = "PKG-INFO"
_PYPROJECT: Final = "pyproject.toml"
_REQUIRES_TXT: Final = "requires.txt"
# Stop asking Artifactory for unadvertised .metadata files after this many
# misses without a hit, and stop asking PyPI after this many failures in a row.
_BLIND_TRIES: Final = 3
_PYPI_FAILURES: Final = 3

UNREADABLE: Final = "files whose dependencies could not be read"
READ_THROUGH_ARTIFACTORY: Final = (
    "files partly downloaded through Artifactory to read their dependencies"
)
FROM_SIBLING: Final = "sdists whose dependencies were taken from a wheel of the release"
UNSTATED: Final = "sdists that do not state their dependencies (none assumed)"
BUILD_UNKNOWN: Final = (
    "sdists whose build requirements could not be read (setuptools assumed)"
)


class _Stored(BaseModel):
    """The shape of a metadata record in the state file."""

    requires: list[str] = []
    requires_python: str = ""
    build_requires: list[str] = []


class _BuildSystem(BaseModel):
    requires: list[str]


class _Pyproject(BaseModel):
    """The one table of pyproject.toml that says what a build needs."""

    build_system: _BuildSystem | None = Field(default=None, alias="build-system")


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Dependencies:
    """What installing one distribution file needs.

    Compared by identity, so that what is worked out from a record can be kept
    for as long as the record itself.

    Attributes:
        requires: The ``Requires-Dist`` entries, markers and extras included.
        requires_python: The file's own ``Requires-Python``, if valid.
        build_requires: For an sdist, what building it needs first.
    """

    requires: tuple[Requirement, ...] = ()
    requires_python: SpecifierSet | None = None
    build_requires: tuple[Requirement, ...] = ()

    def to_text(self) -> str:
        """Serialize for the state file."""
        return _Stored(
            requires=[str(requirement) for requirement in self.requires],
            requires_python=str(self.requires_python or ""),
            build_requires=[str(requirement) for requirement in self.build_requires],
        ).model_dump_json(exclude_defaults=True)

    @classmethod
    def from_text(cls, text: str) -> Self | None:
        """Read a state file record; None when it is not one of this version."""
        try:
            stored = _Stored.model_validate_json(text)
        except ValidationError:
            return None
        return cls(
            _requirements(stored.requires),
            _specifier(stored.requires_python),
            _requirements(stored.build_requires),
        )


@dataclass(frozen=True, slots=True)
class _CoreMetadata:
    requires: tuple[Requirement, ...]
    requires_python: SpecifierSet | None
    static: bool


def _requirements(texts: Sequence[str]) -> tuple[Requirement, ...]:
    """Parse requirement strings, leaving out what is not a valid requirement."""
    found: list[Requirement] = []
    for text in texts:
        try:
            found.append(Requirement(text))
        except InvalidRequirement:
            log.debug("ignored invalid requirement %r", text)
    return tuple(found)


def _specifier(text: str) -> SpecifierSet | None:
    if not text:
        return None
    try:
        return SpecifierSet(text)
    except InvalidSpecifier:
        return None


def parse_core_metadata(data: bytes) -> _CoreMetadata:
    """Read the dependency fields of a METADATA or PKG-INFO file."""
    raw, _ = parse_email(data)
    dynamic = {field.lower() for field in raw.get("dynamic", [])}
    try:
        version = Version(raw.get("metadata_version", "1.0"))
    except InvalidVersion:
        version = Version("1.0")
    return _CoreMetadata(
        _requirements(raw.get("requires_dist", [])),
        _specifier(raw.get("requires_python", "")),
        static=version >= _STATIC_METADATA and "requires-dist" not in dynamic,
    )


def parse_build_requires(pyproject: bytes | None) -> tuple[Requirement, ...]:
    """Read ``[build-system] requires``, or what pip assumes without it."""
    if pyproject is None:
        return DEFAULT_BUILD_REQUIRES
    try:
        document = _Pyproject.model_validate(tomllib.loads(pyproject.decode()))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, ValidationError):
        return DEFAULT_BUILD_REQUIRES
    if document.build_system is None:
        return DEFAULT_BUILD_REQUIRES
    return _requirements(document.build_system.requires)


def parse_requires_txt(data: bytes) -> tuple[Requirement, ...]:
    """Read the requirements that setuptools wrote into an sdist's egg-info.

    Older setuptools put them there and not into PKG-INFO. A section header
    holds what a marker would say today: ``[extra]``, ``[:marker]`` or
    ``[extra:marker]``.
    """
    found: list[Requirement] = []
    section: Marker | None = None
    usable = True
    for raw in data.decode("utf-8", "replace").splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            try:
                section = _section_marker(line[1:-1])
            except InvalidMarker:
                usable = False  # leave out what the section holds
            else:
                usable = True
        elif line and not line.startswith("#") and usable:
            try:
                requirement = Requirement(line)
            except InvalidRequirement:
                continue
            if section is not None:
                own = requirement.marker
                requirement.marker = section if own is None else own & section
            found.append(requirement)
    return tuple(found)


def _section_marker(header: str) -> Marker | None:
    extra, _, condition = (part.strip() for part in header.partition(":"))
    parts = [f"({condition})"] if condition else []
    if extra:
        parts.append(f'extra == "{extra}"')
    return Marker(" and ".join(parts)) if parts else None


def _plain_names(members: Mapping[str, bytes]) -> dict[str, bytes]:
    """Name the members of an sdist by file name; the outermost of a name wins."""
    deepest_first = sorted(members, key=lambda name: name.count("/"), reverse=True)
    return {name.rpartition("/")[2]: members[name] for name in deepest_first}


def _settled(members: Mapping[str, bytes]) -> bool:
    """Whether the start of an sdist already says all that the rest could."""
    plain = _plain_names(members)
    if _PKG_INFO not in plain or _PYPROJECT not in plain:
        return False
    core = parse_core_metadata(plain[_PKG_INFO])
    return core.static or bool(core.requires) or _REQUIRES_TXT in plain


def _intact(data: bytes, sha256: str) -> bool:
    """Whether data has the digest the index gave for it, if it gave one."""
    return not sha256 or hashlib.sha256(data).hexdigest() == sha256


def _is_wheel_metadata(name: str) -> bool:
    directory, _, filename = name.partition("/")
    return filename == "METADATA" and directory.endswith(".dist-info")


def _is_sdist_member(name: str) -> bool:
    _, found, path = name.removeprefix("./").partition("/")
    at_top = path in {_PKG_INFO, _PYPROJECT}
    return bool(found) and (at_top or path.endswith(f".egg-info/{_REQUIRES_TXT}"))


class MetadataReader:
    """Reads the dependencies of distribution files, cheapest source first."""

    def __init__(  # noqa: PLR0913 -- one argument per collaborator
        self,
        art: Artifactory,
        state: State,
        pypi: Http | None,
        *,
        pypi_files_url: str,
        read_files: bool,
        stats: Counter[str],
    ) -> None:
        """Set up the sources.

        Args:
            art: The Artifactory repository that is being warmed.
            state: Where what was read is kept, because it never changes.
            pypi: A client for direct access to PyPI, if that is allowed.
            pypi_files_url: Where PyPI serves files, without a trailing slash.
            read_files: Whether wheels and sdists may be read through
                Artifactory, which makes Artifactory cache them.
            stats: Counts of what could not be read the cheap way.
        """
        self._art = art
        self._state = state
        self._pypi = pypi
        self._pypi_files_url = pypi_files_url
        self._read_files = read_files
        self._stats = stats
        self._blind_hits = 0
        self._blind_misses = 0
        self._pypi_failures = 0

    async def read(
        self, file: DistFile, siblings: Sequence[DistFile] = ()
    ) -> Dependencies | None:
        """Return what a file depends on, or None when no source could say.

        Args:
            file: The wheel or sdist.
            siblings: The other files of the same release. A wheel among them
                stands in for an sdist whose own metadata is not conclusive.
        """
        key = (
            f"sha256={file.metadata_sha256}" if file.metadata_sha256 else file.filename
        )
        text = await self._state.get_metadata(key)
        stored = None if text is None else Dependencies.from_text(text)
        if stored is not None:
            return stored
        if file.is_wheel:
            found = await self._wheel(file)
        else:
            found = await self._sdist(file, siblings)
        if found is None:
            self._stats[UNREADABLE] += 1
            log.debug("no source for the dependencies of %s", file.filename)
        else:
            await self._state.set_metadata(key, found.to_text())
        return found

    # -- wheels -----------------------------------------------------------

    async def _wheel(self, file: DistFile) -> Dependencies | None:
        data = (
            await self._metadata_file_from_artifactory(file)
            or await self._metadata_file_from_pypi(file)
            or await self._metadata_from_wheel(file)
        )
        if data is None:
            return None
        core = parse_core_metadata(data)
        return Dependencies(core.requires, core.requires_python)

    async def _metadata_file_from_artifactory(self, file: DistFile) -> bytes | None:
        if not file.url.startswith(self._art.cfg.url):
            return None  # the page came from PyPI, which is asked next
        blind = not file.has_metadata
        if blind and self._blind_misses >= _BLIND_TRIES and not self._blind_hits:
            return None
        try:
            response = await self._art.http.request(
                "GET", f"{file.url}.metadata", retries=1
            )
        except httpx.HTTPError:
            return None
        ok = response.status_code == httpx.codes.OK
        if blind:
            self._blind_hits += ok
            self._blind_misses += not ok
        intact = ok and _intact(response.content, file.metadata_sha256)
        return response.content if intact else None

    async def _metadata_file_from_pypi(self, file: DistFile) -> bytes | None:
        if (pypi := self._usable_pypi()) is None:
            return None
        try:
            response = await pypi.request(
                "GET", f"{self._pypi_url(file)}.metadata", retries=1
            )
        except httpx.HTTPError:
            self._pypi_failed()
            return None
        self._pypi_failures = 0
        ok = response.status_code == httpx.codes.OK
        intact = ok and _intact(response.content, file.metadata_sha256)
        return response.content if intact else None

    async def _metadata_from_wheel(self, file: DistFile) -> bytes | None:
        for http, url in self._file_sources(file):
            try:
                members = await read_zip_members(
                    http, url, _is_wheel_metadata, file.size
                )
            except httpx.HTTPError:
                self._note_failure(http)
                continue
            if members:
                return next(iter(members.values()))
        return None

    # -- sdists -----------------------------------------------------------

    async def _sdist(
        self, file: DistFile, siblings: Sequence[DistFile]
    ) -> Dependencies | None:
        members = await self._sdist_members(file)
        info = members.get(_PKG_INFO) if members else None
        core = None if info is None else parse_core_metadata(info)
        if core is None or not (core.static or core.requires):
            # PKG-INFO does not settle the dependencies.
            if members is not None and _REQUIRES_TXT in members:
                core = _CoreMetadata(
                    parse_requires_txt(members[_REQUIRES_TXT]),
                    None if core is None else core.requires_python,
                    static=False,
                )
            elif (sibling := await self._sibling(siblings)) is not None:
                core = sibling
            elif core is not None:
                # Only running its setup.py would tell, which is not done.
                self._stats[UNSTATED] += 1
        if core is None:
            return None
        if members is None:
            self._stats[BUILD_UNKNOWN] += 1
        pyproject = None if members is None else members.get(_PYPROJECT)
        return Dependencies(
            core.requires, core.requires_python, parse_build_requires(pyproject)
        )

    async def _sibling(self, siblings: Sequence[DistFile]) -> _CoreMetadata | None:
        """Take the dependencies from a wheel of the same release.

        A wheel for whatever platform almost always states the same as the
        sdist would, markers included.
        """
        wheel = next((other for other in siblings if other.is_wheel), None)
        found = None if wheel is None else await self.read(wheel)
        if found is None:
            return None
        self._stats[FROM_SIBLING] += 1
        return _CoreMetadata(found.requires, found.requires_python, static=True)

    async def _sdist_members(self, file: DistFile) -> Mapping[str, bytes] | None:
        """Return PKG-INFO, requires.txt and pyproject.toml of an sdist, by name."""
        for http, url in self._file_sources(file):
            try:
                if file.filename.endswith(".zip"):
                    members = await read_zip_members(
                        http, url, _is_sdist_member, file.size
                    )
                else:
                    members = await read_tar_members(
                        http, url, _is_sdist_member, _settled
                    )
            except httpx.HTTPError:
                self._note_failure(http)
                continue
            if members is not None:
                return _plain_names(members)
        return None

    # -- sources ----------------------------------------------------------

    def _file_sources(self, file: DistFile) -> Iterator[tuple[Http, str]]:
        """Yield where the file itself can be read, harmless sources first."""
        if (pypi := self._usable_pypi()) is not None:
            yield pypi, self._pypi_url(file)
        if self._read_files:
            self._stats[READ_THROUGH_ARTIFACTORY] += 1
            own = file.url.startswith(self._art.cfg.url)
            yield self._art.http, file.url if own else self._art.file_url(file.key)

    def _pypi_url(self, file: DistFile) -> str:
        return f"{self._pypi_files_url}/{quote(file.key)}"

    def _usable_pypi(self) -> Http | None:
        return self._pypi if self._pypi_failures < _PYPI_FAILURES else None

    def _note_failure(self, http: Http) -> None:
        if http is self._pypi:
            self._pypi_failed()

    def _pypi_failed(self) -> None:
        self._pypi_failures += 1
        if self._pypi_failures == _PYPI_FAILURES:
            log.warning(
                "PyPI cannot be reached from here. For the rest of this run "
                "dependencies are read through Artifactory only."
            )
