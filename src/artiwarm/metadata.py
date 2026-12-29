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

What was read is kept in the state file. What had to be assumed because a
source failed is not, so that the next run reads it again.
"""

import hashlib
import logging
import tomllib
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, Self, TypeVar
from urllib.parse import quote

import httpx
from packaging.markers import InvalidMarker, Marker
from packaging.metadata import RawMetadata, parse_email
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from artiwarm.archive import Patience, read_tar_members, read_zip_members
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
# The egg-info folder of an sdist is looked for at its top and one folder
# below, as in src.
_EGG_INFO_DEPTH: Final = 2
_EGG_INFO: Final = ".egg-info"
# The top folder of an sdist is named as the sdist is, less its ending, and no
# file has a longer name than this.
_NAME_LIMIT: Final = 255
# How often a request is sent again where no answer comes, or one with a
# status that usually passes (429, 502, 503, 504). Behind every source there
# is another, and a file that Artifactory has to fetch first is already waited
# for as long as for warming it.
_RETRIES: Final = 1
# Stop asking Artifactory for unadvertised .metadata files after this many
# misses without a hit, and stop asking PyPI after this many failures in a row.
_BLIND_TRIES: Final = 3
_PYPI_FAILURES: Final = 3

_Read = TypeVar("_Read")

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
    """The shape of a metadata record in the state file, and no other.

    A record of the first format, which named no format, could hold what its
    reader had only assumed, so none of those is believed any more.
    """

    model_config = ConfigDict(extra="forbid")

    format: Literal[2]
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
            format=2,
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


def _record(found: Dependencies) -> str | None:
    """Write what was read for the state file, if it reads back as it is.

    packaging writes a text in a marker without escaping it. A requirement
    with a backslash there is read back as another one, and one with both
    quotation marks is not written at all. Such a file is read again on the
    next run.
    """
    try:
        text = found.to_text()
        back = Dependencies.from_text(text)
        same = back is not None and back.to_text() == text
    except ValueError:
        return None
    return text if same else None


@dataclass(frozen=True, slots=True)
class _CoreMetadata:
    requires: tuple[Requirement, ...]
    requires_python: SpecifierSet | None
    static: bool


@dataclass(frozen=True, slots=True)
class _Source:
    """A server that has a file itself.

    Attributes:
        http: The client for the server.
        url: The file's address there.
        patience: How long to ask it for the file.
    """

    http: Http
    url: str
    patience: Patience


@dataclass(frozen=True, slots=True)
class _Sdist:
    """What was read of an sdist.

    Attributes:
        members: PKG-INFO, requires.txt and pyproject.toml by these names, as
            far as they were found.
        complete: Whether all that the sdist says was seen. It was not when no
            source served the sdist, or when its download was cut off.
    """

    members: Mapping[str, bytes]
    complete: bool


_UNREAD: Final = _Sdist({}, complete=False)


def _requirements(texts: Sequence[str]) -> tuple[Requirement, ...]:
    """Parse requirement strings, leaving out what is not a valid requirement."""
    found: list[Requirement] = []
    for text in texts:
        try:
            found.append(Requirement(text))
        except InvalidRequirement:
            log.debug("ignored invalid requirement %r", text)
    return tuple(found)


def _version(text: str) -> Version | None:
    """Read a version; None for a text that is not one."""
    try:
        return Version(text)
    except ValueError:
        # packaging's InvalidVersion, or Python's error for a number with
        # thousands of digits.
        return None


def _specifier(text: str) -> SpecifierSet | None:
    if not text:
        return None
    try:
        return SpecifierSet(text)
    except InvalidSpecifier:
        return None


def parse_core_metadata(data: bytes) -> _CoreMetadata:
    """Read the dependency fields of a METADATA or PKG-INFO file."""
    return _dependency_fields(parse_email(data)[0])


def _dependency_fields(raw: RawMetadata) -> _CoreMetadata:
    dynamic = {field.lower() for field in raw.get("dynamic", [])}
    version = _version(raw.get("metadata_version", "")) or Version("1.0")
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
    except (ValueError, RecursionError):
        # Not UTF-8, not TOML or not of this shape, each a ValueError of its
        # own, or more than tomllib takes: a huge number, or too deep nesting.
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


def _describes(raw: RawMetadata, wheel: DistFile) -> bool:
    """Whether core metadata is that of a wheel, going by name and version."""
    if "metadata_version" not in raw:
        return False
    project = wheel.filename.partition("-")[0]
    named = canonicalize_name(raw.get("name", "")) == canonicalize_name(project)
    return named and _version(raw.get("version", "")) == wheel.version


def _metadata_file(response: httpx.Response, wheel: DistFile) -> _CoreMetadata | None:
    """Read the answer to a request for the ``.metadata`` file of a wheel.

    Returns:
        The dependency fields, or None when the answer is not believed: it is
        not the file, it has another digest than the index gave, or it is not
        the core metadata of this wheel but, say, a page that asks to sign in.
    """
    if response.status_code != httpx.codes.OK:
        return None
    if not _intact(response.content, wheel.metadata_sha256):
        return None
    raw, _ = parse_email(response.content)
    return _dependency_fields(raw) if _describes(raw, wheel) else None


def _is_wheel_metadata(name: str) -> bool:
    directory, _, filename = name.partition("/")
    return filename == "METADATA" and directory.endswith(".dist-info")


def _is_sdist_member(name: str) -> bool:
    """Whether a member of an sdist says what the sdist depends on.

    PKG-INFO and pyproject.toml do at the top of the sdist only, and
    requires.txt does in the egg-info folder of the project, there or one
    folder below. setuptools names that folder after the project, and the top
    folder of the sdist after the project and its version. An egg-info folder
    with another name belongs to a bundled project or to test data, and so
    does nearly every deeper one. A project that keeps its own deeper, as
    grpcio does under src/python/grpcio, has its requires.txt passed over.
    """
    top, _, path = name.removeprefix("./").partition("/")
    *folders, filename = path.split("/")
    if not folders:
        return filename in {_PKG_INFO, _PYPROJECT}
    folder = folders[-1]
    return (
        filename == _REQUIRES_TXT
        and len(folders) <= _EGG_INFO_DEPTH
        and folder.endswith(_EGG_INFO)
        and _is_release_of(top, folder.removesuffix(_EGG_INFO))
    )


def _is_release_of(top: str, project: str) -> bool:
    """Whether the top folder of an sdist is named after a project and a version.

    Old names have hyphens in both parts, so the name is split wherever what
    comes before a hyphen is the project and what follows is a version. The
    time for that grows with the square of the length, so a name longer than
    a file can have is not looked at. An sdist is named as its top folder is,
    so only one that is made to be slow has such a folder.
    """
    if len(top) > _NAME_LIMIT:
        return False
    own = canonicalize_name(project)
    return any(
        character == "-"
        and canonicalize_name(top[:position]) == own
        and _version(top[position + 1 :]) is not None
        for position, character in enumerate(top)
    )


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
        self._pypi_given_up = False

    async def read(
        self, file: DistFile, siblings: Sequence[DistFile] = ()
    ) -> Dependencies | None:
        """Return what a file depends on, or None when no source could say.

        Args:
            file: The wheel or sdist. Its URL is where Artifactory serves it,
                and ``has_metadata`` says whether Artifactory offers the
                metadata file next to it.
            siblings: The other files of the same release. A wheel among them
                stands in for an sdist whose own metadata is not conclusive.
        """
        found = await self._read(file, siblings)
        if found is None:
            self._stats[UNREADABLE] += 1
            log.debug("no source for the dependencies of %s", file.filename)
        return found

    async def _read(
        self, file: DistFile, siblings: Sequence[DistFile] = ()
    ) -> Dependencies | None:
        """Look in the state and then at the sources, and keep what was read."""
        key = (
            f"sha256={file.metadata_sha256}" if file.metadata_sha256 else file.filename
        )
        text = await self._state.get_metadata(key)
        stored = None if text is None else Dependencies.from_text(text)
        if stored is not None:
            return stored
        if file.is_wheel:
            found, assumed = await self._wheel(file), False
        else:
            found, assumed = await self._sdist(file, siblings)
        record = None if found is None or assumed else _record(found)
        if record is not None:
            await self._state.set_metadata(key, record)
        return found

    # -- wheels -----------------------------------------------------------

    async def _wheel(self, file: DistFile) -> Dependencies | None:
        core = (
            await self._metadata_file_from_artifactory(file)
            or await self._metadata_file_from_pypi(file)
            or await self._metadata_from_wheel(file)
        )
        if core is None:
            return None
        return Dependencies(core.requires, core.requires_python)

    async def _metadata_file_from_artifactory(
        self, file: DistFile
    ) -> _CoreMetadata | None:
        blind = not file.has_metadata
        if blind and self._blind_misses >= _BLIND_TRIES and not self._blind_hits:
            return None
        try:
            response = await self._art.http.request(
                "GET", f"{file.url}.metadata", retries=_RETRIES
            )
        except (httpx.HTTPError, httpx.InvalidURL):
            # The transport failed, or httpx does not take the address, which
            # is not an HTTPError.
            return None
        core = _metadata_file(response, file)
        if blind:
            self._blind_hits += core is not None
            self._blind_misses += core is None
        return core

    async def _metadata_file_from_pypi(self, file: DistFile) -> _CoreMetadata | None:
        if (pypi := self._usable_pypi()) is None:
            return None
        try:
            response = await pypi.request(
                "GET", f"{self._pypi_url(file)}.metadata", retries=_RETRIES
            )
        except httpx.InvalidURL:
            # PyPI was not asked, so this says nothing about reaching it.
            return None
        except httpx.HTTPError:
            self._failed(pypi)
            return None
        self._answered(pypi)
        return _metadata_file(response, file)

    async def _metadata_from_wheel(self, file: DistFile) -> _CoreMetadata | None:
        def read(source: _Source) -> Awaitable[Mapping[str, bytes] | None]:
            return read_zip_members(
                source.http,
                source.url,
                _is_wheel_metadata,
                file.size,
                patience=source.patience,
            )

        # The first source that serves the wheel has all of it, so a wheel
        # without METADATA there is not looked for anywhere else.
        members = await self._from_first_source(file, read)
        data = next(iter(members.values()), None) if members else None
        return None if data is None else parse_core_metadata(data)

    # -- sdists -----------------------------------------------------------

    async def _sdist(
        self, file: DistFile, siblings: Sequence[DistFile]
    ) -> tuple[Dependencies | None, bool]:
        """Work out what an sdist depends on and what building it needs.

        Returns:
            The dependencies, if anything says them, and whether a part of
            them had to be assumed because a source failed.
        """
        sdist = await self._sdist_members(file)
        core, assumed = await self._sdist_requires(sdist.members, siblings)
        if core is None:
            return None, False
        pyproject = sdist.members.get(_PYPROJECT)
        if pyproject is None and not sdist.complete:
            # It may be in the part of the sdist that was not seen.
            self._stats[BUILD_UNKNOWN] += 1
        found = Dependencies(
            core.requires, core.requires_python, parse_build_requires(pyproject)
        )
        return found, assumed or not sdist.complete

    async def _sdist_requires(
        self, members: Mapping[str, bytes], siblings: Sequence[DistFile]
    ) -> tuple[_CoreMetadata | None, bool]:
        """Say what an sdist requires, from its own files or a sibling wheel.

        Returns:
            The requirements, if anything says them, and whether they are
            assumed to be none only because a sibling wheel could not be read.
        """
        info = members.get(_PKG_INFO)
        core = None if info is None else parse_core_metadata(info)
        if core is not None and (core.static or core.requires):
            return core, False
        # PKG-INFO does not settle the dependencies.
        if _REQUIRES_TXT in members:
            requires = parse_requires_txt(members[_REQUIRES_TXT])
            requires_python = None if core is None else core.requires_python
            return _CoreMetadata(requires, requires_python, static=False), False
        # A wheel for whatever platform almost always states the same as the
        # sdist would, markers included.
        wheel = next((other for other in siblings if other.is_wheel), None)
        built = None if wheel is None else await self._read(wheel)
        if built is not None:
            self._stats[FROM_SIBLING] += 1
            return _CoreMetadata(
                built.requires, built.requires_python, static=True
            ), False
        if core is not None:
            # Only running its setup.py would tell, which is not done.
            self._stats[UNSTATED] += 1
        return core, wheel is not None

    async def _sdist_members(self, file: DistFile) -> _Sdist:
        """Read PKG-INFO, requires.txt and pyproject.toml from an sdist."""

        async def read(source: _Source) -> _Sdist | None:
            if file.filename.endswith(".zip"):
                members = await read_zip_members(
                    source.http,
                    source.url,
                    _is_sdist_member,
                    file.size,
                    patience=source.patience,
                )
                if members is None:
                    return None
                return _Sdist(_plain_names(members), complete=True)
            start = await read_tar_members(
                source.http,
                source.url,
                _is_sdist_member,
                _settled,
                patience=source.patience,
            )
            if start is None:
                return None
            return _Sdist(_plain_names(start.found), complete=not start.cut_off)

        found = await self._from_first_source(file, read)
        return _UNREAD if found is None else found

    # -- sources ----------------------------------------------------------

    async def _from_first_source(
        self, file: DistFile, read: Callable[[_Source], Awaitable[_Read | None]]
    ) -> _Read | None:
        """Read a file itself from the first source that serves it.

        Args:
            file: The wheel or sdist.
            read: Reads what is wanted from one source, or returns None when
                that source does not serve the file in a way that can be read.
        """
        for source in self._file_sources(file):
            try:
                found = await read(source)
            except httpx.InvalidURL:
                # The server was not asked, so this says nothing about it.
                continue
            except httpx.HTTPError:
                self._failed(source.http)
                continue
            self._answered(source.http)
            if found is not None:
                return found
        return None

    def _file_sources(self, file: DistFile) -> Iterator[_Source]:
        """Yield where the file itself can be read, harmless sources first."""
        if (pypi := self._usable_pypi()) is not None:
            yield _Source(pypi, self._pypi_url(file), Patience(retries=_RETRIES))
        if self._read_files:
            self._stats[READ_THROUGH_ARTIFACTORY] += 1
            # Artifactory fetches all of a file before it answers a request
            # for a part of it, which can take as long as warming the file.
            patience = Patience(self._art.cfg.warm_timeout_seconds, _RETRIES)
            yield _Source(self._art.http, file.url, patience)

    def _pypi_url(self, file: DistFile) -> str:
        return f"{self._pypi_files_url}/{quote(file.key)}"

    def _usable_pypi(self) -> Http | None:
        return None if self._pypi_given_up else self._pypi

    def _answered(self, http: Http) -> None:
        if http is self._pypi:
            self._pypi_failures = 0

    def _failed(self, http: Http) -> None:
        if http is not self._pypi:
            return
        self._pypi_failures += 1
        if self._pypi_failures >= _PYPI_FAILURES and not self._pypi_given_up:
            self._pypi_given_up = True
            log.warning(
                "PyPI cannot be reached from here. For the rest of this run "
                "dependencies are read through Artifactory only."
            )
