# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""A project's page in the Simple Repository API (PEP 503 HTML, PEP 691 JSON)."""

import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Final
from urllib.parse import unquote, urljoin, urlsplit

from mousebender import simple
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import Tag
from packaging.utils import (
    BuildTag,
    InvalidWheelFilename,
    NormalizedName,
    canonicalize_name,
    parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field

ACCEPT: Final = simple.ACCEPT_SUPPORTED

_JSON: Final = "application/vnd.pypi.simple.v1+json"
_SDIST_EXTENSIONS: Final = (".tar.gz", ".zip")
# name-version-python-abi-platform, with an optional build tag after the version.
_WHEEL_PARTS: Final = (5, 6)


class IndexFormatError(ValueError):
    """A project page is not a Simple Repository API response this tool reads."""


@dataclass(frozen=True, slots=True)
class DistFile:
    """One wheel or sdist as a project page lists it.

    Attributes:
        filename: The file name, which also names the project and the version.
        url: The absolute download URL, without the hash fragment.
        version: The release the file belongs to.
        requires_python: The page's ``Requires-Python`` for the file, if valid.
        sha256: The file's digest, or "" when the page gives none.
        size: The size in bytes, or 0 when the page gives none.
        yanked: Whether the file was withdrawn (PEP 592).
        has_metadata: Whether the page offers ``<url>.metadata`` (PEP 658).
        metadata_sha256: The digest of that metadata file, or "".
    """

    filename: str
    url: str
    version: Version
    requires_python: SpecifierSet | None = None
    sha256: str = ""
    size: int = 0
    yanked: bool = False
    has_metadata: bool = False
    metadata_sha256: str = ""

    @property
    def is_wheel(self) -> bool:
        """Whether the file is a wheel; otherwise it is an sdist."""
        return self.filename.endswith(".whl")

    @property
    def tags(self) -> frozenset[Tag]:
        """The compatibility tags of a wheel; empty for an sdist."""
        return _wheel_name(self.filename)[1]

    @property
    def build(self) -> BuildTag:
        """The build tag of a wheel, which breaks ties between equal tags."""
        return _wheel_name(self.filename)[0]

    @property
    def key(self) -> str:
        """The file's identity, whichever index its URL came from."""
        return file_key(self.url)


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Releases:
    """The files of one project, grouped by version.

    Two pages are only equal when they are the same object, so that what is
    worked out about a page can be kept for as long as the page itself.

    Attributes:
        files: Every release that has at least one usable file.
        versions: The same versions, newest first.
        count: How many files there are in all.
    """

    files: Mapping[Version, tuple[DistFile, ...]]
    versions: tuple[Version, ...]
    count: int

    def __bool__(self) -> bool:
        """Whether the project has any file at all."""
        return bool(self.files)


EMPTY: Final = Releases({}, (), 0)
# A project whose page could not be read. That is not the same as having no
# files: what depends on such a project is not planned around its absence.
UNAVAILABLE: Final = Releases({}, (), 0)


class _File(BaseModel):
    """The fields of a PEP 691 file entry that are used here."""

    model_config = ConfigDict(populate_by_name=True)

    filename: str
    url: str
    hashes: dict[str, str] = {}
    requires_python: str | None = Field(default=None, alias="requires-python")
    size: int | None = None
    yanked: bool | str = False
    core_metadata: bool | dict[str, str] = Field(default=False, alias="core-metadata")
    dist_info_metadata: bool | dict[str, str] = Field(
        default=False, alias="dist-info-metadata"
    )


class _Meta(BaseModel):
    api_version: str = Field(default="1.0", alias="api-version")


class _Page(BaseModel):
    """A PEP 691 project page."""

    meta: _Meta = _Meta()
    files: list[_File]


@lru_cache(maxsize=50_000)
def _wheel_name(filename: str) -> tuple[BuildTag, frozenset[Tag]]:
    """Return a wheel's build tag and tags; no tags for a name that is not valid."""
    try:
        _, _, build, tags = parse_wheel_filename(filename)
    except (InvalidWheelFilename, InvalidVersion):
        return (), frozenset()
    return build, tags


def file_key(url: str) -> str:
    """Identify a file the same way whichever index or URL layout it came from.

    files.pythonhosted.org serves /packages/ab/cd/<hash>/<file>, and Artifactory
    puts one more packages/ in front. What follows is the same everywhere.
    """
    path = unquote(urlsplit(url).path)
    _, found, tail = path.rpartition("/packages/")
    return tail if found else path.lstrip("/")


def parse(
    body: str, content_type: str, base_url: str, project: NormalizedName
) -> Releases:
    """Read a project page into releases.

    Files that are named for another project, that are in a retired format or
    whose version is not valid are left out, as pip leaves them out.

    Args:
        body: The response body.
        content_type: The response's ``Content-Type`` header.
        base_url: The URL the page was fetched from, to resolve relative links.
        project: The normalized name of the project the page is for.

    Raises:
        IndexFormatError: The page is in no format this tool reads.
    """
    mime = content_type.partition(";")[0].strip().lower()
    try:
        if mime == _JSON:
            page = _Page.model_validate_json(body)
        else:
            with warnings.catch_warnings():
                # A newer minor version only adds fields (PEP 629).
                warnings.simplefilter("ignore", simple.APIVersionWarning)
                details = simple.from_project_details_html(body, project)
            page = _Page.model_validate(details)
    except (ValueError, simple.UnsupportedAPIVersion) as error:
        msg = f"unreadable index page for {project}: {error}"
        raise IndexFormatError(msg) from error
    if page.meta.api_version.partition(".")[0] != "1":
        msg = f"index page for {project} has API version {page.meta.api_version}"
        raise IndexFormatError(msg)
    return _group(_dist_files(page.files, base_url, project))


def _group(files: Iterator[DistFile]) -> Releases:
    by_version: dict[Version, list[DistFile]] = {}
    count = 0
    for file in files:
        by_version.setdefault(file.version, []).append(file)
        count += 1
    return Releases(
        {version: tuple(found) for version, found in by_version.items()},
        tuple(sorted(by_version, reverse=True)),
        count,
    )


def _dist_files(
    entries: list[_File], base_url: str, project: NormalizedName
) -> Iterator[DistFile]:
    absolute = _url_joiner(base_url)
    versions: dict[str, Version | None] = {}
    for entry in entries:
        text = _version_text(entry.filename, project)
        if text is None:
            continue
        if text not in versions:
            versions[text] = _version(text)
        version = versions[text]
        if version is None:
            continue
        metadata = entry.core_metadata or entry.dist_info_metadata
        yield DistFile(
            filename=entry.filename,
            url=absolute(entry.url),
            version=version,
            requires_python=_requires_python(entry.requires_python or ""),
            sha256=entry.hashes.get("sha256", ""),
            size=entry.size or 0,
            yanked=entry.yanked is not False,
            has_metadata=bool(metadata),
            metadata_sha256=(
                metadata.get("sha256", "") if isinstance(metadata, dict) else ""
            ),
        )


def _version_text(filename: str, project: NormalizedName) -> str | None:
    """Return the version part of a file name, if the file is this project's.

    An sdist name is split where the part before a hyphen is the project name,
    as pip does it, because old names contain hyphens in both parts.
    """
    if filename.endswith(".whl"):
        parts = filename.split("-")
        if len(parts) in _WHEEL_PARTS and canonicalize_name(parts[0]) == project:
            return parts[1]
        return None
    for extension in _SDIST_EXTENSIONS:
        if filename.endswith(extension):
            stem = filename.removesuffix(extension)
            for position, character in enumerate(stem):
                if character == "-" and canonicalize_name(stem[:position]) == project:
                    return stem[position + 1 :]
    return None


def _version(text: str) -> Version | None:
    try:
        return Version(text)
    except InvalidVersion:
        return None


@lru_cache(maxsize=4096)
def _requires_python(text: str) -> SpecifierSet | None:
    if not text:
        return None
    try:
        return SpecifierSet(text)
    except InvalidSpecifier:
        return None  # pip ignores a value it cannot read as well


def _url_joiner(base_url: str) -> Callable[[str], str]:
    """Return urljoin for thousands of links that differ only in their last part.

    Artifactory links every file as "../../packages/<hash path>/<file>". The
    leading dots are resolved once per distinct prefix and the rest appended.
    """
    prefixes: dict[str, str] = {}

    def absolute(href: str) -> str:
        if href.startswith(("https://", "http://")):
            return href
        cut = 0
        while href.startswith(("../", "./"), cut):
            cut = href.index("/", cut) + 1
        rest = href[cut:]
        unusual = not rest or rest.startswith((".", "/", "?", "#"))
        if unusual or "/." in rest or ":" in rest.partition("/")[0]:
            return urljoin(base_url, href)  # anything unusual takes the general route
        prefix = href[:cut]
        if prefix not in prefixes:
            prefixes[prefix] = urljoin(base_url, prefix or "./")
        return prefixes[prefix] + rest

    return absolute
