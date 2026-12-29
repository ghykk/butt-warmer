# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""A project's page in the Simple Repository API (PEP 503 HTML, PEP 691 JSON)."""

import re
import threading
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Final
from urllib.parse import unquote, urljoin, urlsplit

from mousebender import simple
from packaging.specifiers import SpecifierSet
from packaging.tags import Tag
from packaging.utils import (
    BuildTag,
    NormalizedName,
    canonicalize_name,
    parse_wheel_filename,
)
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, OnErrorOmit

ACCEPT: Final = simple.ACCEPT_SUPPORTED

_JSON: Final = "application/vnd.pypi.simple.v1+json"
# Every archive format that pip installs an sdist from.
_SDIST_EXTENSIONS: Final = (
    ".tar.gz",
    ".tgz",
    ".tar",
    ".zip",
    ".tar.bz2",
    ".tbz",
    ".tar.xz",
    ".txz",
    ".tlz",
    ".tar.lz",
    ".tar.lzma",
)
# name-version-python-abi-platform, with an optional build tag after the version.
_WHEEL_PARTS: Final = (5, 6)
_WITH_BUILD_TAG: Final = 6
# What a path is made of when urljoin has nothing to do but append it: letters,
# digits and the punctuation of file names. Where its dots and slashes stand is
# looked at separately.
_PLAIN_PATH: Final = re.compile(r"[\w.~%+!/-]+", re.ASCII)
# warnings.catch_warnings() swaps the filters of the whole process. Two threads
# that are inside it at once can leave their filter behind for good or lose it
# too early, and the catalog parses several pages at a time in threads.
_WARNING_FILTERS: Final = threading.Lock()


class IndexFormatError(ValueError):
    """A project page is not a Simple Repository API response this tool reads."""


@dataclass(frozen=True, slots=True)
class DistFile:
    """One wheel or sdist as a project page lists it.

    Attributes:
        filename: The file name, which also names the project and the version.
        url: The absolute download URL, without a fragment.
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
    """The fields of a PEP 691 file entry that are used here.

    A field that may be missing may also be null, which states as little.
    """

    model_config = ConfigDict(populate_by_name=True)

    filename: str
    url: str
    hashes: dict[str, str] | None = None
    requires_python: str | None = Field(default=None, alias="requires-python")
    size: int | None = None
    yanked: bool | str | None = None
    core_metadata: bool | dict[str, str] | None = Field(
        default=None, alias="core-metadata"
    )
    dist_info_metadata: bool | dict[str, str] | None = Field(
        default=None, alias="dist-info-metadata"
    )


class _Meta(BaseModel):
    api_version: str = Field(default="1.0", alias="api-version")


class _Page(BaseModel):
    """A PEP 691 project page, without the entries that are not valid."""

    meta: _Meta = _Meta()
    files: list[OnErrorOmit[_File]]


@lru_cache(maxsize=50_000)
def _wheel_name(filename: str) -> tuple[BuildTag, frozenset[Tag]]:
    """Return a wheel's build tag and tags; no tags for a name that is not valid."""
    try:
        _, _, build, tags = parse_wheel_filename(filename)
    except ValueError:
        # packaging's own errors for a name or version that is not valid, and
        # Python's for a number with thousands of digits.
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

    A file is left out when it is named for another project, when it is neither
    a wheel nor an sdist in an archive format that pip installs (eggs and
    Windows installers are retired), when its version or build tag cannot be
    read, or when its URL has a character that cannot be printed (httpx refuses
    to request a URL with a control character).

    An entry of a JSON page is left out as well when it has no file name or no
    URL, a field of the wrong type, or a URL that Python cannot parse; a field
    that is null counts as not stated. The links of an HTML page are read by
    mousebender, for which one link that cannot be read makes the page
    unreadable. A ``<base href>`` element is not honoured there: links are
    always resolved against ``base_url``, and no known index writes one.

    Args:
        body: The response body.
        content_type: The response's ``Content-Type`` header.
        base_url: The URL the page was fetched from, to resolve relative links.
        project: The normalized name of the project the page is for.

    Raises:
        IndexFormatError: The page is in no format this tool reads: JSON that
            cannot be read or has no list of files, HTML with a link that
            cannot be read, or a version of the API other than 1.x.
    """
    mime = content_type.partition(";")[0].strip().lower()
    try:
        if mime == _JSON:
            page = _Page.model_validate_json(body)
        else:
            with _WARNING_FILTERS, warnings.catch_warnings():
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
        href, _, fragment = entry.url.partition("#")
        try:
            url = absolute(href)
        except ValueError:
            continue  # no URL to Python, such as a host with half a bracket
        if not url.isprintable():
            continue  # httpx refuses to request it
        metadata = entry.core_metadata
        if metadata is None:
            # The name from before PEP 714 counts only without the newer one.
            metadata = entry.dist_info_metadata
        yield DistFile(
            filename=entry.filename,
            url=url,
            version=version,
            requires_python=_requires_python(entry.requires_python or ""),
            sha256=_sha256(entry.hashes, fragment),
            size=entry.size or 0,
            yanked=bool(entry.yanked),
            has_metadata=bool(metadata),
            metadata_sha256=(
                metadata.get("sha256", "") if isinstance(metadata, dict) else ""
            ),
        )


def _sha256(hashes: Mapping[str, str] | None, fragment: str) -> str:
    """Return a file's digest from its entry, or else from its URL's fragment.

    A link in HTML carries the digest as "#sha256=<digest>" (PEP 503), and a
    JSON page may write its URLs the same way.
    """
    if hashes and (digest := hashes.get("sha256")):
        return digest
    name, _, digest = fragment.partition("=")
    return digest if name.lower() == "sha256" else ""


def _version_text(filename: str, project: NormalizedName) -> str | None:
    """Return the version part of a file name, if the file is this project's.

    An sdist name is split where the part before a hyphen is the project name,
    as pip does it, because old names contain hyphens in both parts.
    """
    if filename.endswith(".whl"):
        parts = filename.split("-")
        if len(parts) not in _WHEEL_PARTS or canonicalize_name(parts[0]) != project:
            return None
        if len(parts) == _WITH_BUILD_TAG and not _wheel_name(filename)[1]:
            # A build tag starts with a number, which Python refuses to read
            # when it has thousands of digits. A name with a build tag is
            # therefore read here already, not when its tags are first needed.
            return None
        return parts[1]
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
    except ValueError:
        # packaging's InvalidVersion, or Python's error for a number with
        # thousands of digits.
        return None


@lru_cache(maxsize=4096)
def _requires_python(text: str) -> SpecifierSet | None:
    if not text:
        return None
    try:
        stated = SpecifierSet(text)
        # packaging reads the versions when they are first needed. Needing them
        # here keeps a number with thousands of digits, which Python refuses to
        # read, from raising when the file is compared or hashed later.
        hash(stated)
    except ValueError:
        return None  # pip ignores a value it cannot read as well
    return stated


def _url_joiner(base_url: str) -> Callable[[str], str]:
    """Return urljoin for thousands of links that differ only in their last part.

    Artifactory links every file as "../../packages/<hash path>/<file>" and PyPI
    as "https://files.pythonhosted.org/packages/<hash path>/<file>". The prefix
    of such a link, its leading dots or its host, is resolved once per distinct
    prefix and the path of plain names that follows is appended. Every other
    link takes the general route, so the result is urljoin's for any link.

    The returned function raises ValueError where urljoin does: for a link that
    is no URL to Python.
    """
    prefixes: dict[str, str] = {}

    def absolute(href: str) -> str:
        if href.startswith(("https://", "http://")):
            # Up to the slash that ends the host; nothing where there is none.
            cut = href.find("/", href.index("://") + 3) + 1
        else:
            cut = 0
            while href.startswith(("../", "./"), cut):
                cut = href.index("/", cut) + 1
        rest = href[cut:]
        dots = rest.startswith(".") or "/." in rest
        empty_name = rest.startswith("/") or "//" in rest
        if dots or empty_name or _PLAIN_PATH.fullmatch(rest) is None:
            return urljoin(base_url, href)  # anything unusual takes the general route
        prefix = href[:cut]
        if prefix not in prefixes:
            prefixes[prefix] = urljoin(base_url, prefix or "./")
        return prefixes[prefix] + rest

    return absolute
