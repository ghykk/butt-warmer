# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""A project's page in the Simple Repository API (PEP 503 HTML, PEP 691 JSON)."""

import string
import threading
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from html.parser import HTMLParser
from typing import Final
from urllib.parse import unquote, urljoin, urlsplit

import httpx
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
from typing_extensions import override

ACCEPT: Final = simple.ACCEPT_SUPPORTED

_JSON: Final = "application/vnd.pypi.simple.v1+json"
_HTML: Final = frozenset({"application/vnd.pypi.simple.v1+html", "text/html"})
# The archive formats that an sdist's dependencies are read from. pip installs
# from more. An sdist in another format is not listed: its dependencies could
# not be read, and it would stand in for one of the same release that can be.
_SDIST_EXTENSIONS: Final = (".tar.gz", ".zip")
# name-version-python-abi-platform, with an optional build tag after the version.
_WHEEL_PARTS: Final = (5, 6)
_WITH_BUILD_TAG: Final = 6
# What a path is made of when urljoin has nothing to do but append it: letters,
# digits and the punctuation of file names. Where its dots and slashes stand is
# looked at separately.
_PLAIN: Final = (string.ascii_letters + string.digits + "_.~%+!/-").encode()
# A URL longer than any index writes is looked at in full.
_LONG_URL: Final = 2000
# Any version will do to make a specifier read its own.
_SOME_VERSION: Final = Version("0")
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


class _StartTags(HTMLParser):
    """The start tags that a project page is read from, each as it is written.

    Attributes:
        found: The name and the text of every ``<a>`` and ``<meta>`` start tag.
    """

    def __init__(self) -> None:
        super().__init__()
        self.found: list[tuple[str, str]] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"a", "meta"}:
            self.found.append((tag, self.get_starttag_text() or ""))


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
    a wheel nor an sdist in an archive format that is read (``.tar.gz`` and
    ``.zip``; eggs and Windows installers are retired), when its version or
    build tag cannot be read, when its URL is none to Python (a host with half
    a bracket), when httpx refuses to request its URL (a port that is no
    number, a host that is no valid name or number, more characters than httpx
    allows), or when its URL has a character that cannot be printed (httpx
    refuses a control character as well).

    An entry of a JSON page is left out as well when it has no file name or no
    URL or a field of the wrong type; a field that is null counts as not
    stated. A link of an HTML page is left out as well when its fragment is not
    of the form name=value. A ``<base href>`` element is not honoured there:
    links are always resolved against ``base_url``, and no known index writes
    one.

    Args:
        body: The response body.
        content_type: The response's ``Content-Type`` header.
        base_url: The URL the page was fetched from, to resolve relative links.
        project: The normalized name of the project the page is for.

    Raises:
        IndexFormatError: The page is in no format this tool reads: a content
            type that pip does not take for an index page either, JSON that
            cannot be read or has no list of files, HTML with a character
            reference that Python refuses to read or with markup that an
            older Python gives up on, or a version of the API other than 1.x.
    """
    mime = content_type.partition(";")[0].strip().lower()
    # As pip, by how the name starts: a header that was sent twice is handed
    # over as "text/html, text/html".
    if not mime.startswith((_JSON, *_HTML)):
        # JSON under a plain name such as application/json would read as an
        # HTML page without a single link.
        msg = f"index page for {project} is served as {mime or 'nothing at all'}"
        raise IndexFormatError(msg)
    try:
        if mime.startswith(_JSON):
            # pip reads JSON that starts with a byte order mark, which the
            # decoded text of a response still has.
            page = _Page.model_validate_json(body.removeprefix("\ufeff"))
        else:
            page = _Page.model_validate({"files": _html_files(body, project)})
    except (ValueError, AssertionError, simple.UnsupportedAPIVersion) as error:
        # AssertionError is what html.parser of older patch releases raises
        # for markup such as "<![word", which newer ones read as a comment.
        msg = f"unreadable index page for {project}: {error}"
        raise IndexFormatError(msg) from error
    if page.meta.api_version.partition(".")[0] != "1":
        msg = f"index page for {project} has API version {page.meta.api_version}"
        raise IndexFormatError(msg)
    return _group(_dist_files(page.files, base_url, project))


def _html_files(
    body: str, project: NormalizedName
) -> list[simple.ProjectFileDetails_1_0]:
    """Read the links of an HTML page as the file entries of a JSON page.

    mousebender gives up on a page at the first link that it cannot read. Such
    a page is read once more, one start tag at a time, and the links that
    cannot be read are left out.

    Raises:
        ValueError: The page states a version of the API that is no version,
            or has a character reference that Python refuses to read.
        AssertionError: The page has markup that an older Python gives up on.
        simple.UnsupportedAPIVersion: The page states a version other than 1.x.
    """
    with _WARNING_FILTERS, warnings.catch_warnings():
        # A newer minor version only adds fields (PEP 629).
        warnings.simplefilter("ignore", simple.APIVersionWarning)
        with suppress(ValueError):
            return simple.from_project_details_html(body, project)["files"]
        tags = _StartTags()
        tags.feed(body)
        files: list[simple.ProjectFileDetails_1_0] = []
        for tag, written in tags.found:
            try:
                files += simple.from_project_details_html(written, project)["files"]
            except ValueError:
                if tag != "a":
                    raise  # the version of the API, which is stated for the page
        return files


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
            # No URL to Python, such as a host with half a bracket, or none
            # that httpx requests, such as a port that is no number.
            continue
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
            # A set of digests says that the file exists, also when it is empty.
            has_metadata=metadata is True or isinstance(metadata, dict),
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
        for specifier in stated:
            # packaging reads the version of a specifier when it is first
            # needed. Needing each of them here keeps a number with thousands
            # of digits, which Python refuses to read, from raising later.
            specifier.contains(_SOME_VERSION)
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

    The returned function raises ValueError where urljoin does, for a link that
    is no URL to Python, and where httpx would refuse to request the result.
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
        # Deleting the plain characters and looking at what is left costs a
        # third of matching a pattern, and a page has thousands of links.
        plain = rest.isascii() and not rest.encode().translate(None, _PLAIN)
        dots = rest.startswith(".") or "/." in rest
        empty_name = rest.startswith("/") or "//" in rest
        if not rest or not plain or dots or empty_name:
            # Anything unusual takes the general route.
            return _requestable(urljoin(base_url, href))
        prefix = href[:cut]
        if prefix not in prefixes:
            prefixes[prefix] = _requestable(urljoin(base_url, prefix or "./"))
        url = prefixes[prefix] + rest
        # httpx took the prefix, and plain names add nothing that it refuses
        # but their length.
        return _requestable(url) if len(url) > _LONG_URL else url

    return absolute


def _requestable(url: str) -> str:
    """Return a URL as it is, if httpx takes it into a request.

    Raises:
        ValueError: httpx refuses the URL for its length, for a character, for
            its port or for the name or the number of its host.
    """
    try:
        # A host in Punycode that is none fails when the host is read, with
        # an error that is a ValueError already.
        _ = httpx.URL(url).host
    except httpx.InvalidURL as error:
        raise ValueError(str(error)) from error
    return url
