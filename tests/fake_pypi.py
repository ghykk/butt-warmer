# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""A PyPI kept in memory, served directly and through an Artifactory.

Unlike ``tests.fake_artifactory`` it holds real wheels and sdists and answers
range requests, properly or in one of the wrong ways that real servers are
known for. It keeps no cache. ``MemoryCatalog`` is the same idea without any
HTTP, for tests of the resolver alone.
"""

import hashlib
import html
import io
import json
import tarfile
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import httpx
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import (
    NormalizedName,
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.version import Version

from artiwarm.config import (
    ArtifactoryConfig,
    Config,
    LimitsConfig,
    PypiConfig,
    RequirementSet,
    SdistPolicy,
    Tier,
)
from artiwarm.index import DistFile, Releases
from artiwarm.metadata import Dependencies
from artiwarm.resolve import Candidate
from artiwarm.targets import Target
from tests.fake_artifactory import REPO, URL

PYPI_HOST: Final = "pypi.org"
FILES_HOST: Final = "files.pythonhosted.org"
PYPI_SIMPLE: Final = f"https://{PYPI_HOST}/simple"
PYPI_FILES: Final = f"https://{FILES_HOST}/packages"
ARTIFACTORY_SIMPLE: Final = f"/artifactory/api/pypi/{REPO}/simple/"
ARTIFACTORY_FILES: Final = f"/artifactory/api/pypi/{REPO}/packages/packages/"
JSON_TYPE: Final = "application/vnd.pypi.simple.v1+json"
LINUX: Final = "linux-x86_64-glibc2.28"

Ranges = Literal[
    "honoured",  # as the standard says, and 416 for a suffix longer than the file
    "ignored",  # the whole file with 200, whatever was asked for
    "suffix-as-prefix",  # "the last n bytes" answered with the first n
    "one-byte-more",  # one byte more than Content-Range announces
    "no-content-range",  # 206 without saying which bytes
    "forbidden",  # 403 for every request for a file
]


def noise(size: int) -> bytes:
    """Return bytes that do not compress, the same on every call."""
    return hashlib.shake_256(b"noise").digest(size)


def core_metadata(  # noqa: PLR0913 -- one argument per metadata field
    name: str,
    version: str,
    *,
    requires: Sequence[str] = (),
    requires_python: str = "",
    metadata_version: str = "2.1",
    dynamic: Sequence[str] = (),
) -> bytes:
    """Write a METADATA or PKG-INFO file."""
    lines = [
        f"Metadata-Version: {metadata_version}",
        f"Name: {name}",
        f"Version: {version}",
        *(f"Dynamic: {field_name}" for field_name in dynamic),
        *(f"Requires-Dist: {requirement}" for requirement in requires),
    ]
    if requires_python:
        lines.append(f"Requires-Python: {requires_python}")
    return "\n".join(lines).encode() + b"\n"


def wheel(
    name: str,
    version: str,
    metadata: bytes,
    *,
    payload: int = 0,
    metadata_first: bool = False,
) -> bytes:
    """Build a wheel.

    Args:
        name: The distribution name, as in the file name.
        version: The version.
        metadata: The content of the METADATA file.
        payload: The size of a module that does not compress, to make the
            wheel larger than what one range request fetches.
        metadata_first: Whether METADATA is the first member instead of the
            last, which puts it far from the end of a large wheel.
    """
    members = [(f"{name}/__init__.py", noise(payload))]
    described = (f"{name}-{version}.dist-info/METADATA", metadata)
    members.insert(0 if metadata_first else len(members), described)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in members:
            archive.writestr(path, content)
    return buffer.getvalue()


def sdist(name: str, version: str, members: Mapping[str, bytes]) -> bytes:
    """Build a ``.tar.gz`` sdist from members named relative to its top folder."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path, content in members.items():
            info = tarfile.TarInfo(f"{name}-{version}/{path}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def zip_sdist(name: str, version: str, members: Mapping[str, bytes]) -> bytes:
    """Build a ``.zip`` sdist from members named relative to its top folder."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in members.items():
            archive.writestr(f"{name}-{version}/{path}", content)
    return buffer.getvalue()


def file_key(filename: str) -> str:
    """Return the path PyPI would store a file under, made up from its name."""
    digest = hashlib.blake2b(filename.encode(), digest_size=32).hexdigest()
    return f"{digest[:2]}/{digest[2:4]}/{digest[4:]}/{filename}"


# Every archive format that pip installs an sdist from, each before the one
# that its name ends with.
_SDIST_EXTENSIONS: Final = (
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tbz",
    ".tar.xz",
    ".txz",
    ".tar.lzma",
    ".tar.lz",
    ".tlz",
    ".tar",
    ".zip",
)


def _version_of(filename: str) -> tuple[NormalizedName, Version]:
    if filename.endswith(".whl"):
        name, version, _, _ = parse_wheel_filename(filename)
        return name, version
    for extension in _SDIST_EXTENSIONS:
        if filename.endswith(extension):
            # packaging reads the name of an sdist in two of the formats only.
            return parse_sdist_filename(filename.removesuffix(extension) + ".tar.gz")
    return parse_sdist_filename(filename)


@dataclass(frozen=True, slots=True)
class Hosted:
    """A file on the fake PyPI.

    Attributes:
        filename: The file name.
        content: What the file holds.
        metadata: What PyPI serves as the file's metadata on its own (PEP 658),
            if it does.
        requires_python: What the index page says the file requires.
        yanked: Whether the file was withdrawn.
    """

    filename: str
    content: bytes
    metadata: bytes | None = None
    requires_python: str = ""
    yanked: bool = False

    @property
    def key(self) -> str:
        """The path of the file, the same on PyPI and in Artifactory."""
        return file_key(self.filename)

    @property
    def project(self) -> NormalizedName:
        """The normalized name of the project the file belongs to."""
        return _version_of(self.filename)[0]

    @property
    def sha256(self) -> str:
        """The digest the index gives for the file."""
        return hashlib.sha256(self.content).hexdigest()

    @property
    def metadata_sha256(self) -> str:
        """The digest the index gives for the metadata file, or ""."""
        if self.metadata is None:
            return ""
        return hashlib.sha256(self.metadata).hexdigest()

    @property
    def artifactory_url(self) -> str:
        """Where Artifactory serves the file."""
        return f"{URL}/api/pypi/{REPO}/packages/packages/{self.key}"

    @property
    def pypi_url(self) -> str:
        """Where PyPI serves the file."""
        return f"{PYPI_FILES}/{self.key}"


@dataclass(slots=True)
class FakePyPI:
    """PyPI and an Artifactory in front of it. Change the fields to change them.

    Attributes:
        json_index: Whether Artifactory serves project pages as JSON, with
            sizes, instead of HTML without.
        sidecars: Whether Artifactory offers and serves ``.metadata`` files.
        ranges: How Artifactory answers a range request for a file.
        pypi_ranges: How PyPI does.
        index_status: What Artifactory answers for a project's page instead of
            the page; the key "*" stands for every project.
        garbled: Projects whose page on Artifactory is JSON of the wrong shape.
        unreachable: Hosts to which no connection can be made.
        requests: Every request that arrived, in order.
    """

    json_index: bool = False
    sidecars: bool = False
    ranges: Ranges = "honoured"
    pypi_ranges: Ranges = "honoured"
    index_status: dict[str, int] = field(default_factory=dict[str, int])
    garbled: set[str] = field(default_factory=set[str])
    unreachable: set[str] = field(default_factory=set[str])
    files: dict[str, Hosted] = field(default_factory=dict[str, Hosted])
    requests: list[httpx.Request] = field(default_factory=list[httpx.Request])

    def add(
        self,
        filename: str,
        content: bytes = b"",
        *,
        metadata: bytes | None = None,
        requires_python: str = "",
        yanked: bool = False,
    ) -> Hosted:
        """Put a file on PyPI as it is given."""
        hosted = Hosted(filename, content, metadata, requires_python, yanked=yanked)
        self.files[hosted.key] = hosted
        return hosted

    def add_wheel(  # noqa: PLR0913 -- one argument per property of a wheel
        self,
        name: str,
        version: str,
        *,
        tag: str = "py3-none-any",
        requires: Sequence[str] = (),
        requires_python: str = "",
        yanked: bool = False,
        payload: int = 0,
        metadata_first: bool = False,
    ) -> Hosted:
        """Build a wheel and put it on PyPI, with its metadata next to it."""
        metadata = core_metadata(
            name, version, requires=requires, requires_python=requires_python
        )
        content = wheel(
            name, version, metadata, payload=payload, metadata_first=metadata_first
        )
        return self.add(
            f"{name}-{version}-{tag}.whl",
            content,
            metadata=metadata,
            requires_python=requires_python,
            yanked=yanked,
        )

    def add_sdist(
        self,
        name: str,
        version: str,
        members: Mapping[str, bytes],
        *,
        requires_python: str = "",
        yanked: bool = False,
    ) -> Hosted:
        """Build a ``.tar.gz`` sdist and put it on PyPI."""
        return self.add(
            f"{name}-{version}.tar.gz",
            sdist(name, version, members),
            requires_python=requires_python,
            yanked=yanked,
        )

    def sent(self, method: str, part: str) -> list[httpx.Request]:
        """Return the requests of one method whose URL contains a text."""
        return [
            request
            for request in self.requests
            if request.method == method and part in str(request.url)
        ]

    def artifactory(self) -> httpx.MockTransport:
        """Return what a client needs to talk to the Artifactory."""
        return httpx.MockTransport(self._artifactory)

    def pypi(self) -> httpx.MockTransport:
        """Return what a client needs to talk to PyPI itself."""
        return httpx.MockTransport(self._pypi)

    def _arrived(self, request: httpx.Request) -> None:
        self.requests.append(request)
        if request.url.host in self.unreachable:
            msg = f"no route to {request.url.host}"
            raise httpx.ConnectError(msg, request=request)

    def _of(self, project: str) -> list[Hosted]:
        return [file for file in self.files.values() if file.project == project]

    # -- Artifactory --------------------------------------------------------

    def _artifactory(self, request: httpx.Request) -> httpx.Response:
        self._arrived(request)
        path = request.url.path
        if path.startswith(ARTIFACTORY_SIMPLE):
            return self._artifactory_page(path.removeprefix(ARTIFACTORY_SIMPLE)[:-1])
        if path.startswith(ARTIFACTORY_FILES):
            key = path.removeprefix(ARTIFACTORY_FILES)
            return self._file(request, key, self.ranges, sidecars=self.sidecars)
        return httpx.Response(404)

    def _artifactory_page(self, project: str) -> httpx.Response:
        status = self.index_status.get(project, self.index_status.get("*", 200))
        if status != httpx.codes.OK:
            return httpx.Response(status)
        if project in self.garbled:
            return httpx.Response(
                200, json={"files": "none"}, headers={"Content-Type": JSON_TYPE}
            )
        files = self._of(project)
        if not files:
            return httpx.Response(404)
        if self.json_index:
            entries = [
                self._entry(file, f"../../packages/packages/{file.key}", self.sidecars)
                for file in files
            ]
            return _json_page(project, entries)
        links = "".join(self._link(file) for file in files)
        page = f"<!DOCTYPE html><html><body>\n{links}</body></html>"
        return httpx.Response(200, html=page)

    def _link(self, file: Hosted) -> str:
        attributes = f'href="../../packages/packages/{file.key}#sha256={file.sha256}"'
        if file.requires_python:
            escaped = html.escape(file.requires_python)
            attributes += f' data-requires-python="{escaped}"'
        if file.yanked:
            attributes += ' data-yanked=""'
        if self.sidecars and file.metadata is not None:
            attributes += f' data-dist-info-metadata="sha256={file.metadata_sha256}"'
        return f'<a {attributes} rel="internal">{file.filename}</a><br/>\n'

    # -- PyPI ---------------------------------------------------------------

    def _pypi(self, request: httpx.Request) -> httpx.Response:
        self._arrived(request)
        path = request.url.path
        if request.url.host == PYPI_HOST and path.startswith("/simple/"):
            project = path.removeprefix("/simple/")[:-1]
            files = self._of(project)
            if not files:
                return httpx.Response(404)
            entries = [
                self._entry(file, file.pypi_url, sidecars=True) for file in files
            ]
            return _json_page(project, entries)
        if request.url.host == FILES_HOST and path.startswith("/packages/"):
            key = path.removeprefix("/packages/")
            return self._file(request, key, self.pypi_ranges, sidecars=True)
        return httpx.Response(404)

    # -- both ---------------------------------------------------------------

    def _entry(self, file: Hosted, url: str, sidecars: bool) -> dict[str, object]:  # noqa: FBT001 -- private
        entry: dict[str, object] = {
            "filename": file.filename,
            "url": url,
            "hashes": {"sha256": file.sha256},
            "size": len(file.content),
            "yanked": file.yanked,
        }
        if file.requires_python:
            entry["requires-python"] = file.requires_python
        if sidecars and file.metadata is not None:
            entry["core-metadata"] = {"sha256": file.metadata_sha256}
        return entry

    def _file(
        self, request: httpx.Request, key: str, ranges: Ranges, *, sidecars: bool
    ) -> httpx.Response:
        if key.endswith(".metadata"):
            described = self.files.get(key.removesuffix(".metadata"))
            if described is None or described.metadata is None or not sidecars:
                return httpx.Response(404)
            return httpx.Response(200, content=described.metadata)
        file = self.files.get(key)
        if file is None:
            return httpx.Response(404)
        return serve(request, file.content, ranges)


def _json_page(project: str, entries: list[dict[str, object]]) -> httpx.Response:
    page = {"meta": {"api-version": "1.1"}, "name": project, "files": entries}
    return httpx.Response(
        200, content=json.dumps(page), headers={"Content-Type": JSON_TYPE}
    )


def serve(request: httpx.Request, content: bytes, ranges: Ranges) -> httpx.Response:
    """Answer a request for a file, with a part of it if the server does that."""
    if ranges == "forbidden":
        return httpx.Response(403)
    wanted = request.headers.get("Range")
    total = len(content)
    if wanted is None or ranges == "ignored":
        return _unread(200, content, {})
    first, _, last = wanted.removeprefix("bytes=").partition("-")
    if first:
        start, end = int(first), min(int(last), total - 1)
    elif ranges == "suffix-as-prefix":
        start, end = 0, min(int(last), total) - 1
    elif int(last) > total:
        return httpx.Response(416, headers={"Content-Range": f"bytes */{total}"})
    else:
        start, end = total - int(last), total - 1
    if start > end:
        return httpx.Response(416, headers={"Content-Range": f"bytes */{total}"})
    body = content[start : end + 1]
    if ranges == "one-byte-more":
        body += b"!"
    headers = {"Content-Range": f"bytes {start}-{end}/{total}"}
    if ranges == "no-content-range":
        del headers["Content-Range"]
    return _unread(206, body, headers)


def _unread(status: int, body: bytes, headers: Mapping[str, str]) -> httpx.Response:
    """Answer with a body that is still to be read, as that of a server is."""
    length = {"Content-Length": str(len(body))}
    return httpx.Response(
        status, headers={**headers, **length}, stream=httpx.ByteStream(body)
    )


# -- configuration ------------------------------------------------------------


def make_config(
    folder: Path,
    *,
    lookups: int = 4,
    exclude: Sequence[str] = (),
    tiers: Sequence[Tier] = (),
) -> Config:
    """Return a configuration for the fake Artifactory and PyPI."""
    return Config(
        artifactory=ArtifactoryConfig.model_validate({"url": URL, "repo": REPO}),
        pypi=PypiConfig(),
        limits=LimitsConfig(lookups=lookups),
        exclude=frozenset(canonicalize_name(name) for name in exclude),
        state=folder / "state.sqlite3",
        tiers=tuple(tiers),
        warnings=(),
    )


def make_tier(  # noqa: PLR0913 -- one argument per setting of a tier
    *seeds: str,
    name: str = "base",
    pythons: Sequence[str] = ("3.12",),
    platforms: Sequence[str] = (LINUX,),
    files: Mapping[str, Sequence[str]] | None = None,
    latest: int = 1,
    sdist: SdistPolicy = SdistPolicy.FALLBACK,
) -> Tier:
    """Return a tier.

    Args:
        *seeds: Requirements that are each installed on their own.
        name: The tier's name.
        pythons: The Python versions of the targets.
        platforms: The platforms of the targets.
        files: Requirements files by name, each a list of requirements that
            are installed together.
        latest: How many releases of each seed to plan.
        sdist: When sdists are planned.
    """
    sets = tuple(
        RequirementSet(set_name, tuple(Requirement(line) for line in lines))
        for set_name, lines in (files or {}).items()
    )
    targets = tuple(
        Target(python, platform) for platform in platforms for python in pythons
    )
    return Tier(
        name=name,
        targets=targets,
        seeds=tuple(Requirement(seed) for seed in seeds),
        requirement_sets=sets,
        latest=latest,
        sdist=sdist,
    )


# -- without HTTP ---------------------------------------------------------------


def dist_file(
    filename: str, *, requires_python: str = "", yanked: bool = False
) -> DistFile:
    """Return a file as an index page of PyPI would list it."""
    _, version = _version_of(filename)
    return DistFile(
        filename=filename,
        url=f"{PYPI_FILES}/{file_key(filename)}",
        version=version,
        requires_python=SpecifierSet(requires_python) if requires_python else None,
        sha256=hashlib.sha256(filename.encode()).hexdigest(),
        yanked=yanked,
    )


def releases_of(files: Sequence[DistFile]) -> Releases:
    """Group files into the releases of one project."""
    by_version: dict[Version, list[DistFile]] = {}
    for file in files:
        by_version.setdefault(file.version, []).append(file)
    return Releases(
        {version: tuple(found) for version, found in by_version.items()},
        tuple(sorted(by_version, reverse=True)),
        len(files),
    )


class MemoryCatalog:
    """Index pages and dependency metadata that a test writes down.

    Attributes:
        asked: How often each project's page and each file's dependencies
            were asked for, by project name and by file name.
    """

    def __init__(self) -> None:
        """Start with an empty index."""
        self._files: dict[NormalizedName, list[DistFile]] = {}
        self._records: dict[str, Dependencies | None] = {}
        self.asked: Counter[str] = Counter()

    def add(  # noqa: PLR0913 -- one argument per property of a file
        self,
        filename: str,
        *,
        requires: Sequence[str] = (),
        requires_python: str = "",
        page_requires_python: str | None = None,
        build_requires: Sequence[str] = (),
        yanked: bool = False,
        readable: bool = True,
    ) -> DistFile:
        """List a file and say what it depends on.

        Args:
            filename: The file name of a wheel or an sdist.
            requires: The requirements the file's metadata states.
            requires_python: The ``Requires-Python`` of the file's metadata.
            page_requires_python: What the index page says instead, if it
                differs; "" for a page that says nothing.
            build_requires: What building the sdist needs.
            yanked: Whether the file was withdrawn.
            readable: Whether the file's dependencies can be read at all.
        """
        on_page = (
            requires_python if page_requires_python is None else page_requires_python
        )
        file = dist_file(filename, requires_python=on_page, yanked=yanked)
        project, _ = _version_of(filename)
        self._files.setdefault(project, []).append(file)
        self._records[filename] = None
        if readable:
            self._records[filename] = Dependencies(
                tuple(Requirement(requirement) for requirement in requires),
                SpecifierSet(requires_python) if requires_python else None,
                tuple(Requirement(requirement) for requirement in build_requires),
            )
        return file

    async def releases(self, project: NormalizedName) -> Releases:
        """Return a project's releases; none at all for an unknown project."""
        self.asked[project] += 1
        return releases_of(self._files.get(project, []))

    async def dependencies(self, candidate: Candidate) -> Dependencies | None:
        """Return what a candidate's file depends on, or None if unreadable."""
        self.asked[candidate.file.filename] += 1
        return self._records[candidate.file.filename]
