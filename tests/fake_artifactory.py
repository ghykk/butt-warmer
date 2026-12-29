# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""An Artifactory with one PyPI remote repository, kept in memory.

It answers the requests that the tool sends, and caches a file only for the
kinds of request named in ``caching``. As it comes, that is a HEAD request and
a full download, which is what a real Artifactory was seen to do. A test can
change it to stand in for a server that needs more than a HEAD request.
"""

import hashlib
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Final

import httpx

from artiwarm.config import Method
from artiwarm.plan import Item

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

HOST: Final = "artifactory.test"
URL: Final = f"https://{HOST}/artifactory"
REPO: Final = "pypi-remote"
CACHE: Final = f"{REPO}-cache"
TOP_PACKAGES_URL: Final = "https://lists.test/top.json"
TOP_PACKAGES_INSIDE: Final = f"{URL}/lists/top.json"
CHUNK: Final = 64 * 1024
PAGE: Final = """<!DOCTYPE html>
<html><head><meta name="pypi:repository-version" content="1.0">
<title>Links for {project}</title></head>
<body><h1>Links for {project}</h1>
{links}</body></html>
"""


@dataclass(frozen=True, slots=True)
class Upstream:
    """A file that PyPI has."""

    key: str
    content: bytes
    requires: tuple[str, ...] = ()

    @property
    def filename(self) -> str:
        """The file name, which ends the key."""
        return self.key.rpartition("/")[2]

    @property
    def project(self) -> str:
        """The normalized name of the project the file belongs to."""
        return self.filename.split("-")[0].lower().replace("_", "-")

    @property
    def version(self) -> str:
        """The release the file belongs to."""
        return self.filename.removesuffix(".tar.gz").split("-")[1]

    @property
    def metadata(self) -> bytes:
        """The METADATA file of a wheel, which names what it depends on."""
        lines = [
            "Metadata-Version: 2.1",
            f"Name: {self.project}",
            f"Version: {self.version}",
            *(f"Requires-Dist: {requirement}" for requirement in self.requires),
        ]
        return "\n".join(lines).encode() + b"\n"

    @property
    def size(self) -> int:
        """The number of bytes."""
        return len(self.content)

    @property
    def sha256(self) -> str:
        """The digest that PyPI publishes for the file."""
        return hashlib.sha256(self.content).hexdigest()

    @property
    def url(self) -> str:
        """Where Artifactory's index says the file is."""
        return f"{URL}/api/pypi/{REPO}/packages/packages/{self.key}"

    def item(
        self,
        *,
        tier: str = "base",
        size: int | None = None,
        sha256: str | None = None,
        metadata: bool = False,
    ) -> Item:
        """Return the file as the planner would hand it to the warmer.

        Args:
            tier: The tier that asks for the file.
            size: The size the index gives, if not the real one; 0 is none.
            sha256: The digest the index gives, if not the real one.
            metadata: Whether the index offers the file's metadata on its own.
        """
        return Item(
            key=self.key,
            url=self.url,
            project=self.project,
            version=self.version,
            filename=self.filename,
            size=self.size if size is None else size,
            sha256=self.sha256 if sha256 is None else sha256,
            tier=tier,
            metadata_url=f"{self.url}.metadata" if metadata else "",
        )


class _Body(httpx.AsyncByteStream):
    """A response body that reports how the client took it."""

    def __init__(self, content: bytes, on_close: Callable[[Method], None]) -> None:
        self._content = content
        self._on_close = on_close
        self._taken = Method.ABORT

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self._content), CHUNK):
            yield self._content[start : start + CHUNK]
        self._taken = Method.STREAM

    @override
    async def aclose(self) -> None:
        self._on_close(self._taken)


@dataclass(slots=True)
class FakeArtifactory:
    """The server. Change the fields to change how it behaves."""

    caching: set[Method] = field(default_factory=lambda: {Method.HEAD, Method.STREAM})
    """The kinds of request after which the file is in the cache."""
    head_status: int = 200
    """What a HEAD request for a file answers, if not the file's headers."""
    layout: str = "packages/"
    """Where a file sits in the repository, in front of its key."""
    storage_status: int = 200
    """What the storage API answers, if not what it found."""
    cache_status: int = 200
    """What a request for a path in the cache repository answers, likewise."""
    sync_status: int = 400
    """What the sync download API answers when it is not in ``caching``."""
    sync_sends_file: bool = False
    """Whether the sync download API sends the file instead of progress marks."""
    down: bool = False
    """Whether every connection fails."""
    unreachable: str = ""
    """A part of the URLs for which the connection fails, if any."""
    ranges: bool = True
    """Whether a range request is answered with part of the file."""
    tells_sizes: bool = True
    """Whether an answer to a request for a file states how big the file is."""
    token: str = ""
    """The token that every request has to carry, if any."""
    settle_lookups: int = 0
    """How many lookups miss a file that has just been cached."""
    top_packages: list[str] | None = None
    """The most-downloaded projects, served at both ``TOP_PACKAGES`` URLs."""
    index_status: int = 200
    """What a request for a project page answers, if not the page."""
    json_index: bool = False
    """Whether project pages are JSON, with file sizes, instead of HTML."""
    metadata: bool = True
    """Whether a wheel's metadata is served next to it (PEP 658)."""
    metadata_status: int = 200
    """What a request for such a metadata file answers, if not the file."""
    upstream: dict[str, Upstream] = field(default_factory=dict[str, Upstream])
    blocked: set[str] = field(default_factory=set[str])
    """Keys of files that a policy refuses with 403."""
    broken: set[str] = field(default_factory=set[str])
    """Keys of files whose download fails with 502."""
    cut_off: set[str] = field(default_factory=set[str])
    """Keys of files that are fetched while a proxy in front answers 504."""
    cached: dict[str, bytes] = field(default_factory=dict[str, bytes])
    requests: list[httpx.Request] = field(default_factory=list[httpx.Request])
    _unsettled: dict[str, int] = field(default_factory=dict[str, int])

    def add(
        self, filename: str, content: bytes = b"wheel", requires: tuple[str, ...] = ()
    ) -> Upstream:
        """Put a file on PyPI and return it.

        Args:
            filename: The file name, starting with project and version.
            content: What the file holds.
            requires: The requirements that the wheel's metadata declares.
        """
        digest = hashlib.blake2b(filename.encode(), digest_size=32).hexdigest()
        key = f"{digest[:2]}/{digest[2:4]}/{digest[4:]}/{filename}"
        file = self.upstream[key] = Upstream(key, content, requires)
        return file

    def store(self, file: Upstream, content: bytes | None = None) -> None:
        """Put a file in the cache, as if somebody had installed it.

        Args:
            file: The file.
            content: What the cache holds, if not what PyPI has.
        """
        path = self.layout + file.key
        self.cached[path] = file.content if content is None else content
        self._unsettled[path] = self.settle_lookups

    def holds(self, file: Upstream) -> bool:
        """Say whether the cache has the file."""
        return self.layout + file.key in self.cached

    def sent(self, method: str, part: str) -> list[httpx.Request]:
        """Return the requests of one method whose URL contains a text."""
        return [
            request
            for request in self.requests
            if request.method == method and part in str(request.url)
        ]

    def transport(self) -> httpx.MockTransport:
        """Return what a client needs to talk to this server."""
        return httpx.MockTransport(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if str(request.url) == TOP_PACKAGES_URL:
            return self._top_packages(request, "")
        lost = self.unreachable and self.unreachable in str(request.url)
        if self.down or lost or request.url.host != HOST:
            msg = f"no route to {request.url.host}"
            raise httpx.ConnectError(msg, request=request)
        if (
            self.token
            and request.headers.get("Authorization") != f"Bearer {self.token}"
        ):
            return httpx.Response(401)
        path = request.url.path.removeprefix("/artifactory/")
        routes = {
            "lists/top.json": self._top_packages,
            f"api/pypi/{REPO}/simple/": self._index,
            f"api/pypi/{REPO}/packages/packages/": self._file,
            f"api/download/{REPO}/": self._sync,
            f"api/storage/{CACHE}/": self._storage,
            f"{CACHE}/": self._cache,
        }
        for prefix, route in routes.items():
            if path.startswith(prefix):
                return route(request, path.removeprefix(prefix))
        return httpx.Response(404)

    def _top_packages(self, _: httpx.Request, __: str) -> httpx.Response:
        if self.top_packages is None:
            return httpx.Response(404)
        rows = [{"project": name} for name in self.top_packages]
        return httpx.Response(200, json={"rows": rows})

    def _index(self, _: httpx.Request, project: str) -> httpx.Response:
        if self.index_status != httpx.codes.OK:
            return httpx.Response(self.index_status)
        name = project.rstrip("/")
        files = [file for file in self.upstream.values() if file.project == name]
        if not files:
            return httpx.Response(404)
        if self.json_index:
            page = {
                "meta": {"api-version": "1.1"},
                "name": name,
                "files": [self._entry(file) for file in files],
            }
            content_type = {"Content-Type": "application/vnd.pypi.simple.v1+json"}
            return httpx.Response(200, json=page, headers=content_type)
        # Artifactory serves HTML, with links relative to the page.
        links = "".join(self._link(file) for file in files)
        return httpx.Response(200, html=PAGE.format(project=name, links=links))

    def _entry(self, file: Upstream) -> dict[str, object]:
        entry: dict[str, object] = {
            "filename": file.filename,
            "url": f"../../packages/packages/{file.key}",
            "hashes": {"sha256": file.sha256},
            "size": file.size,
        }
        if self.metadata and file.filename.endswith(".whl"):
            digest = hashlib.sha256(file.metadata).hexdigest()
            entry["core-metadata"] = {"sha256": digest}
        return entry

    def _link(self, file: Upstream) -> str:
        attributes = f'href="../../packages/packages/{file.key}#sha256={file.sha256}"'
        if self.metadata and file.filename.endswith(".whl"):
            digest = hashlib.sha256(file.metadata).hexdigest()
            attributes += f' data-core-metadata="sha256={digest}"'
        return f"<a {attributes}>{file.filename}</a><br/>\n"

    def _metadata(self, key: str) -> httpx.Response:
        wheel = self.upstream.get(key)
        if wheel is None or not self.metadata or not key.endswith(".whl"):
            return httpx.Response(404)
        if self.metadata_status != httpx.codes.OK:
            return httpx.Response(self.metadata_status)
        return httpx.Response(200, content=wheel.metadata)

    def _file(self, request: httpx.Request, key: str) -> httpx.Response:
        if key.endswith(".metadata"):
            return self._metadata(key.removesuffix(".metadata"))
        file = self.upstream.get(key)
        if file is None:
            return httpx.Response(404)
        refusal = self._refusal(file)
        if refusal:
            return httpx.Response(refusal)
        if request.method == "HEAD":
            return self._head(file)
        if "Range" in request.headers and self.ranges:
            self._fetched(file, Method.RANGE)
            total = str(file.size) if self.tells_sizes else "*"
            headers = {"Content-Range": f"bytes 0-0/{total}"}
            return httpx.Response(206, headers=headers, content=file.content[:1])

        def closed(taken: Method) -> None:
            self._fetched(file, taken)

        body = _Body(file.content, closed)
        return httpx.Response(200, headers=self._length(file), stream=body)

    def _head(self, file: Upstream) -> httpx.Response:
        if self.head_status != httpx.codes.OK:
            # A refusal has a text of its own, and states how long that is.
            return httpx.Response(self.head_status, headers={"Content-Length": "9"})
        self._fetched(file, Method.HEAD)
        return httpx.Response(200, headers=self._length(file))

    def _length(self, file: Upstream) -> dict[str, str]:
        return {"Content-Length": str(file.size)} if self.tells_sizes else {}

    def _refusal(self, file: Upstream) -> int:
        """Return the status that refuses a file, or 0 if it may be had."""
        if file.key in self.blocked:
            return 403
        if file.key in self.broken:
            return 502
        if file.key in self.cut_off:
            self.store(file)
            return 504
        return 0

    def _sync(self, request: httpx.Request, path: str) -> httpx.Response:
        if Method.SYNC not in self.caching:
            return httpx.Response(self.sync_status)
        file = self.upstream.get(path.removeprefix(self.layout))
        if file is None or not path.startswith(self.layout):
            return httpx.Response(404)
        self.store(file)
        if self.sync_sends_file:
            return httpx.Response(200, content=file.content)
        marks = file.size // int(request.url.params["mark"]) + 1
        return httpx.Response(200, text="." * marks + f"\nCompleted: {file.size} bytes")

    def _storage(self, _: httpx.Request, path: str) -> httpx.Response:
        if self.storage_status != httpx.codes.OK:
            return httpx.Response(self.storage_status)
        content = self._lookup(path)
        if content is None:
            return httpx.Response(404, json={"errors": [{"status": 404}]})
        # Artifactory gives the size as a string.
        info = {
            "repo": CACHE,
            "path": f"/{path}",
            "size": str(len(content)),
            "checksums": {"sha256": hashlib.sha256(content).hexdigest()},
        }
        return httpx.Response(200, json=info)

    def _cache(self, _: httpx.Request, path: str) -> httpx.Response:
        if self.cache_status != httpx.codes.OK:
            return httpx.Response(self.cache_status)
        content = self._lookup(path)
        if content is None:
            return httpx.Response(404)
        headers = {
            "Content-Length": str(len(content)),
            "X-Checksum-Sha256": hashlib.sha256(content).hexdigest(),
        }
        return httpx.Response(200, headers=headers)

    def _fetched(self, file: Upstream, method: Method) -> None:
        if method in self.caching:
            self.store(file)

    def _lookup(self, path: str) -> bytes | None:
        if self._unsettled.get(path, 0) > 0:
            self._unsettled[path] -= 1
            return None
        return self.cached.get(path)
