# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Talking to Artifactory: the index, the cache, and ways to fill it."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final
from urllib.parse import quote

import httpx
from pydantic import BaseModel

from artiwarm.config import MIB, ArtifactoryConfig, Method
from artiwarm.http import RETRY_STATUS, Http, origin
from artiwarm.index import ACCEPT

log = logging.getLogger(__name__)

# Where a PyPI file can sit inside the repository, most likely first. JFrog does
# not document this, so the first file found in the cache settles it.
LAYOUTS: Final = ("packages/", "", "packages/packages/")
SYNC_MARK_BYTES: Final = MIB
FIRST_POLL_SECONDS: Final = 0.25
LONGEST_POLL_SECONDS: Final = 10.0
IDENTITY: Final = {"Accept-Encoding": "identity"}
# A request that makes Artifactory fetch a file may take as long as the fetch
# does, so it is tried again once and no more.
FETCH_RETRIES: Final = 1
# A file's address comes from an index page, which may hold anything, so an
# address that cannot be a URL fails that file like a lost connection does.
_REQUEST_FAILED: Final = (httpx.HTTPError, httpx.InvalidURL)
# And an address on another server is not asked at all.
ELSEWHERE: Final = (
    "the index names another server for it, and asking there does not make "
    "Artifactory fetch anything"
)


class ArtifactoryError(Exception):
    """Artifactory will not work with this account or configuration at all."""


@dataclass(frozen=True, slots=True)
class Cached:
    """A file in the cache repository."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class Attempt:
    """What a request to fetch a file came back with."""

    status: int = 0
    received: int = 0
    size: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        """Whether Artifactory answered with success."""
        return httpx.codes.is_success(self.status)

    @property
    def definite(self) -> bool:
        """Whether asking the same again would bring the same answer.

        A lost connection does not, and neither does a status with which a
        busy server or a proxy in front of it turns a request away for now.
        """
        return bool(self.status) and self.status not in RETRY_STATUS

    def __str__(self) -> str:
        """Describe the answer in a few words."""
        return f"HTTP {self.status}" if self.status else self.error


class _FileInfo(BaseModel):
    """The part of the storage API's file info that is used here."""

    class Checksums(BaseModel):
        sha256: str = ""

    size: int = 0
    checksums: Checksums = Checksums()


def _stated_size(response: httpx.Response) -> int:
    """Return the file size that an answer states, or 0 if it states none.

    Only a success states one: the length of a refusal is that of its text.
    """
    if not response.is_success:
        return 0
    if response.status_code == httpx.codes.PARTIAL_CONTENT:
        # "bytes 0-0/52301": the length of the whole file follows the slash.
        length = response.headers.get("Content-Range", "").rpartition("/")[2]
    else:
        length = response.headers.get("Content-Length", "")
    return int(length) if length.isdecimal() else 0


def _check_credentials(response: httpx.Response) -> None:
    if response.status_code == httpx.codes.UNAUTHORIZED:
        msg = f"Artifactory rejected the credentials ({response.url})"
        raise ArtifactoryError(msg)


class Artifactory:
    """One PyPI remote repository and its cache."""

    def __init__(
        self,
        cfg: ArtifactoryConfig,
        http: Http,
        *,
        layout: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    ) -> None:
        """Set up access to a repository.

        Args:
            cfg: The ``[artifactory]`` settings.
            http: The client for the Artifactory server.
            layout: The path prefix of cached files, if an earlier run found it.
            clock: Tells the time in seconds; tests replace it.
            sleep: Waits between looks into the cache; tests replace it.
        """
        self.cfg = cfg
        self.http = http
        self.layout = layout
        self._clock = clock
        self._sleep = sleep
        self._storage_api = True

    def index_url(self, project: str) -> str:
        """Return the URL of a project's page in the simple index."""
        return f"{self.cfg.url}/api/pypi/{self.cfg.repo}/simple/{project}/"

    def file_url(self, key: str) -> str:
        """Return the download URL of a file, as Artifactory's own index has it."""
        return f"{self.cfg.url}/api/pypi/{self.cfg.repo}/packages/packages/{quote(key)}"

    async def get_index(self, project: str) -> httpx.Response:
        """Fetch a project's page from the simple index, as JSON if offered.

        Raises:
            ArtifactoryError: The credentials were rejected.
            httpx.HTTPError: The transport failed.
        """
        url = self.index_url(project)
        response = await self.http.request("GET", url, headers={"Accept": ACCEPT})
        _check_credentials(response)
        return response

    async def lookup(self, key: str) -> Cached | None:
        """Find a file in the cache; this never makes Artifactory fetch it.

        Raises:
            ArtifactoryError: The cache cannot be inspected with this account.
            httpx.HTTPError: The transport failed.
            httpx.InvalidURL: The key is too long for a URL.
        """
        layouts = LAYOUTS if self.layout is None else (self.layout,)
        for layout in layouts:
            found = await self._inspect(layout + key)
            if found is not None:
                self.layout = layout
                return found
        return None

    async def _inspect(self, path: str) -> Cached | None:
        """Ask for one path in the cache, by storage API or else by HEAD."""
        cache = f"{self.cfg.cache_repo}/{quote(path)}"
        if self._storage_api:
            url = f"{self.cfg.url}/api/storage/{cache}"
            response = await self.http.request("GET", url)
            _check_credentials(response)
            if response.status_code == httpx.codes.OK:
                info = _FileInfo.model_validate_json(response.content)
                return Cached(path, info.size, info.checksums.sha256)
            if response.status_code == httpx.codes.NOT_FOUND:
                return None
            self._storage_api = False
            log.info(
                "The storage API answered HTTP %d; "
                "checking the cache with HEAD requests instead.",
                response.status_code,
            )
        response = await self.http.request("HEAD", f"{self.cfg.url}/{cache}")
        _check_credentials(response)
        if response.status_code == httpx.codes.OK:
            sha256 = response.headers.get("X-Checksum-Sha256", "")
            return Cached(path, _stated_size(response), sha256)
        if response.status_code == httpx.codes.NOT_FOUND:
            return None
        msg = (
            f"cannot see what is cached: {self.cfg.cache_repo} answered "
            f"HTTP {response.status_code}; the account needs to read it"
        )
        raise ArtifactoryError(msg)

    async def wait_cached(self, key: str, seconds: float) -> Cached | None:
        """Look for a file in the cache until it shows up or time runs out.

        Args:
            key: The file's identity.
            seconds: How long to keep looking; 0 looks once.

        Raises:
            ArtifactoryError: The cache cannot be inspected with this account.
            httpx.HTTPError: The transport failed.
            httpx.InvalidURL: The key is too long for a URL.
        """
        deadline = self._clock() + seconds
        delay = FIRST_POLL_SECONDS
        while True:
            found = await self.lookup(key)
            if found is not None or self._clock() + delay > deadline:
                return found
            await self._sleep(delay)
            delay = min(delay * 2, LONGEST_POLL_SECONDS)

    async def fetch(self, method: Method, key: str, url: str) -> Attempt:
        """Ask Artifactory for a file in a way that may make it cache the file.

        Whether the file ended up in the cache is for the caller to check.

        Args:
            method: How to ask.
            key: The file's identity.
            url: The file's download URL from the index. One on another
                server is not asked: that would not make Artifactory fetch
                anything.
        """
        try:
            return await self._fetch(method, key, url)
        except _REQUEST_FAILED as error:
            return Attempt(error=type(error).__name__)

    async def fetch_metadata(self, url: str) -> Attempt:
        """Download the metadata file that the index offers beside a file.

        It is a few kilobytes, and asking for all of it is the one request
        that an installer makes too.

        Args:
            url: The address of the metadata file, which is asked only if it
                is on this server.
        """
        try:
            if self._elsewhere(url):
                return Attempt(error=ELSEWHERE)
            response = await self.http.request("GET", url, retries=FETCH_RETRIES)
        except _REQUEST_FAILED as error:
            return Attempt(error=type(error).__name__)
        return Attempt(response.status_code, len(response.content))

    def _elsewhere(self, url: str) -> bool:
        """Say whether an address is on another server than this Artifactory.

        Raises:
            httpx.InvalidURL: The address cannot be a URL.
        """
        return origin(url) != origin(self.cfg.url)

    async def _fetch(self, method: Method, key: str, url: str) -> Attempt:
        # The sync API is asked by the file's key, so it takes no address.
        if method is not Method.SYNC and self._elsewhere(url):
            return Attempt(error=ELSEWHERE)
        match method:
            case Method.HEAD:
                return await self._head(url)
            case Method.SYNC:
                return await self._sync(key)
            case Method.RANGE:
                return await self._get(url, first_byte_only=True)
            case Method.ABORT:
                return await self._get(url, read=False)
            case Method.STREAM:
                return await self._get(url)

    async def _head(self, url: str) -> Attempt:
        """Ask for a file's headers, which Artifactory may answer by fetching it.

        The answer may then take as long as the fetch does.
        """
        response = await self.http.request(
            "HEAD",
            url,
            headers=IDENTITY,
            retries=FETCH_RETRIES,
            read_timeout=self.cfg.warm_timeout_seconds,
        )
        return Attempt(response.status_code, size=_stated_size(response))

    async def _get(
        self, url: str, *, read: bool = True, first_byte_only: bool = False
    ) -> Attempt:
        """Download a file, or as little of it as the server lets us get away with.

        Args:
            url: The file's download URL.
            read: Read the body. Without it the connection is closed as soon as
                the status line and headers have arrived.
            first_byte_only: Ask for one byte with a Range header, and read
                nothing if the server sends the whole file anyway.
        """
        headers = {**IDENTITY, "Range": "bytes=0-0"} if first_byte_only else IDENTITY
        async with self.http.stream(
            "GET",
            url,
            headers=headers,
            retries=FETCH_RETRIES,
            read_timeout=self.cfg.warm_timeout_seconds,
        ) as response:
            partial = response.status_code == httpx.codes.PARTIAL_CONTENT
            received = 0
            if response.is_success and read and (partial or not first_byte_only):
                async for chunk in response.aiter_bytes():
                    received += len(chunk)
            return Attempt(response.status_code, received, _stated_size(response))

    async def _sync(self, key: str) -> Attempt:
        """Use the Artifact Sync Download API, which returns no file content.

        Artifactory fetches the file and sends progress marks meanwhile. One
        mark per MiB keeps the connection busy, so that a proxy in front does
        not cut a long download off as idle.
        """
        query = f"content=progress&mark={SYNC_MARK_BYTES}"
        patience = self.cfg.warm_timeout_seconds
        attempt = Attempt()
        for layout in LAYOUTS if self.layout is None else (self.layout,):
            path = quote(layout + key)
            url = f"{self.cfg.url}/api/download/{self.cfg.repo}/{path}?{query}"
            async with self.http.stream(
                "GET", url, retries=FETCH_RETRIES, read_timeout=patience
            ) as response:
                received = 0
                if response.is_success:
                    async for chunk in response.aiter_bytes():
                        received += len(chunk)
                attempt = Attempt(response.status_code, received)
            if attempt.status not in {httpx.codes.BAD_REQUEST, httpx.codes.NOT_FOUND}:
                break
        return attempt
