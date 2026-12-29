# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""HTTP access through httpx, with the system trust store and retries."""

import asyncio
import os
import ssl
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

import httpx
import truststore

from artiwarm import __version__

RETRY_STATUS: Final = frozenset({429, 502, 503, 504})
DEFAULT_RETRIES: Final = 4
CONNECT_TIMEOUT: Final = 10.0
READ_TIMEOUT: Final = 60.0
MAX_BACKOFF: Final = 30.0
MAX_RETRY_AFTER: Final = 300.0


def credentials() -> httpx.Auth | Callable[[httpx.Request], httpx.Request] | None:
    """Read Artifactory credentials from the environment.

    ``ARTIFACTORY_TOKEN`` wins over ``ARTIFACTORY_USER`` with
    ``ARTIFACTORY_PASSWORD``. Without either the client is anonymous.
    """
    if token := os.environ.get("ARTIFACTORY_TOKEN"):

        def bearer(request: httpx.Request) -> httpx.Request:
            request.headers["Authorization"] = f"Bearer {token}"
            return request

        return bearer
    user = os.environ.get("ARTIFACTORY_USER")
    password = os.environ.get("ARTIFACTORY_PASSWORD")
    if user and password:
        return httpx.BasicAuth(user, password)
    return None


def tls_context(ca_bundle: Path | None) -> ssl.SSLContext:
    """Trust the operating system's certificate store, and a bundle if given.

    Raises:
        OSError: The bundle cannot be read, or holds no certificate
            (``ssl.SSLError`` is an ``OSError`` too).
    """
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if ca_bundle is not None:
        context.load_verify_locations(cafile=ca_bundle)
    return context


def new_client(
    *,
    auth: httpx.Auth | Callable[[httpx.Request], httpx.Request] | None = None,
    ca_bundle: Path | None = None,
    connections: int = 32,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Build a client with this tool's defaults.

    Args:
        auth: Credentials, sent to the first host of a request only.
        ca_bundle: Certificates to trust on top of the system store.
        connections: Most connections open at once.
        transport: A replacement for the network, for tests.
    """
    return httpx.AsyncClient(
        auth=auth,
        verify=tls_context(ca_bundle),
        follow_redirects=True,
        headers={"User-Agent": f"artiwarm/{__version__}"},
        timeout=_timeout(READ_TIMEOUT),
        limits=httpx.Limits(max_connections=connections),
        transport=transport,
    )


def _timeout(read: float) -> httpx.Timeout:
    # No pool timeout: callers bound their own concurrency and may queue here.
    return httpx.Timeout(CONNECT_TIMEOUT, read=read, pool=None)


class Http:
    """One server's client with a retry policy for passing failures."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        retries: int = DEFAULT_RETRIES,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    ) -> None:
        """Wrap a client that this object then owns and closes.

        Args:
            client: The client to send requests with.
            retries: How often a request is tried again after a passing failure.
            sleep: Waits between tries; tests replace it.
        """
        self._client = client
        self._retries = retries
        self._sleep = sleep

    async def aclose(self) -> None:
        """Close the client and its connections."""
        await self._client.aclose()

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        retries: int | None = None,
        read_timeout: float | None = None,
    ) -> httpx.Response:
        """Send a request and read the whole response.

        A response with any status is returned. Statuses that usually pass
        (429, 502, 503, 504) and transport errors are retried with backoff.

        Args:
            method: The HTTP method.
            url: The absolute URL.
            headers: Extra request headers.
            retries: How often to try again, if not the client's default.
            read_timeout: Seconds to wait for more data, if not the default.

        Raises:
            httpx.HTTPError: The transport still failed on the last try.
        """
        last = self._retries if retries is None else retries
        read = READ_TIMEOUT if read_timeout is None else read_timeout
        for attempt in range(last):
            delay = min(MAX_BACKOFF, 2.0**attempt)
            try:
                response = await self._client.request(
                    method, url, headers=headers, timeout=_timeout(read)
                )
            except httpx.TransportError:
                await self._sleep(delay)
                continue
            if response.status_code not in RETRY_STATUS:
                return response
            await self._sleep(_retry_after(response) or delay)
        return await self._client.request(
            method, url, headers=headers, timeout=_timeout(read)
        )

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
        read_timeout: float | None = None,
    ) -> AsyncGenerator[httpx.Response]:
        """Send a request once and yield the response with its body unread.

        Leaving the block closes the connection, read or not.

        Args:
            method: The HTTP method.
            url: The absolute URL.
            headers: Extra request headers.
            params: Query parameters.
            read_timeout: Seconds to wait for more data, if not the default.

        Raises:
            httpx.HTTPError: The transport failed.
        """
        read = READ_TIMEOUT if read_timeout is None else read_timeout
        async with self._client.stream(
            method, url, headers=headers, params=params, timeout=_timeout(read)
        ) as response:
            yield response


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After", "")
    return min(MAX_RETRY_AFTER, float(value)) if value.isdecimal() else None
