# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""HTTP access through httpx, with the system trust store and retries."""

import asyncio
import os
import ssl
from base64 import b64encode
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

import httpx
import truststore
from typing_extensions import override

from artiwarm import __version__

RETRY_STATUS: Final = frozenset({429, 502, 503, 504})
DEFAULT_RETRIES: Final = 4
CONNECT_TIMEOUT: Final = 10.0
READ_TIMEOUT: Final = 60.0
MAX_BACKOFF: Final = 30.0
MAX_RETRY_AFTER: Final = 300.0
_DEFAULT_PORTS: Final = {"http": 80, "https": 443}


def origin(url: httpx.URL | str) -> tuple[str, bytes, int | None]:
    """Return what tells one server from another: scheme, host and port.

    Two addresses with the same origin are on the same server. The case of
    the scheme and the host makes no difference, and a port that is the
    scheme's own is the same as none.

    Raises:
        httpx.InvalidURL: The address cannot be a URL.
    """
    url = httpx.URL(url)
    port = _DEFAULT_PORTS.get(url.scheme) if url.port is None else url.port
    return url.scheme, url.raw_host, port


class Credentials(httpx.Auth):
    """What to log in with, which one server gets and no other.

    The address of a file comes from an index page, and a page can name any
    host. So the decision is made here, where the header is put on, and not
    left to whoever builds an address.
    """

    def __init__(self, url: str, authorization: str) -> None:
        """Keep a header for one server.

        Args:
            url: An address on the server that may see it.
            authorization: The value of the ``Authorization`` header.
        """
        self._origin = origin(url)
        self._authorization = authorization

    @override
    def auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response]:
        """Put the header on a request to that server, and on no other."""
        if origin(request.url) == self._origin:
            request.headers["Authorization"] = self._authorization
        yield request


def credentials(url: str) -> Credentials | None:
    """Read Artifactory credentials from the environment, for one server.

    ``ARTIFACTORY_TOKEN`` wins over ``ARTIFACTORY_USER`` with
    ``ARTIFACTORY_PASSWORD``. Without either the client is anonymous.

    Args:
        url: The address of the Artifactory server, the only one to get them.
    """
    if token := os.environ.get("ARTIFACTORY_TOKEN"):
        return Credentials(url, f"Bearer {token}")
    user = os.environ.get("ARTIFACTORY_USER")
    password = os.environ.get("ARTIFACTORY_PASSWORD")
    if user and password:
        basic = b64encode(f"{user}:{password}".encode()).decode("ascii")
        return Credentials(url, f"Basic {basic}")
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
    auth: Credentials | None = None,
    ca_bundle: Path | None = None,
    connections: int = 32,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Build a client with this tool's defaults.

    Args:
        auth: Credentials, which only their own server gets.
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
        timeout = _timeout(READ_TIMEOUT if read_timeout is None else read_timeout)

        async def send() -> httpx.Response:
            return await self._client.request(
                method, url, headers=headers, timeout=timeout
            )

        return await self._persist(send, retries)

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        retries: int | None = None,
        read_timeout: float | None = None,
    ) -> AsyncGenerator[httpx.Response]:
        """Send a request and yield the response with its body unread.

        The request is tried again as in ``request``, until an answer is
        there to read. From then on the caller decides: nothing is tried
        again once the block has the response, however reading it goes.
        Leaving the block closes the connection, read or not.

        Args:
            method: The HTTP method.
            url: The absolute URL.
            headers: Extra request headers.
            retries: How often to try again, if not the client's default.
            read_timeout: Seconds to wait for more data, if not the default.

        Raises:
            httpx.HTTPError: The transport still failed on the last try, or
                failed while the block was reading.
        """
        timeout = _timeout(READ_TIMEOUT if read_timeout is None else read_timeout)

        async def send() -> httpx.Response:
            request = self._client.build_request(
                method, url, headers=headers, timeout=timeout
            )
            return await self._client.send(request, stream=True)

        response = await self._persist(send, retries)
        try:
            yield response
        finally:
            await response.aclose()

    async def _persist(
        self, send: Callable[[], Awaitable[httpx.Response]], retries: int | None
    ) -> httpx.Response:
        """Send until an answer comes that is not a passing failure.

        Args:
            send: Sends the request anew and returns the response.
            retries: How often to try again, if not the client's default.

        Returns:
            The first response whose status does not usually pass, or
            whatever the last try brought.

        Raises:
            httpx.HTTPError: The transport still failed on the last try.
        """
        for attempt in range(self._retries if retries is None else retries):
            delay = min(MAX_BACKOFF, 2.0**attempt)
            try:
                response = await send()
            except httpx.TransportError:
                await self._sleep(delay)
                continue
            if response.status_code not in RETRY_STATUS:
                return response
            # A response that is still open holds its connection.
            await response.aclose()
            await self._sleep(_retry_after(response) or delay)
        return await send()


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After", "")
    return min(MAX_RETRY_AFTER, float(value)) if value.isdecimal() else None
