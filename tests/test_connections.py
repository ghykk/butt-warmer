# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""The fetch methods over real connections to a server on this machine.

The fake Artifactory answers in memory, so it cannot show what closing a
connection early does to a download. This server can: it tells how much of a
file it got to send before the client was gone.
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import suppress
from dataclasses import dataclass

import httpx
import pytest

from artiwarm import __version__
from artiwarm.artifactory import Artifactory, Attempt
from artiwarm.config import MIB, ArtifactoryConfig, Method
from artiwarm.http import Http, new_client

# Far more than a connection holds in its buffers, so a server that got to
# send all of it has been read to the end, and one that did not has been left.
SIZE = 32 * MIB
CHUNK = 64 * 1024
MARKS = 3
KEY = "aa/bb/cc/big-1.0-py3-none-any.whl"
# Nothing here waits this long unless it is broken. Then the test fails,
# before the limit in pyproject.toml ends the whole run.
PATIENCE = 30.0


@dataclass(slots=True)
class Request:
    """A request as the server saw it, and how far it got with the answer."""

    method: str
    target: str
    headers: dict[str, str]
    sent: int = 0
    cut_off: bool = False


async def _read_request(reader: asyncio.StreamReader) -> Request | None:
    """Read a request that has no body, or return None once the client is gone."""
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, ConnectionError):
        return None
    first, *rest = head.decode("ascii").splitlines()
    method, target, _ = first.split(" ")
    headers: dict[str, str] = {}
    for line in rest:
        name, _, value = line.partition(": ")
        headers[name.lower()] = value
    return Request(method, target, headers)


async def _send(
    writer: asyncio.StreamWriter, status: str, headers: dict[str, str]
) -> None:
    lines = [f"HTTP/1.1 {status}", *(f"{name}: {headers[name]}" for name in headers)]
    writer.write("\r\n".join([*lines, "", ""]).encode("ascii"))
    await writer.drain()


class Server:
    """An HTTP server with one big file under every address."""

    def __init__(self) -> None:
        self.ranges = True
        self.connections: set[asyncio.Task[None]] = set()
        self._answered: asyncio.Queue[Request] = asyncio.Queue()

    async def answered(self) -> Request:
        """Return the next request that the server is through with."""
        return await asyncio.wait_for(self._answered.get(), PATIENCE)

    async def serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Answer the requests of one connection until it ends."""
        task = asyncio.current_task()
        assert task is not None
        self.connections.add(task)
        try:
            while request := await _read_request(reader):
                try:
                    await self._answer(request, writer)
                except ConnectionError:
                    request.cut_off = True
                self._answered.put_nowait(request)
                if request.cut_off:
                    break
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    async def _answer(self, request: Request, writer: asyncio.StreamWriter) -> None:
        if "/api/download/" in request.target:
            # What the sync download API sends: progress marks, no file.
            await _send(writer, "200 OK", {"Transfer-Encoding": "chunked"})
            writer.write(b"1\r\n.\r\n" * MARKS + b"0\r\n\r\n")
            await writer.drain()
        elif request.method == "HEAD":
            await _send(writer, "200 OK", {"Content-Length": str(SIZE)})
        elif "range" in request.headers and self.ranges:
            part = {"Content-Range": f"bytes 0-0/{SIZE}", "Content-Length": "1"}
            await _send(writer, "206 Partial Content", part)
            writer.write(bytes(1))
            await writer.drain()
            request.sent = 1
        else:
            await _send(writer, "200 OK", {"Content-Length": str(SIZE)})
            while request.sent < SIZE:
                writer.write(bytes(CHUNK))
                await writer.drain()
                request.sent += CHUNK


@pytest.fixture
async def server() -> AsyncGenerator[tuple[Server, int]]:
    """Start the server; return it with the port it listens on."""
    server = Server()
    listener = await asyncio.start_server(server.serve, "127.0.0.1", 0)
    port: int = listener.sockets[0].getsockname()[1]
    yield server, port
    # By now the client is closed, which ends every connection.
    listener.close()
    await listener.wait_closed()
    await asyncio.wait_for(asyncio.gather(*server.connections), PATIENCE)


@pytest.fixture
async def art(server: tuple[Server, int]) -> AsyncGenerator[Artifactory]:
    """Return the tool's view of that server, through a real network client."""
    _, port = server
    url = f"http://127.0.0.1:{port}/artifactory"
    cfg = ArtifactoryConfig.model_validate({"url": url, "repo": "pypi-remote"})
    # With a transport of its own, the client ignores proxies that the
    # environment of whoever runs the tests may name.
    http = Http(new_client(transport=httpx.AsyncHTTPTransport()), retries=0)
    yield Artifactory(cfg, http, layout="packages/")
    await http.aclose()


async def test_a_full_download_reads_the_whole_file(
    server: tuple[Server, int], art: Artifactory
) -> None:
    attempt = await art.fetch(Method.STREAM, KEY, art.file_url(KEY))
    assert attempt == Attempt(200, received=SIZE, size=SIZE)
    request = await server[0].answered()
    assert (request.method, request.sent, request.cut_off) == ("GET", SIZE, False)
    assert (
        request.target == f"/artifactory/api/pypi/pypi-remote/packages/packages/{KEY}"
    )
    assert request.headers["user-agent"] == f"artiwarm/{__version__}"
    # Compressed, the bytes that arrive would not add up to the file's size.
    assert request.headers["accept-encoding"] == "identity"


async def test_a_download_closed_after_the_headers_is_not_received(
    server: tuple[Server, int], art: Artifactory
) -> None:
    attempt = await art.fetch(Method.ABORT, KEY, art.file_url(KEY))
    assert attempt == Attempt(200, size=SIZE)
    request = await server[0].answered()
    # The server found the connection closed long before the end of the file.
    assert request.cut_off
    assert request.sent < SIZE


async def test_a_range_request_brings_one_byte(
    server: tuple[Server, int], art: Artifactory
) -> None:
    attempt = await art.fetch(Method.RANGE, KEY, art.file_url(KEY))
    assert attempt == Attempt(206, received=1, size=SIZE)
    request = await server[0].answered()
    assert request.headers["range"] == "bytes=0-0"
    assert (request.sent, request.cut_off) == (1, False)


async def test_a_server_that_ignores_the_range_is_not_read_either(
    server: tuple[Server, int], art: Artifactory
) -> None:
    server[0].ranges = False
    attempt = await art.fetch(Method.RANGE, KEY, art.file_url(KEY))
    assert attempt == Attempt(200, size=SIZE)
    request = await server[0].answered()
    assert request.cut_off
    assert request.sent < SIZE


async def test_a_head_request_learns_the_size_and_gets_nothing(
    server: tuple[Server, int], art: Artifactory
) -> None:
    attempt = await art.fetch(Method.HEAD, KEY, art.file_url(KEY))
    assert attempt == Attempt(200, size=SIZE)
    request = await server[0].answered()
    assert (request.method, request.sent) == ("HEAD", 0)


async def test_the_sync_api_is_read_to_the_last_progress_mark(
    server: tuple[Server, int], art: Artifactory
) -> None:
    attempt = await art.fetch(Method.SYNC, KEY, art.file_url(KEY))
    assert attempt == Attempt(200, received=MARKS)
    request = await server[0].answered()
    assert request.target == (
        f"/artifactory/api/download/pypi-remote/packages/{KEY}"
        "?content=progress&mark=1048576"
    )


async def test_the_client_carries_on_after_leaving_a_download(
    server: tuple[Server, int], art: Artifactory
) -> None:
    url = art.file_url(KEY)
    assert await art.fetch(Method.ABORT, KEY, url) == Attempt(200, size=SIZE)
    assert await art.fetch(Method.HEAD, KEY, url) == Attempt(200, size=SIZE)
    part = Attempt(206, received=1, size=SIZE)
    assert await art.fetch(Method.RANGE, KEY, url) == part
    whole = Attempt(200, received=SIZE, size=SIZE)
    assert await art.fetch(Method.STREAM, KEY, url) == whole
    answers = [await server[0].answered() for _ in range(4)]
    # In no fixed order: the server may notice the closed connection late.
    assert sorted(request.cut_off for request in answers) == [False, False, False, True]
