# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

import ssl
import sys
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import certifi
import httpx
import pytest
import truststore

from artiwarm import __version__
from artiwarm.http import Http, credentials, new_client, tls_context

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

URL = "https://server.test/thing"


class Server:
    """Answers with the given statuses in turn, then with 200."""

    def __init__(self, *statuses: int, headers: dict[str, str] | None = None) -> None:
        self.statuses = list(statuses)
        self.headers = headers
        self.requests: list[httpx.Request] = []
        self.delays: list[float] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status = self.statuses.pop(0) if self.statuses else 200
        if not status:
            msg = "connection refused"
            raise httpx.ConnectError(msg, request=request)
        return httpx.Response(status, headers=self.headers, text="body")

    async def sleep(self, seconds: float) -> None:
        self.delays.append(seconds)

    @asynccontextmanager
    async def http(self, *, retries: int = 4) -> AsyncGenerator[Http]:
        client = new_client(transport=httpx.MockTransport(self.handle))
        http = Http(client, retries=retries, sleep=self.sleep)
        try:
            yield http
        finally:
            await http.aclose()


async def test_a_passing_failure_is_retried_with_growing_delays() -> None:
    server = Server(503, 502, 504)
    async with server.http() as http:
        response = await http.request("GET", URL)
    assert response.status_code == 200
    assert server.delays == [1.0, 2.0, 4.0]


async def test_the_server_can_say_how_long_to_wait() -> None:
    server = Server(429, headers={"Retry-After": "7"})
    async with server.http() as http:
        await http.request("GET", URL)
    assert server.delays == [7.0]


async def test_the_server_cannot_make_us_wait_for_hours() -> None:
    server = Server(503, headers={"Retry-After": "86400"})
    async with server.http() as http:
        await http.request("GET", URL)
    assert server.delays == [300.0]


async def test_a_retry_after_date_falls_back_to_our_own_delay() -> None:
    server = Server(503, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})
    async with server.http() as http:
        await http.request("GET", URL)
    assert server.delays == [1.0]


async def test_a_failure_that_does_not_pass_is_returned() -> None:
    server = Server(503, 503, 503, 503)
    async with server.http(retries=2) as http:
        response = await http.request("GET", URL)
    assert response.status_code == 503
    assert len(server.requests) == 3


@pytest.mark.parametrize("status", [200, 206, 400, 403, 404, 500])
async def test_other_statuses_are_returned_at_once(status: int) -> None:
    server = Server(status)
    async with server.http() as http:
        response = await http.request("GET", URL)
    assert response.status_code == status
    assert server.delays == []


async def test_a_lost_connection_is_retried() -> None:
    server = Server(0, 0)
    async with server.http() as http:
        response = await http.request("GET", URL)
    assert response.status_code == 200
    assert server.delays == [1.0, 2.0]


async def test_a_connection_that_stays_lost_is_an_error() -> None:
    server = Server(0, 0, 0)
    async with server.http(retries=2) as http:
        with pytest.raises(httpx.ConnectError):
            await http.request("GET", URL)
    assert len(server.requests) == 3


async def test_one_request_can_ask_for_fewer_retries() -> None:
    server = Server(503, 503)
    async with server.http() as http:
        response = await http.request("HEAD", URL, retries=1)
    assert response.status_code == 503
    assert [request.method for request in server.requests] == ["HEAD", "HEAD"]


async def test_headers_are_sent_along() -> None:
    server = Server()
    async with server.http() as http:
        await http.request("GET", URL, headers={"Accept": "text/plain"})
    assert server.requests[0].headers["Accept"] == "text/plain"
    assert server.requests[0].headers["User-Agent"] == f"artiwarm/{__version__}"


async def test_a_stream_is_tried_again_until_there_is_an_answer_to_read() -> None:
    server = Server(503, 0, 429)
    async with (
        server.http() as http,
        http.stream("GET", URL, headers={"Range": "bytes=0-0"}) as response,
    ):
        assert response.status_code == 200
        assert await response.aread() == b"body"
    assert server.delays == [1.0, 2.0, 4.0]
    assert len(server.requests) == 4
    for request in server.requests:
        assert request.url == URL
        assert request.headers["Range"] == "bytes=0-0"


async def test_a_stream_that_stays_refused_yields_the_last_answer() -> None:
    server = Server(503, 503, 503)
    async with server.http(retries=2) as http, http.stream("GET", URL) as response:
        assert response.status_code == 503
    assert len(server.requests) == 3


async def test_one_stream_can_ask_for_fewer_retries() -> None:
    server = Server(503)
    async with (
        server.http() as http,
        http.stream("GET", URL, retries=0) as response,
    ):
        assert response.status_code == 503
    assert len(server.requests) == 1
    assert server.delays == []


async def test_a_stream_whose_connection_stays_lost_is_an_error() -> None:
    server = Server(0, 0, 0)
    async with server.http(retries=2) as http:
        with pytest.raises(httpx.ConnectError):
            async with http.stream("GET", URL):
                pytest.fail("there is no answer to hand over")
    assert len(server.requests) == 3


async def test_a_failure_that_does_not_pass_is_not_streamed_again() -> None:
    server = Server(404)
    async with server.http() as http, http.stream("GET", URL) as response:
        assert response.status_code == 404
    assert len(server.requests) == 1


async def test_a_refused_stream_is_closed_before_the_next_try() -> None:
    events: list[str] = []

    class Body(httpx.AsyncByteStream):
        @override
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"body"

        @override
        async def aclose(self) -> None:
            events.append("closed")

    def handle(_: httpx.Request) -> httpx.Response:
        events.append("sent")
        return httpx.Response(503 if len(events) == 1 else 200, stream=Body())

    async def sleep(_: float) -> None:
        events.append("waited")

    http = Http(new_client(transport=httpx.MockTransport(handle)), sleep=sleep)
    try:
        async with http.stream("GET", URL) as response:
            assert events == ["sent", "closed", "waited", "sent"]
            assert response.status_code == 200
        # Leaving the block closes what it was given, read or not.
        assert events == ["sent", "closed", "waited", "sent", "closed"]
    finally:
        await http.aclose()


async def _authorization(*redirects: str, to: str = URL) -> list[str | None]:
    """Send a request with the environment's credentials; return what arrived.

    The credentials are those of the server that ``URL`` is on.

    Args:
        redirects: Where the answers send the client on to, one after another.
        to: Where the request goes.
    """
    seen: list[str | None] = []
    targets = list(redirects)

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("Authorization"))
        if targets:
            return httpx.Response(302, headers={"Location": targets.pop(0)})
        return httpx.Response(200)

    auth = credentials("https://server.test/artifactory")
    http = Http(new_client(auth=auth, transport=httpx.MockTransport(handle)))
    try:
        await http.request("GET", to)
    finally:
        await http.aclose()
    return seen


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("ARTIFACTORY_TOKEN", "ARTIFACTORY_USER", "ARTIFACTORY_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


async def test_a_token_is_sent_as_a_bearer_token(
    environment: pytest.MonkeyPatch,
) -> None:
    environment.setenv("ARTIFACTORY_TOKEN", "t0ken")
    environment.setenv("ARTIFACTORY_USER", "user")
    environment.setenv("ARTIFACTORY_PASSWORD", "pass")
    assert await _authorization() == ["Bearer t0ken"]


async def test_a_user_and_password_are_sent_as_basic_credentials(
    environment: pytest.MonkeyPatch,
) -> None:
    environment.setenv("ARTIFACTORY_USER", "user")
    environment.setenv("ARTIFACTORY_PASSWORD", "pass")
    assert await _authorization() == ["Basic dXNlcjpwYXNz"]


@pytest.mark.usefixtures("environment")
async def test_without_credentials_the_client_is_anonymous() -> None:
    assert await _authorization() == [None]


async def test_a_user_without_a_password_is_not_sent(
    environment: pytest.MonkeyPatch,
) -> None:
    environment.setenv("ARTIFACTORY_USER", "user")
    assert await _authorization() == [None]


@pytest.mark.parametrize("variable", ["ARTIFACTORY_TOKEN", "ARTIFACTORY_PASSWORD"])
async def test_credentials_do_not_follow_a_redirect_to_another_host(
    environment: pytest.MonkeyPatch, variable: str
) -> None:
    environment.setenv("ARTIFACTORY_USER", "user")
    environment.setenv(variable, "secret")
    seen = await _authorization("https://storage.test/signed")
    assert seen[0] is not None
    assert seen[1:] == [None]


@pytest.mark.parametrize(
    "address",
    [
        "https://files.pythonhosted.test/packages/demo-1.0-py3-none-any.whl",
        # A name that only starts like the server's.
        "https://server.test.elsewhere.test/artifactory/thing",
        # The server's name where a user name goes, and in the path.
        "https://server.test@elsewhere.test/artifactory/thing",
        "https://elsewhere.test/server.test/artifactory/thing",
        # The same name on another port, and without encryption.
        "https://server.test:8443/artifactory/thing",
        "https://server.test:0/artifactory/thing",
        "http://server.test/artifactory/thing",
        "http://server.test:443/artifactory/thing",
    ],
)
@pytest.mark.parametrize("variable", ["ARTIFACTORY_TOKEN", "ARTIFACTORY_PASSWORD"])
async def test_credentials_are_sent_to_no_other_server(
    environment: pytest.MonkeyPatch, variable: str, address: str
) -> None:
    environment.setenv("ARTIFACTORY_USER", "user")
    environment.setenv(variable, "secret")
    assert await _authorization(to=address) == [None]


@pytest.mark.parametrize(
    "address",
    [
        "https://server.test/another/path",
        "https://SERVER.Test/artifactory/thing",
        "HTTPS://server.test:443/artifactory/thing",
    ],
)
async def test_credentials_are_sent_to_their_server_however_it_is_written(
    environment: pytest.MonkeyPatch, address: str
) -> None:
    environment.setenv("ARTIFACTORY_TOKEN", "t0ken")
    assert await _authorization(to=address) == ["Bearer t0ken"]


async def test_a_redirect_back_to_their_server_does_not_bring_credentials_along(
    environment: pytest.MonkeyPatch,
) -> None:
    environment.setenv("ARTIFACTORY_TOKEN", "t0ken")
    seen = await _authorization(URL, to="https://elsewhere.test/thing")
    # What another server answers does not decide who gets them either.
    assert seen == [None, None]


def test_the_system_trust_store_is_used() -> None:
    assert isinstance(tls_context(None), truststore.SSLContext)


def test_a_bundle_is_trusted_on_top_of_the_system_store() -> None:
    context = tls_context(Path(certifi.where()))
    assert isinstance(context, truststore.SSLContext)
    assert context._ctx.get_ca_certs()


def test_a_missing_bundle_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        tls_context(tmp_path / "missing.pem")


def test_a_bundle_without_a_certificate_is_an_error(tmp_path: Path) -> None:
    bundle = tmp_path / "empty.pem"
    bundle.write_text("not a certificate", encoding="utf-8")
    with pytest.raises(ssl.SSLError):
        tls_context(bundle)
