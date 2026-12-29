# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of reading a few members out of remote wheels and sdists."""

import gzip
import io
import tarfile
import zipfile
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Final

import httpx
import pytest
from typing_extensions import override

from artiwarm.archive import (
    KIB,
    ZIP_TAIL,
    _NotDownloadedError,
    _SparseFile,
    read_tar_members,
    read_zip_members,
)
from artiwarm.http import Http, new_client
from tests.fake_pypi import (
    Ranges,
    core_metadata,
    noise,
    sdist,
    serve,
    wheel,
    zip_sdist,
)

WHEEL_URL: Final = "https://files.test/packages/demo-1.0-py3-none-any.whl"
SDIST_URL: Final = "https://files.test/packages/demo-1.0.tar.gz"
ZIP_URL: Final = "https://files.test/packages/demo-1.0.zip"

CORE: Final = core_metadata(
    "demo", "1.0", requires=["idna>=3"], requires_python=">=3.9"
)
PYPROJECT: Final = b'[build-system]\nrequires = ["hatchling"]\n'
METADATA: Final = "demo-1.0.dist-info/METADATA"
MODULE: Final = "demo/__init__.py"
PKG_INFO: Final = "demo-1.0/PKG-INFO"

# A module of this size makes a wheel longer than what the first request asks for.
LONG: Final = 100_000
# The first request, when the size of the file is not known.
TAIL: Final = f"bytes=-{ZIP_TAIL}"


class Pieces(httpx.AsyncByteStream):
    """A response body that goes out a kibibyte at a time.

    Attributes:
        sent: How many bytes went out so far.
    """

    def __init__(self, content: bytes, *, lost_at: int = -1) -> None:
        """Hold the body back until it is read.

        Args:
            content: The whole body.
            lost_at: After how many bytes the connection is lost, if it is.
        """
        self._content = content
        self._lost_at = lost_at
        self.sent = 0

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self._content), KIB):
            if start == self._lost_at:
                msg = "connection lost"
                raise httpx.ReadError(msg)
            piece = self._content[start : start + KIB]
            self.sent += len(piece)
            yield piece


@dataclass(slots=True)
class Server:
    """A server with one file that remembers what it was asked.

    Attributes:
        content: What the file holds.
        ranges: How a request for a part of the file is answered.
        first: Answers to the first requests, in order, in place of the file.
        always: Answers every request after those, in place of the file.
        requests: Every request that arrived, in order.
    """

    content: bytes = b""
    ranges: Ranges = "honoured"
    first: list[httpx.Response] = field(default_factory=list[httpx.Response])
    always: Callable[[httpx.Request], httpx.Response] | None = None
    requests: list[httpx.Request] = field(default_factory=list[httpx.Request])

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.first:
            return self.first.pop(0)
        if self.always is not None:
            return self.always(request)
        return serve(request, self.content, self.ranges)

    @property
    def asked(self) -> list[str | None]:
        """The Range header of each request, None where there was none."""
        return [request.headers.get("Range") for request in self.requests]


@pytest.fixture
def server() -> Server:
    return Server()


@pytest.fixture
async def http(server: Server) -> AsyncGenerator[Http]:
    http = Http(new_client(transport=httpx.MockTransport(server.answer)), retries=0)
    yield http
    await http.aclose()


def unreachable(request: httpx.Request) -> httpx.Response:
    msg = "no route to the server"
    raise httpx.ConnectError(msg, request=request)


def demo_wheel(payload: int = 0, *, metadata_first: bool = False) -> bytes:
    return wheel("demo", "1.0", CORE, payload=payload, metadata_first=metadata_first)


def starts(content: bytes) -> dict[str, int]:
    """Return where each member of a zip file starts."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return {info.filename: info.header_offset for info in archive.infolist()}


def commented(content: bytes, comment: bytes) -> bytes:
    """Return a zip file with a comment written after its directory."""
    buffer = io.BytesIO(content)
    with zipfile.ZipFile(buffer, "a") as archive:
        archive.comment = comment
    return buffer.getvalue()


def scattered(count: int) -> bytes:
    """Build a zip file of small notes that a large member keeps from its end."""
    notes = {
        f"notes/{number}.txt": f"note {number}".encode() for number in range(count)
    }
    return zip_sdist("demo", "1.0", {**notes, "data.bin": noise(LONG)})


def entry(
    name: str, kind: bytes = tarfile.REGTYPE, target: str = ""
) -> tarfile.TarInfo:
    """Describe a member of a tar file: a file, or a folder or link of some kind."""
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = target
    return info


def packed(*members: tuple[tarfile.TarInfo, bytes]) -> bytes:
    """Build a ``.tar.gz`` file of members with exactly the names they are given."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for info, content in members:
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def large_sdist(data: int = 2 * LONG) -> bytes:
    """Build an sdist that starts with its metadata and ends with a setup.cfg."""
    members = {
        "PKG-INFO": CORE,
        "pyproject.toml": PYPROJECT,
        "src/demo/data.bin": noise(data),
        "setup.cfg": b"[metadata]\n",
    }
    return sdist("demo", "1.0", members)


def is_metadata(name: str) -> bool:
    return name.endswith(".dist-info/METADATA")


def is_note(name: str) -> bool:
    return name.endswith(".txt")


def describes(name: str) -> bool:
    return name.endswith(("/PKG-INFO", "/pyproject.toml", "/setup.cfg"))


def everything(_: str) -> bool:
    return True


def never(_: Mapping[str, bytes]) -> bool:
    return False


# -- zip files: how servers answer --------------------------------------------


async def test_the_end_of_a_wheel_is_enough_when_its_metadata_is_written_last(
    server: Server, http: Http
) -> None:
    server.content = demo_wheel(payload=LONG)
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    assert server.asked == [TAIL]


async def test_a_wheel_shorter_than_the_end_asked_for_is_asked_for_by_its_size(
    server: Server, http: Http
) -> None:
    server.content = content = demo_wheel()
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    assert server.asked == [TAIL, f"bytes=0-{len(content) - 1}"]


async def test_parts_of_a_zip_file_are_asked_for_uncompressed(
    server: Server, http: Http
) -> None:
    server.content = demo_wheel()
    await read_zip_members(http, WHEEL_URL, is_metadata)
    encodings = [request.headers["Accept-Encoding"] for request in server.requests]
    assert encodings == ["identity", "identity"]


async def test_a_server_that_ignores_ranges_sends_the_whole_wheel_once(
    server: Server, http: Http
) -> None:
    server.content = demo_wheel(payload=LONG)
    server.ranges = "ignored"
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    assert server.asked == [TAIL]


@pytest.mark.parametrize(("room", "found"), [(0, {METADATA: CORE}), (-1, None)])
async def test_a_whole_file_is_taken_up_to_a_limit(
    server: Server,
    http: Http,
    monkeypatch: pytest.MonkeyPatch,
    room: int,
    found: Mapping[str, bytes] | None,
) -> None:
    server.content = content = demo_wheel(payload=LONG)
    server.ranges = "ignored"
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", len(content) + room)
    assert await read_zip_members(http, WHEEL_URL, is_metadata) == found
    assert len(server.requests) == 1


async def test_a_whole_file_of_unknown_length_is_not_read(
    server: Server, http: Http
) -> None:
    body = Pieces(demo_wheel(payload=LONG))
    server.first.append(httpx.Response(200, stream=body))
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert body.sent == 0
    assert len(server.requests) == 1


async def test_the_first_bytes_sent_for_the_last_ones_still_tell_the_size(
    server: Server, http: Http
) -> None:
    server.content = content = demo_wheel(payload=LONG)
    server.ranges = "suffix-as-prefix"
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    size = len(content)
    assert server.asked == [TAIL, f"bytes={size - ZIP_TAIL}-{size - 1}"]


async def test_the_first_bytes_sent_for_the_last_ones_are_kept(
    server: Server, http: Http
) -> None:
    server.content = content = demo_wheel(payload=3 * LONG, metadata_first=True)
    server.ranges = "suffix-as-prefix"
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    size = len(content)
    assert server.asked == [TAIL, f"bytes={size - ZIP_TAIL}-{size - 1}"]


@pytest.mark.parametrize("payload", [0, LONG])
@pytest.mark.parametrize("ranges", ["one-byte-more", "no-content-range", "forbidden"])
async def test_a_wheel_on_a_server_that_gets_ranges_wrong_cannot_be_read(
    server: Server, http: Http, ranges: Ranges, payload: int
) -> None:
    server.content = demo_wheel(payload=payload)
    server.ranges = ranges
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None


@pytest.mark.parametrize("sent", [ZIP_TAIL - 1, ZIP_TAIL + 1])
async def test_a_part_of_another_length_than_announced_ends_the_reading(
    server: Server, http: Http, sent: int
) -> None:
    content = demo_wheel(payload=LONG)
    size = len(content)
    headers = {"Content-Range": f"bytes {size - ZIP_TAIL}-{size - 1}/{size}"}
    server.first.append(httpx.Response(206, headers=headers, content=content[-sent:]))
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert server.asked == [TAIL]


@pytest.mark.parametrize("headers", [{}, {"Content-Range": "bytes */*"}])
async def test_a_refused_range_that_does_not_tell_the_size_ends_the_reading(
    server: Server, http: Http, headers: dict[str, str]
) -> None:
    server.content = demo_wheel()
    server.first.append(httpx.Response(416, headers=headers))
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert server.asked == [TAIL]


@pytest.mark.parametrize("described", ["bytes 9-8/{size}", "bytes 0-{size}/{size}"])
async def test_an_impossible_part_is_not_read_but_tells_the_size(
    server: Server, http: Http, described: str
) -> None:
    server.content = content = demo_wheel(payload=LONG)
    size = len(content)
    body = Pieces(content)
    headers = {"Content-Range": described.format(size=size)}
    server.first.append(httpx.Response(206, headers=headers, stream=body))
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    assert body.sent == 0
    assert server.asked == [TAIL, f"bytes={size - ZIP_TAIL}-{size - 1}"]


async def test_a_part_longer_than_a_part_may_be_is_not_read_but_tells_the_size(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", LONG)
    server.content = content = demo_wheel(payload=3 * LONG)
    size = len(content)
    body = Pieces(content)
    headers = {"Content-Range": f"bytes 0-{size - 1}/{size}"}
    server.first.append(httpx.Response(206, headers=headers, stream=body))
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    assert body.sent == 0
    assert server.asked == [TAIL, f"bytes={size - ZIP_TAIL}-{size - 1}"]


async def test_a_server_that_always_sends_a_wrong_part_is_not_asked_forever(
    server: Server, http: Http
) -> None:
    content = demo_wheel(payload=LONG)
    headers = {"Content-Range": f"bytes 0-0/{len(content)}"}
    server.always = lambda _: httpx.Response(206, headers=headers, content=b"P")
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert len(server.requests) == 2


async def test_a_server_that_cannot_be_reached_for_a_zip_file_is_an_error(
    server: Server, http: Http
) -> None:
    server.always = unreachable
    with pytest.raises(httpx.HTTPError, match="no route"):
        await read_zip_members(http, WHEEL_URL, is_metadata)


async def test_a_connection_lost_in_the_middle_of_a_part_is_an_error(
    server: Server, http: Http
) -> None:
    content = demo_wheel(payload=LONG)
    size = len(content)
    body = Pieces(content[-ZIP_TAIL:], lost_at=8 * KIB)
    headers = {"Content-Range": f"bytes {size - ZIP_TAIL}-{size - 1}/{size}"}
    server.first.append(httpx.Response(206, headers=headers, stream=body))
    with pytest.raises(httpx.HTTPError, match="connection lost"):
        await read_zip_members(http, WHEEL_URL, is_metadata)
    assert len(server.requests) == 1


# -- zip files: a size that the index told --------------------------------------


@pytest.mark.parametrize("payload", [0, LONG])
@pytest.mark.parametrize("ranges", ["honoured", "ignored", "suffix-as-prefix"])
async def test_with_the_size_known_the_end_is_asked_for_by_its_position(
    server: Server, http: Http, ranges: Ranges, payload: int
) -> None:
    server.content = content = demo_wheel(payload=payload)
    server.ranges = ranges
    size = len(content)
    found = await read_zip_members(http, WHEEL_URL, is_metadata, size)
    assert found == {METADATA: CORE}
    assert server.asked == [f"bytes={max(0, size - ZIP_TAIL)}-{size - 1}"]


@pytest.mark.parametrize("off_by", [-1, 1])
@pytest.mark.parametrize("ranges", ["honoured", "ignored"])
async def test_a_size_that_the_server_does_not_agree_with_ends_the_reading(
    server: Server, http: Http, ranges: Ranges, off_by: int
) -> None:
    server.content = content = demo_wheel(payload=LONG)
    server.ranges = ranges
    found = await read_zip_members(http, WHEEL_URL, is_metadata, len(content) + off_by)
    assert found is None
    assert len(server.requests) == 1


# -- zip files: what is in them -------------------------------------------------


async def test_metadata_at_the_start_of_a_large_wheel_takes_one_more_request(
    server: Server, http: Http
) -> None:
    server.content = content = demo_wheel(payload=3 * LONG, metadata_first=True)
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    assert server.asked == [TAIL, f"bytes=0-{starts(content)[MODULE] - 1}"]


async def test_each_wanted_member_far_from_the_end_takes_a_request_of_its_own(
    server: Server, http: Http
) -> None:
    members = {
        "PKG-INFO": CORE,
        "src/demo.py": noise(LONG),
        "pyproject.toml": PYPROJECT,
        "tests/data.bin": noise(LONG),
    }
    server.content = content = zip_sdist("demo", "1.0", members)
    found = await read_zip_members(http, ZIP_URL, describes)
    assert found == {PKG_INFO: CORE, "demo-1.0/pyproject.toml": PYPROJECT}
    at = starts(content)
    assert server.asked == [
        TAIL,
        f"bytes=0-{at['demo-1.0/src/demo.py'] - 1}",
        f"bytes={at['demo-1.0/pyproject.toml']}-{at['demo-1.0/tests/data.bin'] - 1}",
    ]


async def test_a_large_member_is_read_whole(server: Server, http: Http) -> None:
    server.content = demo_wheel(payload=3 * LONG)
    found = await read_zip_members(http, WHEEL_URL, lambda name: name == MODULE)
    assert found == {MODULE: noise(3 * LONG)}


async def test_a_member_larger_than_a_part_may_be_is_not_asked_for(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", LONG)
    server.content = demo_wheel(payload=3 * LONG)
    found = await read_zip_members(http, WHEEL_URL, lambda name: name == MODULE)
    assert found is None
    assert server.asked == [TAIL]


async def test_a_zip_file_without_a_wanted_member_gives_no_members(
    server: Server, http: Http
) -> None:
    server.content = demo_wheel(payload=3 * LONG, metadata_first=True)
    assert await read_zip_members(http, WHEEL_URL, lambda _: False) == {}
    assert server.asked == [TAIL]


@pytest.mark.parametrize(
    "content",
    [b"", noise(1_000), noise(LONG), sdist("demo", "1.0", {"PKG-INFO": CORE})],
    ids=["empty", "short", "long", "sdist"],
)
async def test_a_file_that_is_not_a_zip_file_cannot_be_read(
    server: Server, http: Http, content: bytes
) -> None:
    server.content = content
    assert await read_zip_members(http, WHEEL_URL, everything) is None


@pytest.mark.parametrize("length", [20, 65_535])
async def test_a_comment_at_the_end_of_a_zip_file_is_read_past(
    server: Server, http: Http, length: int
) -> None:
    server.content = content = commented(demo_wheel(payload=LONG), b"#" * length)
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == {METADATA: CORE}
    found = await read_zip_members(http, WHEEL_URL, is_metadata, len(content))
    assert found == {METADATA: CORE}


async def test_a_directory_longer_than_the_end_asked_for_takes_one_more_request(
    server: Server, http: Http
) -> None:
    modules = {f"src/demo/module_{number}.py": b"" for number in range(2_000)}
    server.content = content = zip_sdist("demo", "1.0", {**modules, "PKG-INFO": CORE})
    found = await read_zip_members(http, ZIP_URL, describes)
    assert found == {PKG_INFO: CORE}
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        directory = archive.start_dir
    assert len(content) - directory > ZIP_TAIL
    assert server.asked == [
        TAIL,
        f"bytes={directory}-{len(content) - 1}",
        f"bytes={starts(content)[PKG_INFO]}-{directory - 1}",
    ]


async def test_as_many_members_are_read_as_there_are_requests_left_for(
    server: Server, http: Http
) -> None:
    server.content = scattered(5)
    found = await read_zip_members(http, ZIP_URL, is_note)
    assert found == {
        f"demo-1.0/notes/{number}.txt": f"note {number}".encode() for number in range(5)
    }
    assert len(server.requests) == 6


async def test_a_zip_file_that_takes_too_many_requests_is_given_up_on(
    server: Server, http: Http
) -> None:
    server.content = scattered(12)
    assert await read_zip_members(http, ZIP_URL, is_note) is None
    assert len(server.requests) <= 7


# -- tar files ------------------------------------------------------------------


async def test_the_wanted_members_of_an_sdist_are_read_from_one_download(
    server: Server, http: Http
) -> None:
    server.content = large_sdist()
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == {
        PKG_INFO: CORE,
        "demo-1.0/pyproject.toml": PYPROJECT,
        "demo-1.0/setup.cfg": b"[metadata]\n",
    }
    assert server.asked == [None]
    assert server.requests[0].headers["Accept-Encoding"] == "identity"


async def test_members_written_relative_to_here_are_named_plainly(
    server: Server, http: Http
) -> None:
    server.content = packed((entry("./demo-1.0/PKG-INFO"), CORE))
    seen: list[str] = []

    def select(name: str) -> bool:
        seen.append(name)
        return True

    found = await read_tar_members(http, SDIST_URL, select, never)
    assert found == {PKG_INFO: CORE}
    assert seen == ["./demo-1.0/PKG-INFO"]


async def test_the_download_of_an_sdist_stops_once_enough_was_found(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive._TAR_FIRST_LOOK", 4 * KIB)
    content = large_sdist()
    body = Pieces(content)
    server.first.append(httpx.Response(200, stream=body))
    found = await read_tar_members(
        http, SDIST_URL, describes, lambda members: len(members) == 2
    )
    assert found == {PKG_INFO: CORE, "demo-1.0/pyproject.toml": PYPROJECT}
    assert body.sent == 4 * KIB
    assert len(content) > 2 * LONG


async def test_an_sdist_is_first_looked_into_after_a_quarter_of_a_mebibyte(
    server: Server, http: Http
) -> None:
    body = Pieces(large_sdist(6 * LONG))
    server.first.append(httpx.Response(200, stream=body))
    found = await read_tar_members(http, SDIST_URL, describes, lambda _: True)
    assert found == {PKG_INFO: CORE, "demo-1.0/pyproject.toml": PYPROJECT}
    assert body.sent == 256 * KIB


async def test_an_sdist_is_read_to_its_end_when_nothing_is_enough(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive._TAR_FIRST_LOOK", KIB)
    content = large_sdist()
    body = Pieces(content)
    server.first.append(httpx.Response(200, stream=body))
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found is not None
    assert found["demo-1.0/setup.cfg"] == b"[metadata]\n"
    assert body.sent == len(content)


async def test_an_sdist_is_looked_into_after_ever_longer_stretches(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive._TAR_FIRST_LOOK", KIB)
    body = Pieces(large_sdist())
    server.first.append(httpx.Response(200, stream=body))
    looks: list[int] = []

    def look(_: Mapping[str, bytes]) -> bool:
        looks.append(body.sent)
        return False

    await read_tar_members(http, SDIST_URL, describes, look)
    assert looks == [KIB, 4 * KIB, 16 * KIB, 64 * KIB]


async def test_the_download_of_an_sdist_stops_at_the_limit_for_a_whole_file(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive._TAR_FIRST_LOOK", KIB)
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 4 * KIB)
    body = Pieces(large_sdist())
    server.first.append(httpx.Response(200, stream=body))
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == {PKG_INFO: CORE, "demo-1.0/pyproject.toml": PYPROJECT}
    assert body.sent == 4 * KIB


@pytest.mark.parametrize("status", [206, 403, 404, 500])
async def test_an_sdist_that_the_server_does_not_send_cannot_be_read(
    server: Server, http: Http, status: int
) -> None:
    server.first.append(httpx.Response(status, content=large_sdist()))
    assert await read_tar_members(http, SDIST_URL, everything, never) is None
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "content",
    [b"", noise(1_000), gzip.compress(noise(1_000)), demo_wheel()],
    ids=["empty", "noise", "compressed noise", "wheel"],
)
async def test_a_file_that_is_not_a_tar_file_has_no_members(
    server: Server, http: Http, content: bytes
) -> None:
    server.content = content
    assert await read_tar_members(http, SDIST_URL, everything, never) == {}


async def test_an_sdist_that_is_cut_off_gives_the_members_that_are_whole(
    server: Server, http: Http
) -> None:
    content = large_sdist()
    server.content = content[: len(content) // 2]
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == {PKG_INFO: CORE, "demo-1.0/pyproject.toml": PYPROJECT}


async def test_members_of_an_sdist_larger_than_a_part_may_be_are_left_out(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    members = {"fits": noise(1_000), "large": noise(1_001), "PKG-INFO": CORE}
    server.content = sdist("demo", "1.0", members)
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == {"demo-1.0/fits": noise(1_000), PKG_INFO: CORE}


async def test_folders_and_links_in_an_sdist_are_not_members_to_read(
    server: Server, http: Http
) -> None:
    server.content = packed(
        (entry("demo-1.0", tarfile.DIRTYPE), b""),
        (entry(PKG_INFO), CORE),
        (entry("demo-1.0/soft", tarfile.SYMTYPE, "PKG-INFO"), b""),
        (entry("demo-1.0/hard", tarfile.LNKTYPE, PKG_INFO), b""),
    )
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == {PKG_INFO: CORE}


async def test_a_server_that_cannot_be_reached_for_an_sdist_is_an_error(
    server: Server, http: Http
) -> None:
    server.always = unreachable
    with pytest.raises(httpx.HTTPError, match="no route"):
        await read_tar_members(http, SDIST_URL, everything, never)


async def test_a_connection_lost_in_the_middle_of_an_sdist_is_an_error(
    server: Server, http: Http
) -> None:
    body = Pieces(large_sdist(), lost_at=8 * KIB)
    server.first.append(httpx.Response(200, stream=body))
    with pytest.raises(httpx.HTTPError, match="connection lost"):
        await read_tar_members(http, SDIST_URL, everything, never)
    assert body.sent == 8 * KIB


# -- a file of which only parts are there ---------------------------------------


def test_a_part_that_is_present_is_read_from_where_the_file_stands() -> None:
    file = _SparseFile(100)
    file.add(0, b"ab")
    file.add(40, b"0123456789")
    assert file.seekable()
    assert file.seek(42) == 42
    assert file.read(3) == b"234"
    assert file.tell() == 45
    assert file.read(5) == b"56789"


def test_reading_a_part_that_is_not_present_says_which_part_is_missing() -> None:
    file = _SparseFile(100)
    file.add(40, b"0123456789")
    file.seek(45)
    with pytest.raises(_NotDownloadedError) as missing:
        file.read(10)
    assert (missing.value.start, missing.value.end) == (45, 55)
    assert file.tell() == 45


def test_reading_without_a_length_reads_to_the_end_of_the_file() -> None:
    file = _SparseFile(100)
    file.add(90, b"0123456789")
    file.seek(96)
    assert file.read() == b"6789"
    file.seek(50)
    with pytest.raises(_NotDownloadedError) as missing:
        file.read()
    assert (missing.value.start, missing.value.end) == (50, 100)


def test_reading_past_the_end_of_the_file_gives_what_is_left_and_then_nothing() -> None:
    file = _SparseFile(10)
    file.add(0, b"0123456789")
    file.seek(8)
    assert file.read(100) == b"89"
    assert file.read(100) == b""
    assert file.read() == b""
    assert file.seek(25) == 25
    assert file.read(1) == b""


@pytest.mark.parametrize(
    ("offset", "whence", "position"),
    [
        (30, io.SEEK_SET, 30),
        (-1, io.SEEK_SET, 0),
        (5, io.SEEK_CUR, 45),
        (-5, io.SEEK_CUR, 35),
        (-50, io.SEEK_CUR, 0),
        (0, io.SEEK_END, 100),
        (-22, io.SEEK_END, 78),
        (-200, io.SEEK_END, 0),
    ],
)
def test_the_position_is_set_from_the_start_from_where_it_is_or_from_the_end(
    offset: int, whence: int, position: int
) -> None:
    file = _SparseFile(100)
    file.seek(40)
    assert file.seek(offset, whence) == position
    assert file.tell() == position


def test_a_part_is_present_only_when_one_download_holds_all_of_it() -> None:
    file = _SparseFile(100)
    file.add(10, b"0123456789")
    file.add(20, b"0123456789")
    assert file.has(10, 20)
    assert file.has(22, 25)
    assert not file.has(9, 12)
    assert not file.has(15, 25)
    assert not file.has(25, 31)
