# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of reading a few members out of remote wheels and sdists."""

import bz2
import gzip
import io
import lzma
import tarfile
import tracemalloc
import zipfile
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Final

import httpx
import pytest
from typing_extensions import override

from artiwarm.archive import (
    KIB,
    MIB,
    PART_LIMIT,
    WHOLE_FILE_LIMIT,
    ZIP_TAIL,
    Members,
    Patience,
    _Downloaded,
    _NotDownloadedError,
    _SparseFile,
    read_tar_members,
    read_zip_members,
)
from artiwarm.http import READ_TIMEOUT, Http, new_client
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

PYPROJECT_NAME: Final = "demo-1.0/pyproject.toml"
SETUP_CFG: Final = "demo-1.0/setup.cfg"

# A module of this size makes a wheel longer than what the first request asks for.
LONG: Final = 100_000
# The first request, when the size of the file is not known.
TAIL: Final = f"bytes=-{ZIP_TAIL}"
# Where fields start in the entry that the directory of a zip file has for a member.
NEEDED_VERSION: Final = 6
FLAGS: Final = 8
METHOD: Final = 10
UNPACKED_SIZE: Final = 24
NAME: Final = 46
# How long the header is that stands before the name and the data of a member.
MEMBER_HEADER: Final = 30
# The number of the method zstd in a zip file. Python knows it from 3.14 on.
ZSTD: Final = 93

# Members of an archive in their order, and those that are kept of them when no
# more than 2500 bytes may be: the third just fits, and the fourth ends it.
SIZES: Final = {
    "first": bytes(1_000),
    "second": bytes(1_000),
    "third": bytes(500),
    "fourth": bytes(2),
    "fifth": b"",
}
KEPT: Final = {f"demo-1.0/{name}": SIZES[name] for name in ("first", "second", "third")}
# The same with a member in between that is too large to be kept by itself
# when no member may have more than 1000 bytes. It is also larger than the
# room that is left when it comes, and the same three are kept all the same.
MIXED: Final = {
    "first": bytes(1_000),
    "large": bytes(1_600),
    "second": bytes(1_000),
    "third": bytes(500),
    "fourth": bytes(2),
    "fifth": b"",
}

# How a tar file is compressed as a whole. bz2 packs blocks of 100 kB here, so
# that half of a file of some size holds whole blocks.
PACKED_AS: Final[Mapping[str, Callable[[bytes], bytes]]] = {
    "tar": bytes,
    "gz": gzip.compress,
    "bz2": lambda data: bz2.compress(data, 1),
    "xz": lzma.compress,
}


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
            return unread(self.first.pop(0))
        if self.always is not None:
            return unread(self.always(request))
        return unread(serve(request, self.content, self.ranges))

    @property
    def asked(self) -> list[str | None]:
        """The Range header of each request, None where there was none."""
        return [request.headers.get("Range") for request in self.requests]


def unread(response: httpx.Response) -> httpx.Response:
    """Return an answer whose body is still to be read, as a server's is.

    httpx reads the body of a response that a test makes from bytes at once,
    and such a body cannot be read again as it was sent.
    """
    if not response.is_stream_consumed:
        return response
    body = httpx.ByteStream(response.content)
    return httpx.Response(response.status_code, headers=response.headers, stream=body)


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


def wheel_packed(packing: int) -> bytes:
    """Build a wheel whose members are all packed in one way."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", packing) as archive:
        archive.writestr(METADATA, CORE)
        archive.writestr(MODULE, b"")
    return buffer.getvalue()


def entry_at(content: bytes | bytearray, name: str) -> int:
    """Return where the directory of a zip file has its entry for a member."""
    return content.rindex(name.encode()) - NAME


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


def packed(
    *members: tuple[tarfile.TarInfo, bytes],
    how: str = "gz",
    layout: int = tarfile.DEFAULT_FORMAT,
) -> bytes:
    """Build a tar file of members with exactly the names they are given.

    Args:
        *members: Each member and its content, in the order they are stored.
        how: How the file is compressed, one of ``PACKED_AS``.
        layout: The tar format, which decides how a long name is written.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:", format=layout) as archive:
        for info, content in members:
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return PACKED_AS[how](buffer.getvalue())


def large_sdist(data: int = 2 * LONG, how: str = "gz") -> bytes:
    """Build an sdist that starts with its metadata and ends with a setup.cfg."""
    return packed(
        (entry(PKG_INFO), CORE),
        (entry(PYPROJECT_NAME), PYPROJECT),
        (entry("demo-1.0/src/demo/data.bin"), noise(data)),
        (entry(SETUP_CFG), b"[metadata]\n"),
        how=how,
    )


def whole(members: Mapping[str, bytes]) -> Members:
    """Return what reading an archive gives when all that was wanted was read."""
    return Members(members, frozenset(), cut_off=False)


def cut_off(members: Mapping[str, bytes]) -> Members:
    """Return what reading a tar file gives that was not seen to its end."""
    return Members(members, frozenset(), cut_off=True)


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
    assert found == whole({METADATA: CORE})
    assert server.asked == [TAIL]


async def test_a_wheel_shorter_than_the_end_asked_for_is_asked_for_by_its_size(
    server: Server, http: Http
) -> None:
    server.content = content = demo_wheel()
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == whole({METADATA: CORE})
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
    assert found == whole({METADATA: CORE})
    assert server.asked == [TAIL]


@pytest.mark.parametrize(
    ("room", "found"), [(0, Members({METADATA: CORE})), (-1, None)]
)
async def test_a_whole_file_is_taken_up_to_a_limit(
    server: Server,
    http: Http,
    monkeypatch: pytest.MonkeyPatch,
    room: int,
    found: Members | None,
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
    assert found == whole({METADATA: CORE})
    size = len(content)
    assert server.asked == [TAIL, f"bytes={size - ZIP_TAIL}-{size - 1}"]


async def test_the_first_bytes_sent_for_the_last_ones_are_kept(
    server: Server, http: Http
) -> None:
    server.content = content = demo_wheel(payload=3 * LONG, metadata_first=True)
    server.ranges = "suffix-as-prefix"
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == whole({METADATA: CORE})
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


async def test_a_part_that_goes_on_beyond_what_was_announced_is_not_read_to_its_end(
    server: Server, http: Http
) -> None:
    size = len(demo_wheel(payload=LONG))
    body = Pieces(noise(10 * ZIP_TAIL))
    headers = {"Content-Range": f"bytes {size - ZIP_TAIL}-{size - 1}/{size}"}
    server.first.append(httpx.Response(206, headers=headers, stream=body))
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert body.sent == ZIP_TAIL + KIB
    assert server.asked == [TAIL]


async def test_a_whole_file_is_read_as_far_as_its_announced_length_and_no_further(
    server: Server, http: Http
) -> None:
    content = demo_wheel(payload=LONG)
    size = len(content)
    body = Pieces(content + noise(10 * LONG))
    server.first.append(
        httpx.Response(200, headers={"Content-Length": str(size)}, stream=body)
    )
    # With the size known, a whole file of another size would not be taken.
    found = await read_zip_members(http, WHEEL_URL, is_metadata, size)
    assert found == whole({METADATA: CORE})
    assert size <= body.sent < size + KIB
    assert len(server.requests) == 1


async def test_a_part_is_taken_as_it_was_sent_whatever_the_server_calls_its_encoding(
    server: Server, http: Http
) -> None:
    content = demo_wheel(payload=LONG)
    size = len(content)
    headers = {
        "Content-Range": f"bytes {size - ZIP_TAIL}-{size - 1}/{size}",
        "Content-Encoding": "gzip",
    }
    body = Pieces(content[-ZIP_TAIL:])
    server.first.append(httpx.Response(206, headers=headers, stream=body))
    assert await read_zip_members(http, WHEEL_URL, is_metadata) == whole(
        {METADATA: CORE}
    )


@pytest.mark.parametrize(
    ("status", "described"),
    [(206, "bytes 0-9/100 x"), (206, "x bytes 0-9/100"), (416, "bytes */100 x")],
)
async def test_a_description_of_the_part_with_more_text_around_it_is_not_believed(
    server: Server, http: Http, status: int, described: str
) -> None:
    headers = {"Content-Range": described}
    server.first.append(httpx.Response(status, headers=headers, content=b"0123456789"))
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert server.asked == [TAIL]


@pytest.mark.parametrize(
    ("status", "described"),
    [
        (206, "bytes {long}-9/100"),
        (206, "bytes 0-{long}/100"),
        (206, "bytes 0-9/{long}"),
        (416, "bytes */{long}"),
    ],
)
async def test_a_description_of_the_part_in_numbers_too_long_to_read_is_not_believed(
    server: Server, http: Http, status: int, described: str
) -> None:
    headers = {"Content-Range": described.format(long="1" * 5000)}
    server.first.append(httpx.Response(status, headers=headers, content=b"0123456789"))
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert server.asked == [TAIL]


@pytest.mark.parametrize(
    ("status", "described"),
    [(206, "bytes {first}-{last}/{size}"), (416, "bytes */{size}")],
)
async def test_a_file_may_be_as_long_as_nineteen_digits_say(
    server: Server, http: Http, status: int, described: str
) -> None:
    size = 10**19 - 1
    headers = {
        "Content-Range": described.format(first=size - 10, last=size - 1, size=size)
    }
    server.first.append(httpx.Response(status, headers=headers, content=b"0123456789"))
    server.first.append(httpx.Response(404))
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert server.asked == [TAIL, f"bytes={size - ZIP_TAIL}-{size - 1}"]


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
    assert found == whole({METADATA: CORE})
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
    assert found == whole({METADATA: CORE})
    assert body.sent == 0
    assert server.asked == [TAIL, f"bytes={size - ZIP_TAIL}-{size - 1}"]


async def test_a_part_as_long_as_a_part_may_be_is_read(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", ZIP_TAIL)
    server.content = demo_wheel(payload=LONG)
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == whole({METADATA: CORE})
    assert server.asked == [TAIL]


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


@pytest.mark.parametrize(("read_timeout", "waited"), [(None, READ_TIMEOUT), (7.5, 7.5)])
async def test_every_request_for_a_part_waits_as_long_as_the_caller_says(
    server: Server, http: Http, read_timeout: float | None, waited: float
) -> None:
    server.content = demo_wheel(payload=3 * LONG, metadata_first=True)
    found = await read_zip_members(
        http, WHEEL_URL, is_metadata, patience=Patience(read_timeout)
    )
    assert found == whole({METADATA: CORE})
    patience = [request.extensions["timeout"]["read"] for request in server.requests]
    assert patience == [waited, waited]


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
    assert found == whole({METADATA: CORE})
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
    assert found == whole({METADATA: CORE})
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
    assert found == whole({PKG_INFO: CORE, "demo-1.0/pyproject.toml": PYPROJECT})
    at = starts(content)
    assert server.asked == [
        TAIL,
        f"bytes=0-{at['demo-1.0/src/demo.py'] - 1}",
        f"bytes={at['demo-1.0/pyproject.toml']}-{at['demo-1.0/tests/data.bin'] - 1}",
    ]


async def test_a_large_member_is_read_whole(server: Server, http: Http) -> None:
    server.content = demo_wheel(payload=3 * LONG)
    found = await read_zip_members(http, WHEEL_URL, lambda name: name == MODULE)
    assert found == whole({MODULE: noise(3 * LONG)})


@pytest.mark.parametrize(
    ("room", "found_with_requests"),
    [(0, (Members({"demo-1.0/src/demo.py": noise(LONG)}), 2)), (-1, (None, 1))],
)
async def test_a_member_is_asked_for_when_it_is_no_longer_than_a_part_may_be(
    server: Server,
    http: Http,
    monkeypatch: pytest.MonkeyPatch,
    room: int,
    found_with_requests: tuple[Members | None, int],
) -> None:
    members = {"src/demo.py": noise(LONG), "tests/data.bin": noise(LONG)}
    server.content = content = zip_sdist("demo", "1.0", members)
    # A member lasts from its header to that of the next one.
    length = starts(content)["demo-1.0/tests/data.bin"]
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", length + room)
    found = await read_zip_members(http, ZIP_URL, lambda name: "src" in name)
    assert (found, len(server.requests)) == found_with_requests


@pytest.mark.parametrize(
    "packing", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED], ids=["stored", "deflated"]
)
async def test_a_member_is_read_whether_it_is_stored_or_deflated(
    server: Server, http: Http, packing: int
) -> None:
    server.content = wheel_packed(packing)
    assert await read_zip_members(http, WHEEL_URL, is_metadata) == whole(
        {METADATA: CORE}
    )


@pytest.mark.parametrize(("room", "left_out"), [(0, False), (-1, True)])
async def test_a_member_that_unpacks_to_more_than_a_part_may_hold_is_left_out(
    server: Server,
    http: Http,
    monkeypatch: pytest.MonkeyPatch,
    room: int,
    *,
    left_out: bool,
) -> None:
    blank = bytes(LONG)
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", LONG + room)
    members = {"blank.bin": blank, "PKG-INFO": CORE}
    server.content = zip_sdist("demo", "1.0", members)
    found = await read_zip_members(http, ZIP_URL, everything)
    if left_out:
        # It is named, and what comes after it is read all the same.
        assert found == Members({PKG_INFO: CORE}, frozenset({"demo-1.0/blank.bin"}))
    else:
        assert found == whole({"demo-1.0/blank.bin": blank, PKG_INFO: CORE})


async def test_of_the_members_of_a_zip_file_no_more_is_kept_than_of_a_whole_file(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 2_500)
    server.content = zip_sdist("demo", "1.0", SIZES)
    found = await read_zip_members(http, ZIP_URL, everything)
    # The directory lists what follows the member that was one too many, so
    # the fifth is named too, though by itself it would still fit.
    assert found == Members(KEPT, frozenset({"demo-1.0/fourth", "demo-1.0/fifth"}))


async def test_a_zip_member_too_large_by_itself_does_not_end_the_keeping(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 2_500)
    server.content = zip_sdist("demo", "1.0", MIXED)
    found = await read_zip_members(http, ZIP_URL, everything)
    assert found == Members(
        KEPT, frozenset({"demo-1.0/large", "demo-1.0/fourth", "demo-1.0/fifth"})
    )


async def test_a_zip_member_that_is_not_wanted_is_not_named_whatever_its_size(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 2_500)
    members = {"data.bin": bytes(3_000), "PKG-INFO": CORE, "more.bin": bytes(1_001)}
    server.content = zip_sdist("demo", "1.0", members)
    found = await read_zip_members(http, ZIP_URL, describes)
    assert found == whole({PKG_INFO: CORE})


async def test_a_zip_member_that_is_left_out_is_not_asked_for(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", LONG)
    members = {"PKG-INFO": noise(LONG + 1), "src/demo.py": noise(LONG)}
    server.content = zip_sdist("demo", "1.0", members)
    found = await read_zip_members(http, ZIP_URL, describes)
    assert found == Members({}, frozenset({PKG_INFO}))
    assert server.asked == [TAIL]


@pytest.mark.parametrize(
    ("part_limit", "whole_file_limit"),
    [(1_000, 32 * MIB), (8 * MIB, 1_000)],
    ids=["too large by itself", "after one that found no room"],
)
async def test_a_zip_member_that_is_left_out_may_be_packed_in_any_way(
    server: Server,
    http: Http,
    monkeypatch: pytest.MonkeyPatch,
    part_limit: int,
    whole_file_limit: int,
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", part_limit)
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", whole_file_limit)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(PKG_INFO, CORE, zipfile.ZIP_DEFLATED)
        archive.writestr("demo-1.0/first", bytes(1_001), zipfile.ZIP_BZIP2)
        archive.writestr("demo-1.0/second", bytes(1_001), zipfile.ZIP_LZMA)
    server.content = buffer.getvalue()
    found = await read_zip_members(http, ZIP_URL, everything)
    # Read, either would make the file one that cannot be read.
    assert found == Members(
        {PKG_INFO: CORE}, frozenset({"demo-1.0/first", "demo-1.0/second"})
    )


@pytest.mark.parametrize("left_out_first", [True, False])
async def test_a_name_that_a_zip_file_holds_twice_can_be_both_read_and_left_out(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch, *, left_out_first: bool
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    first, second = (bytes(1_001), CORE) if left_out_first else (CORE, bytes(1_001))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(PKG_INFO, first)
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr(PKG_INFO, second)
    server.content = buffer.getvalue()
    found = await read_zip_members(http, ZIP_URL, describes)
    assert found == Members({PKG_INFO: CORE}, frozenset({PKG_INFO}))


async def test_a_zip_file_without_a_wanted_member_gives_no_members(
    server: Server, http: Http
) -> None:
    server.content = demo_wheel(payload=3 * LONG, metadata_first=True)
    assert await read_zip_members(http, WHEEL_URL, lambda _: False) == whole({})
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


@pytest.mark.parametrize(
    "damage",
    [
        {NEEDED_VERSION: b"\x40"},
        {FLAGS: b"\x01"},
        {METHOD: b"\x63"},
        {FLAGS + 1: b"\x08", NAME: b"\xff"},
    ],
    ids=["format 6.4", "encrypted", "compression 99", "name not UTF-8 as stated"],
)
async def test_a_zip_file_with_an_entry_that_python_does_not_read_cannot_be_read(
    server: Server, http: Http, damage: Mapping[int, bytes]
) -> None:
    content = bytearray(demo_wheel())
    start = entry_at(content, METADATA)
    for field_at, value in damage.items():
        content[start + field_at : start + field_at + len(value)] = value
    server.content = bytes(content)
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None


@pytest.mark.parametrize(
    ("packing", "packed_from"),
    [(zipfile.ZIP_STORED, 0), (zipfile.ZIP_DEFLATED, 0), (zipfile.ZIP_LZMA, 9)],
    ids=["stored", "deflated", "LZMA"],
)
async def test_a_zip_file_with_damaged_data_in_a_wanted_member_cannot_be_read(
    server: Server, http: Http, packing: int, packed_from: int
) -> None:
    content = bytearray(wheel_packed(packing))
    # LZMA first says in nine bytes how it packed what follows.
    data_at = MEMBER_HEADER + len(METADATA) + packed_from
    content[data_at : data_at + 4] = b"\xff\xff\xff\xff"
    server.content = bytes(content)
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert await read_zip_members(http, WHEEL_URL, lambda _: False) == whole({})


@pytest.mark.parametrize(
    ("packing", "method"),
    [
        (zipfile.ZIP_BZIP2, zipfile.ZIP_BZIP2),
        (zipfile.ZIP_LZMA, zipfile.ZIP_LZMA),
        (zipfile.ZIP_DEFLATED, ZSTD),
    ],
    ids=["bz2", "LZMA", "zstd"],
)
async def test_a_wanted_member_that_is_neither_stored_nor_deflated_is_not_unpacked(
    server: Server, http: Http, packing: int, method: int
) -> None:
    content = bytearray(wheel_packed(packing))
    # Not every Python packs with zstd, so for it the directory only says so.
    content[entry_at(content, METADATA) + METHOD] = method
    server.content = bytes(content)
    assert await read_zip_members(http, WHEEL_URL, is_metadata) is None
    assert await read_zip_members(http, WHEEL_URL, lambda _: False) == whole({})


async def test_a_member_that_holds_more_than_it_states_is_not_unpacked_in_full(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", LONG)
    content = bytearray(wheel("demo", "1.0", bytes(16 * MIB)))
    size_at = entry_at(content, METADATA) + UNPACKED_SIZE
    content[size_at : size_at + 4] = (100).to_bytes(4, "little")
    server.content = bytes(content)
    tracemalloc.start()
    try:
        found = await read_zip_members(http, WHEEL_URL, is_metadata)
        _, most_in_use = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert found is None
    assert most_in_use < MIB


@pytest.mark.parametrize("length", [20, 65_535])
async def test_a_comment_at_the_end_of_a_zip_file_is_read_past(
    server: Server, http: Http, length: int
) -> None:
    server.content = content = commented(demo_wheel(payload=LONG), b"#" * length)
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == whole({METADATA: CORE})
    found = await read_zip_members(http, WHEEL_URL, is_metadata, len(content))
    assert found == whole({METADATA: CORE})


async def test_a_directory_longer_than_the_end_asked_for_takes_one_more_request(
    server: Server, http: Http
) -> None:
    modules = {f"src/demo/module_{number}.py": b"" for number in range(2_000)}
    server.content = content = zip_sdist("demo", "1.0", {**modules, "PKG-INFO": CORE})
    found = await read_zip_members(http, ZIP_URL, describes)
    assert found == whole({PKG_INFO: CORE})
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        directory = archive.start_dir
    assert len(content) - directory > ZIP_TAIL
    assert server.asked == [
        TAIL,
        f"bytes={directory}-{len(content) - 1}",
        f"bytes={starts(content)[PKG_INFO]}-{directory - 1}",
    ]


async def test_members_are_found_by_where_they_are_and_not_by_where_they_are_listed(
    server: Server, http: Http
) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(PKG_INFO, CORE)
        archive.writestr("demo-1.0/src/demo.py", noise(LONG))
        archive.writestr(PYPROJECT_NAME, PYPROJECT)
        archive.writestr("demo-1.0/tests/data.bin", noise(LONG))
        archive.filelist.reverse()
    server.content = content = buffer.getvalue()
    found = await read_zip_members(http, ZIP_URL, describes)
    assert found == whole({PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT})
    at = starts(content)
    assert list(at) == [
        "demo-1.0/tests/data.bin",
        PYPROJECT_NAME,
        "demo-1.0/src/demo.py",
        PKG_INFO,
    ]
    assert server.asked == [
        TAIL,
        f"bytes=0-{at['demo-1.0/src/demo.py'] - 1}",
        f"bytes={at[PYPROJECT_NAME]}-{at['demo-1.0/tests/data.bin'] - 1}",
    ]


@pytest.mark.parametrize("size_known", [False, True])
async def test_a_zip_file_with_the_long_form_of_its_end_is_read(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch, *, size_known: bool
) -> None:
    with monkeypatch.context() as writing:
        # zipfile then writes the form that a file with very many members needs.
        writing.setattr("zipfile.ZIP_FILECOUNT_LIMIT", 1)
        server.content = content = demo_wheel(payload=LONG)
    assert b"PK\x06\x06" in content
    size = len(content) if size_known else 0
    found = await read_zip_members(http, WHEEL_URL, is_metadata, size)
    assert found == whole({METADATA: CORE})
    assert len(server.requests) == 1


async def test_a_zip_file_with_other_bytes_in_front_of_it_is_read(
    server: Server, http: Http
) -> None:
    front = b"#!/usr/bin/env python\n" + noise(5_000)
    wheel_alone = demo_wheel(payload=3 * LONG, metadata_first=True)
    server.content = front + wheel_alone
    found = await read_zip_members(http, WHEEL_URL, is_metadata)
    assert found == whole({METADATA: CORE})
    module_at = len(front) + starts(wheel_alone)[MODULE]
    assert server.asked == [TAIL, f"bytes={len(front)}-{module_at - 1}"]


@pytest.mark.parametrize("size_known", [False, True])
async def test_as_many_members_are_read_as_there_are_requests_left_for(
    server: Server, http: Http, *, size_known: bool
) -> None:
    server.content = content = scattered(5)
    size = len(content) if size_known else 0
    found = await read_zip_members(http, ZIP_URL, is_note, size)
    assert found == whole(
        {
            f"demo-1.0/notes/{number}.txt": f"note {number}".encode()
            for number in range(5)
        }
    )
    assert len(server.requests) == 6


@pytest.mark.parametrize("size_known", [False, True])
@pytest.mark.parametrize("count", [6, 12])
async def test_a_zip_file_that_takes_more_than_six_requests_is_given_up_on_after_six(
    server: Server, http: Http, count: int, *, size_known: bool
) -> None:
    server.content = content = scattered(count)
    size = len(content) if size_known else 0
    assert await read_zip_members(http, ZIP_URL, is_note, size) is None
    assert len(server.requests) == 6


def test_the_limits_are_those_that_were_chosen_for_real_files() -> None:
    assert ZIP_TAIL == 64 * 1024
    assert PART_LIMIT == 8 * 1024 * 1024
    assert WHOLE_FILE_LIMIT == 32 * 1024 * 1024


# -- tar files ------------------------------------------------------------------


async def test_the_wanted_members_of_an_sdist_are_read_from_one_download(
    server: Server, http: Http
) -> None:
    server.content = large_sdist()
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == whole(
        {PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT, SETUP_CFG: b"[metadata]\n"}
    )
    assert server.asked == [None]
    assert server.requests[0].headers["Accept-Encoding"] == "identity"


async def test_a_tar_file_that_starts_like_one_packed_with_lzma_is_read(
    server: Server, http: Http
) -> None:
    # A file with this name puts the first three bytes of such a file first.
    first = (tarfile.TarInfo("]"), b"")
    server.content = packed(first, (tarfile.TarInfo(PKG_INFO), CORE), how="tar")
    assert server.content.startswith(b"\x5d\x00\x00")
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == whole({PKG_INFO: CORE})


@pytest.mark.parametrize("how", ["tar", "gz", "bz2", "xz"])
async def test_a_tar_file_is_read_however_it_is_compressed(
    server: Server, http: Http, how: str
) -> None:
    server.content = large_sdist(how=how)
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == whole(
        {PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT, SETUP_CFG: b"[metadata]\n"}
    )


@pytest.mark.parametrize("how", ["tar", "gz", "bz2", "xz"])
async def test_a_tar_file_that_ends_inside_a_member_gives_the_members_that_are_whole(
    server: Server, http: Http, how: str
) -> None:
    content = large_sdist(6 * LONG, how)
    server.content = content[: len(content) // 2]
    found = await read_tar_members(http, SDIST_URL, everything, never)
    # The server sent all that it has, and still the file was not seen to its
    # end: the setup.cfg is not known to be missing.
    assert found == cut_off({PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT})


async def test_of_a_tar_file_compressed_in_two_runs_the_first_is_read(
    server: Server, http: Http
) -> None:
    plain = large_sdist(how="tar")
    server.content = bz2.compress(plain[:LONG]) + bz2.compress(plain[LONG:])
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == cut_off({PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT})


PYPROJECT_ALONE: Final = packed((entry(PYPROJECT_NAME), PYPROJECT), how="tar")


# A tar file with one member, without the two empty blocks that end it.
PKG_INFO_ALONE: Final = packed((entry(PKG_INFO), CORE), how="tar")[
    : 2 * tarfile.BLOCKSIZE
]
# Where the second header of a tar file starts that holds this member first.
SECOND_HEADER: Final = len(PKG_INFO_ALONE)


@pytest.mark.parametrize(
    "block",
    [bytes(tarfile.BLOCKSIZE), b"\xff" * tarfile.BLOCKSIZE],
    ids=["an empty block", "a block that is no header"],
)
async def test_a_tar_file_is_seen_to_its_end_at_a_block_that_ends_it_for_pip_too(
    server: Server, http: Http, block: bytes
) -> None:
    server.content = PKG_INFO_ALONE + block + PYPROJECT_ALONE
    found = await read_tar_members(http, SDIST_URL, everything, never)
    # What follows is not looked for, and pip does not find it there either.
    assert found == whole({PKG_INFO: CORE})


@pytest.mark.parametrize("how", ["tar", "gz", "bz2", "xz"])
@pytest.mark.parametrize(
    "rest", [b"", PYPROJECT_ALONE[:100]], ids=["nothing", "half a header"]
)
async def test_a_tar_file_that_runs_out_before_a_block_ends_it_is_cut_off(
    server: Server, http: Http, how: str, rest: bytes
) -> None:
    server.content = PACKED_AS[how](PKG_INFO_ALONE + rest)
    found = await read_tar_members(http, SDIST_URL, everything, never)
    # The server sent all that it has. tarfile takes this for the end of the
    # archive, and nothing tells whether the file was written to its end.
    assert found == cut_off({PKG_INFO: CORE})


@pytest.mark.parametrize("how", ["gz", "bz2", "xz"])
@pytest.mark.parametrize(
    "first_run",
    [SECOND_HEADER, SECOND_HEADER + 200, SECOND_HEADER + tarfile.BLOCKSIZE + 5],
    ids=["where a member starts", "inside a header", "inside a member"],
)
async def test_a_tar_file_compressed_in_two_runs_is_cut_off_where_the_first_ends(
    server: Server, http: Http, how: str, first_run: int
) -> None:
    plain = packed(
        (entry(PKG_INFO), CORE), (entry(PYPROJECT_NAME), PYPROJECT), how="tar"
    )
    pack = PACKED_AS[how]
    server.content = pack(plain[:first_run]) + pack(plain[first_run:])
    found = await read_tar_members(http, SDIST_URL, everything, never)
    # pip unpacks both runs and finds the pyproject.toml, so it is not known
    # to be missing.
    assert found == cut_off({PKG_INFO: CORE})


async def test_a_header_with_a_number_that_is_none_ends_the_reading_of_a_tar_file(
    server: Server, http: Http
) -> None:
    odd = entry(PYPROJECT_NAME)
    odd.pax_headers = {"GNU.sparse.map": "a,b"}
    server.content = packed(
        (entry(PKG_INFO), CORE),
        (odd, PYPROJECT),
        (entry(SETUP_CFG), b"[metadata]\n"),
        layout=tarfile.PAX_FORMAT,
    )
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == cut_off({PKG_INFO: CORE})


def test_what_was_downloaded_says_only_once_that_it_has_ended() -> None:
    file = _Downloaded(b"0123456789")
    assert file.read(4) == b"0123"
    assert file.read(100) == b"456789"
    assert not file.ended
    assert file.read(1) == b""
    assert file.ended
    with pytest.raises(EOFError):
        file.read(1)


@pytest.mark.parametrize("how", ["tar", "gz"])
async def test_a_member_said_to_be_larger_than_all_that_came_ends_the_reading(
    server: Server, http: Http, how: str
) -> None:
    first = packed((entry(PKG_INFO), CORE), how="tar")[: 2 * tarfile.BLOCKSIZE]
    # More than any Python gets through that goes looking for every byte of it.
    huge = entry("demo-1.0/src/demo/data.bin")
    huge.size = 2**60
    server.content = PACKED_AS[how](first + huge.tobuf(tarfile.GNU_FORMAT))
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == Members(
        {PKG_INFO: CORE}, frozenset({"demo-1.0/src/demo/data.bin"}), cut_off=True
    )


async def test_an_sdist_that_the_server_calls_encoded_is_read_as_it_is_stored(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 8 * KIB)
    content = packed(
        (entry(PKG_INFO), CORE),
        (entry("demo-1.0/src/demo/blank.bin"), bytes(LONG)),
        (entry(PYPROJECT_NAME), PYPROJECT),
    )
    assert len(content) < 8 * KIB
    # Some servers say of a .tar.gz file that the response is compressed. Were
    # it unpacked on arrival, more would come than a whole file may have.
    headers = {"Content-Encoding": "gzip"}
    server.first.append(httpx.Response(200, headers=headers, stream=Pieces(content)))
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == whole({PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT})


@pytest.mark.parametrize(
    ("name", "known_as"),
    [("./demo-1.0/PKG-INFO", PKG_INFO), ("./.hidden/PKG-INFO", ".hidden/PKG-INFO")],
)
async def test_members_written_relative_to_here_are_named_plainly(
    server: Server, http: Http, name: str, known_as: str
) -> None:
    server.content = packed((entry(name), CORE))
    seen: list[str] = []

    def select(name: str) -> bool:
        seen.append(name)
        return True

    found = await read_tar_members(http, SDIST_URL, select, never)
    assert found == whole({known_as: CORE})
    assert seen == [name]


@pytest.mark.parametrize("layout", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT])
async def test_a_member_with_a_name_too_long_for_a_plain_header_is_read(
    server: Server, http: Http, layout: int
) -> None:
    long_name = f"demo-1.0/{'deep/' * 40}PKG-INFO"
    server.content = packed(
        (entry(long_name), CORE), (entry(SETUP_CFG), b"[metadata]\n"), layout=layout
    )
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == whole({long_name: CORE, SETUP_CFG: b"[metadata]\n"})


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
    assert found == whole({PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT})
    assert body.sent == 4 * KIB
    assert len(content) > 2 * LONG


async def test_an_sdist_is_first_looked_into_after_a_quarter_of_a_mebibyte(
    server: Server, http: Http
) -> None:
    body = Pieces(large_sdist(6 * LONG))
    server.first.append(httpx.Response(200, stream=body))
    found = await read_tar_members(http, SDIST_URL, describes, lambda _: True)
    assert found == whole({PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT})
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
    assert found.found[SETUP_CFG] == b"[metadata]\n"
    assert not found.cut_off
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


async def test_the_download_of_an_sdist_is_cut_off_at_the_limit_for_a_whole_file(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive._TAR_FIRST_LOOK", KIB)
    # Not a length at which the sdist would be looked into anyway.
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 8 * KIB)
    content = large_sdist()
    body = Pieces(content)
    # The server says how long the file is, which is longer than the limit.
    headers = {"Content-Length": str(len(content))}
    server.first.append(httpx.Response(200, headers=headers, stream=body))
    looks: list[int] = []

    def look(_: Mapping[str, bytes]) -> bool:
        looks.append(body.sent)
        return False

    found = await read_tar_members(http, SDIST_URL, describes, look)
    assert found == cut_off({PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT})
    assert body.sent == 8 * KIB
    assert looks == [KIB, 4 * KIB, 8 * KIB]


async def test_an_sdist_cut_off_before_anything_wanted_holds_nothing_so_far(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 8 * KIB)
    server.first.append(httpx.Response(200, stream=Pieces(large_sdist())))
    found = await read_tar_members(
        http, SDIST_URL, lambda name: name == SETUP_CFG, never
    )
    assert found == cut_off({})


@pytest.mark.parametrize("room", [0, -1], ids=["at the limit", "in the last piece"])
async def test_an_sdist_known_to_end_where_the_limit_is_reached_is_not_cut_off(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch, room: int
) -> None:
    content = large_sdist()
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", len(content) + room)
    body = Pieces(content)
    headers = {"Content-Length": str(len(content))}
    server.first.append(httpx.Response(200, headers=headers, stream=body))
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == whole(
        {PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT, SETUP_CFG: b"[metadata]\n"}
    )
    assert body.sent == len(content)


async def test_an_sdist_of_a_length_nobody_told_is_cut_off_where_the_limit_is_reached(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = large_sdist()
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", len(content))
    server.first.append(httpx.Response(200, stream=Pieces(content)))
    found = await read_tar_members(http, SDIST_URL, describes, never)
    # It ends there, but only reading on would tell, and that is not done.
    assert found == cut_off(
        {PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT, SETUP_CFG: b"[metadata]\n"}
    )


async def test_an_sdist_with_enough_in_it_at_the_limit_is_not_cut_off(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 8 * KIB)
    body = Pieces(large_sdist())
    server.first.append(httpx.Response(200, stream=body))
    found = await read_tar_members(http, SDIST_URL, describes, lambda _: True)
    assert found == whole({PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT})
    assert body.sent == 8 * KIB


async def test_what_is_no_tar_file_up_to_the_limit_is_not_taken_for_one(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 8 * KIB)
    body = Pieces(noise(LONG))
    server.first.append(httpx.Response(200, stream=body))
    assert await read_tar_members(http, SDIST_URL, everything, never) is None
    assert body.sent == 8 * KIB


@pytest.mark.parametrize(("read_timeout", "waited"), [(None, READ_TIMEOUT), (7.5, 7.5)])
async def test_the_request_for_an_sdist_waits_as_long_as_the_caller_says(
    server: Server, http: Http, read_timeout: float | None, waited: float
) -> None:
    server.content = large_sdist()
    patience = Patience(read_timeout)
    await read_tar_members(http, SDIST_URL, describes, never, patience=patience)
    [request] = server.requests
    assert request.extensions["timeout"]["read"] == waited


@pytest.mark.parametrize("status", [206, 403, 404, 500])
async def test_an_sdist_that_the_server_does_not_send_cannot_be_read(
    server: Server, http: Http, status: int
) -> None:
    server.first.append(httpx.Response(status, content=large_sdist()))
    assert await read_tar_members(http, SDIST_URL, everything, never) is None
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "content",
    [
        b"",
        noise(1_000),
        gzip.compress(noise(1_000)),
        demo_wheel(),
        b"<!DOCTYPE html><html><body>Sign in to go on.</body></html>",
        b"\x1f\x8b\x08",
        b"LZIP\x01\x0c" + noise(1_000),
        packed(),
    ],
    ids=[
        "empty",
        "noise",
        "compressed noise",
        "wheel",
        "page",
        "start of a gzip header",
        "lzip",
        "tar file without members",
    ],
)
async def test_what_holds_no_member_of_a_tar_file_is_not_taken_for_one(
    server: Server, http: Http, content: bytes
) -> None:
    server.content = content
    assert await read_tar_members(http, SDIST_URL, everything, never) is None


async def test_a_tar_file_without_a_wanted_member_gives_no_members(
    server: Server, http: Http
) -> None:
    server.content = large_sdist()
    found = await read_tar_members(http, SDIST_URL, lambda _: False, never)
    assert found == whole({})


async def test_members_of_an_sdist_larger_than_a_part_may_be_are_left_out(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    members = {"fits": noise(1_000), "large": noise(1_001), "PKG-INFO": CORE}
    server.content = sdist("demo", "1.0", members)
    found = await read_tar_members(http, SDIST_URL, everything, never)
    # It is named, and what comes after it is read all the same.
    assert found == Members(
        {"demo-1.0/fits": noise(1_000), PKG_INFO: CORE},
        frozenset({"demo-1.0/large"}),
        cut_off=False,
    )


async def test_of_the_members_of_an_sdist_no_more_is_kept_than_of_a_whole_file(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 2_500)
    server.content = sdist("demo", "1.0", SIZES)
    found = await read_tar_members(http, SDIST_URL, everything, never)
    # The reading ends with the member that is one too many, so nothing says
    # that a fifth one follows.
    assert found == Members(KEPT, frozenset({"demo-1.0/fourth"}), cut_off=True)


async def test_a_member_of_an_sdist_too_large_by_itself_does_not_end_the_keeping(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 2_500)
    server.content = sdist("demo", "1.0", MIXED)
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == Members(
        KEPT, frozenset({"demo-1.0/large", "demo-1.0/fourth"}), cut_off=True
    )


async def test_a_member_of_an_sdist_that_is_not_wanted_is_not_named_whatever_its_size(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 2_500)
    members = {"data.bin": bytes(3_000), "PKG-INFO": CORE, "more.bin": bytes(1_001)}
    server.content = sdist("demo", "1.0", members)
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == whole({PKG_INFO: CORE})


async def test_a_member_written_relative_to_here_is_left_out_under_its_plain_name(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 1_500)
    server.content = packed(
        (entry("./demo-1.0/large"), bytes(1_001)),
        (entry("./demo-1.0/first"), bytes(1_000)),
        (entry("./demo-1.0/second"), bytes(1_000)),
    )
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == Members(
        {"demo-1.0/first": bytes(1_000)},
        frozenset({"demo-1.0/large", "demo-1.0/second"}),
        cut_off=True,
    )


async def test_a_link_in_an_sdist_is_not_named_as_left_out_whatever_size_it_states(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    link = entry("demo-1.0/soft", tarfile.SYMTYPE, "PKG-INFO")
    link.size = 1_001
    plain = packed((entry(PKG_INFO), CORE), how="tar")
    server.content = link.tobuf() + plain
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == whole({PKG_INFO: CORE})


@pytest.mark.parametrize("left_out_first", [True, False])
async def test_a_name_that_an_sdist_holds_twice_can_be_both_read_and_left_out(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch, *, left_out_first: bool
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    contents = [bytes(1_001), CORE] if left_out_first else [CORE, bytes(1_001)]
    server.content = packed(*((entry(PKG_INFO), content) for content in contents))
    found = await read_tar_members(http, SDIST_URL, describes, never)
    assert found == Members({PKG_INFO: CORE}, frozenset({PKG_INFO}), cut_off=False)


async def test_what_was_left_out_of_an_sdist_is_still_named_when_enough_was_found(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", 1_000)
    monkeypatch.setattr("artiwarm.archive._TAR_FIRST_LOOK", 4 * KIB)
    content = packed(
        (entry(SETUP_CFG), bytes(1_001)),
        (entry(PKG_INFO), CORE),
        (entry(PYPROJECT_NAME), PYPROJECT),
        (entry("demo-1.0/src/demo/data.bin"), noise(LONG)),
    )
    body = Pieces(content)
    server.first.append(httpx.Response(200, stream=body))
    found = await read_tar_members(
        http, SDIST_URL, describes, lambda members: len(members) == 2
    )
    assert found == Members(
        {PKG_INFO: CORE, PYPROJECT_NAME: PYPROJECT},
        frozenset({SETUP_CFG}),
        cut_off=False,
    )
    assert body.sent == 4 * KIB


async def test_an_sdist_that_has_all_come_is_cut_off_all_the_same_when_no_room_is_left(
    server: Server, http: Http, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = sdist("demo", "1.0", SIZES)
    # All of the file fits into the download, and not all of it into what is
    # kept: unpacked, its members are larger.
    assert len(content) < 1_000
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", len(content))
    body = Pieces(content)
    headers = {"Content-Length": str(len(content))}
    server.first.append(httpx.Response(200, headers=headers, stream=body))
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == Members({}, frozenset({"demo-1.0/first"}), cut_off=True)
    assert body.sent == len(content)


async def test_folders_and_links_in_an_sdist_are_not_members_to_read(
    server: Server, http: Http
) -> None:
    server.content = packed(
        (entry("demo-1.0", tarfile.DIRTYPE), b""),
        (entry("demo-1.0/soft", tarfile.SYMTYPE, "PKG-INFO"), b""),
        (entry("demo-1.0/hard", tarfile.LNKTYPE, PKG_INFO), b""),
        (entry(PKG_INFO), CORE),
        (entry(SETUP_CFG), b"[metadata]\n"),
    )
    found = await read_tar_members(http, SDIST_URL, everything, never)
    assert found == whole({PKG_INFO: CORE, SETUP_CFG: b"[metadata]\n"})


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
