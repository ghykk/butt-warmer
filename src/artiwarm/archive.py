# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Read a few small members out of a remote wheel or sdist.

A wheel is a zip file whose directory sits at its end, so its metadata can be
had with HTTP Range requests for a few kilobytes of a file of any size. An
sdist is mostly a tar file, compressed as a whole or not at all, that can only
be read from its start, so a bounded part of it is downloaded.
"""

import asyncio
import io
import re
import tarfile
import zipfile
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Final, Self

import httpx
from typing_extensions import override

from artiwarm.http import Http

KIB: Final = 1024
MIB: Final = 1024 * KIB

# Enough for the zip directory of most wheels, and often for the metadata too,
# which wheel builders write last.
ZIP_TAIL: Final = 64 * KIB
# A server that ignores Range sends the whole file. Up to this size it is taken.
# The members that are kept of one file are no more than this together either.
WHOLE_FILE_LIMIT: Final = 32 * MIB
# No metadata file or zip directory is larger than this.
PART_LIMIT: Final = 8 * MIB
# For one zip file: the directory, then one request per wanted member, and
# some slack.
_MAX_REQUESTS: Final = 6
# A stream is unpacked from its start at every look, so looks are spaced out.
_TAR_FIRST_LOOK: Final = 256 * KIB
_TAR_LOOK_GROWTH: Final = 4
# No file is as long as a number of twenty digits says, and Python refuses to
# read one of thousands.
_CONTENT_RANGE: Final = re.compile(r"bytes (\d{1,19})-(\d{1,19})/(\d{1,19})")
_UNSATISFIED_RANGE: Final = re.compile(r"bytes \*/(\d{1,19})")
_IDENTITY: Final = {"Accept-Encoding": "identity"}
# How a member of a zip file must be packed to be unpacked here. PyPI takes no
# file with a member packed in another way. Only of these does zipfile unpack
# no more at a time than it is asked for, and what it raises for damage in
# another one may be an error of a module that a Python need not have (lzma,
# zstd).
_PACKINGS: Final = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
# What zipfile raises for a file it cannot read. Damaged data is a zlib.error.
# A member that claims more data than the file has was an EOFError before
# zipfile looked for members that overlap. A format version that Python does
# not know is a NotImplementedError, which is a RuntimeError like the one for
# an encrypted member. A name that is not in the encoding its flag states is a
# UnicodeDecodeError, which is a ValueError. An OSError was damage in a member
# packed with bz2. No such member is unpacked now, so nothing is known to
# raise it any more.
_UNREADABLE_ZIP: Final = (
    zipfile.BadZipFile,
    zlib.error,
    EOFError,
    RuntimeError,
    ValueError,
    OSError,
)
# The start of a file in the older container of LZMA: the usual properties and
# the size of the dictionary, a multiple of 64 KiB. In a stream tarfile knows
# such a file for a dictionary of 8 MiB only, and pip reads it for any. A tar
# file that is not compressed starts with a name, which zeros follow to its
# end, so one that starts with a file called "]" does not match.
_LZMA_ALONE: Final = re.compile(rb"\x5d\x00\x00(?!\x00\x00)")
# tarfile makes a TarError of most failures, but not of all: a stream that ends
# inside its gzip header is a TypeError, data after the end of a bz2 or xz
# stream is an EOFError, as is reading on beyond what was downloaded (see
# _Downloaded), and a number in a PAX header that is none is a ValueError. Of
# the zlib.error and the OSError that damaged data is to zlib and bz2 it makes
# a TarError itself, so neither is known to get here.
_UNREADABLE_TAR: Final = (
    tarfile.TarError,
    EOFError,
    OSError,
    TypeError,
    ValueError,
    zlib.error,
)

Select = Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class Patience:
    """How long a server is asked for a file.

    Attributes:
        read_timeout: Seconds to wait for more data, if not the default.
        retries: How often to send a request again after a passing failure,
            if not the client's default.
    """

    read_timeout: float | None = None
    retries: int | None = None


_DEFAULT_PATIENCE: Final = Patience()


@dataclass(frozen=True, slots=True)
class Members:
    """What was read of the selected members of a remote archive.

    A selected member that is named in neither set is not in the archive,
    unless the reading ended early: the archive was cut off, or enough was
    found. Of a tar file only the files are members in this sense: a folder
    or a link is never read and never named.

    Attributes:
        found: The content of each selected member that was read, by name.
        left_out: The names of the selected members that are in the archive
            and were not read because of a limit: each one larger than
            ``PART_LIMIT``, the first one for which what was kept before it
            left no room under ``WHOLE_FILE_LIMIT``, and in a zip file every
            one that comes after that one. An archive can hold a name more
            than once, so a name can be here and in ``found``.
        cut_off: Whether the archive was not seen to its end, other than
            because enough was found. That happens to a tar file only: its
            download was stopped at ``WHOLE_FILE_LIMIT`` before its end, a
            selected member came for which no room was left, Python could
            not read on, or the data that Python unpacks ran out before the
            archive ended. That last is so where the file is cut short,
            where it was written without the block that ends a tar file,
            and where it is compressed in more than one run, of which only
            the first is unpacked. Nothing is known then of what follows. A
            file that ends just where the download stopped counts as cut
            off too, unless its server had said how long it is.
    """

    found: Mapping[str, bytes]
    left_out: frozenset[str] = frozenset()
    cut_off: bool = False


class _NotDownloadedError(Exception):
    """A part of the remote file was read that is not downloaded yet."""

    def __init__(self, start: int, end: int) -> None:
        super().__init__(start, end)
        self.start = start
        self.end = end


@dataclass(frozen=True, slots=True)
class _Part:
    """Some bytes of a remote file, and the size of the whole file."""

    start: int
    total: int
    data: bytes

    @classmethod
    def size_only(cls, total: int) -> Self:
        return cls(total, total, b"")


class _SparseFile:
    """A read-only file of known size of which only some parts are present.

    It offers the methods zipfile needs of a file it reads.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._parts: list[tuple[int, bytes]] = []
        self._position = 0

    def add(self, start: int, data: bytes) -> None:
        self._parts.append((start, data))

    def has(self, start: int, end: int) -> bool:
        return any(
            first <= start and end <= first + len(data) for first, data in self._parts
        )

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET, /) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self.size}
        self._position = max(0, base[whence] + offset)
        return self._position

    def read(self, size: int = -1, /) -> bytes:
        end = self.size if size < 0 else min(self.size, self._position + size)
        start = self._position
        if end <= start:
            return b""
        for first, data in self._parts:
            if first <= start and end <= first + len(data):
                self._position = end
                return data[start - first : end - first]
        raise _NotDownloadedError(start, end)


class _Downloaded(io.BytesIO):
    """What was downloaded of a file, which says only once that it has ended.

    tarfile skips a member by reading as many blocks as its header claims,
    and not every version of it stops when no more come. A header that claims
    2**60 bytes would keep such a version busy for years.

    Attributes:
        ended: Whether a read has found nothing left.
    """

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.ended = False

    @override
    def read(self, size: int | None = -1, /) -> bytes:
        """Read up to this many bytes.

        Raises:
            EOFError: None are left, as an earlier read has shown already.
        """
        data = super().read(size)
        if not data:
            if self.ended:
                raise EOFError
            self.ended = True
        return data


class _Remote:
    """A file on a server, of which a few parts may be asked for.

    Attributes:
        requests_left: How many more requests may be made for the file.
    """

    def __init__(self, http: Http, url: str, patience: Patience) -> None:
        self._http = http
        self._url = url
        self._patience = patience
        self.requests_left = _MAX_REQUESTS

    async def part(self, spec: str) -> _Part | None:
        """Fetch a byte range, or the whole file when the server ignores Range.

        Returns:
            The bytes that came, which need not be the ones asked for. Without
            any bytes the part still tells the size of the file. None when the
            server gave neither.
        """
        self.requests_left -= 1
        headers = {**_IDENTITY, "Range": spec}
        async with self._http.stream(
            "GET",
            self._url,
            headers=headers,
            retries=self._patience.retries,
            read_timeout=self._patience.read_timeout,
        ) as response:
            content_range = response.headers.get("Content-Range", "")
            if response.status_code == httpx.codes.PARTIAL_CONTENT:
                match = _CONTENT_RANGE.fullmatch(content_range)
                if match is None:
                    return None
                start, end, total = (int(number) for number in match.groups())
                length = end - start + 1
                if not 0 < length <= PART_LIMIT or end >= total:
                    return _Part.size_only(total)
                data = await _body(response, length + 1)
                # Otherwise Artifactory has sent more or fewer bytes than it
                # announced. One byte more is enough to see that.
                return _Part(start, total, data) if len(data) == length else None
            if response.status_code == httpx.codes.REQUESTED_RANGE_NOT_SATISFIABLE:
                # PyPI's answer when the file is shorter than the end asked for.
                match = _UNSATISFIED_RANGE.fullmatch(content_range)
                return None if match is None else _Part.size_only(int(match[1]))
            if response.status_code == httpx.codes.OK:
                announced = response.headers.get("Content-Length", "")
                if announced.isdecimal() and int(announced) <= WHOLE_FILE_LIMIT:
                    # The file ends where the server said it would.
                    data = (await _body(response, int(announced)))[: int(announced)]
                    return _Part(0, len(data), data)
            return None


async def _body(response: httpx.Response, stop_at: int) -> bytes:
    """Read a body until it ends or this many bytes of it have come.

    So a server that sends more than it announced is not read to its end. The
    body is taken as it was sent, which is how the headers count its length.
    """
    data = bytearray()
    async for piece in response.aiter_raw():
        data += piece
        if len(data) >= stop_at:
            break
    return bytes(data)


async def read_zip_members(
    http: Http,
    url: str,
    select: Select,
    size: int = 0,
    *,
    patience: Patience = _DEFAULT_PATIENCE,
) -> Members | None:
    """Read the selected members of a remote zip file with Range requests.

    Args:
        http: The client for the server that has the file.
        url: The file's URL.
        select: Says for a member name whether its content is wanted. A member
            that unpacks to more than ``PART_LIMIT`` is left out all the same,
            and so are all from the one on that would make more than
            ``WHOLE_FILE_LIMIT`` of what is kept. Each of them is named as
            left out.
        size: The size of the file, if the index told it.
        patience: How long to ask, if not as long as the client does.

    Returns:
        What was read and what was left out of the selected members, never
        cut off, since the directory of a zip file lists them all. None when
        the file cannot be read this way: the server neither honours Range
        nor offers a file small enough to take whole, the members take more
        requests than are made for one file, it is not a zip file that
        Python reads, or a selected member that would be read is neither
        stored nor deflated.

    Raises:
        httpx.HTTPError: The transport failed.
    """
    remote = _Remote(http, url, patience)
    sparse = await _open(remote, size)
    if sparse is None:
        return None
    # Every round but the last spends a request, of which there are only a few.
    while True:
        try:
            return _zip_members(sparse, select)
        except _NotDownloadedError as gap:
            if not remote.requests_left or not await _fill(remote, sparse, gap):
                return None
        except _UNREADABLE_ZIP:
            return None


async def _open(remote: _Remote, size: int) -> _SparseFile | None:
    """Start on a remote file, with its last bytes if the size is not known."""
    if size:
        return _SparseFile(size)
    # Some servers get this form of Range wrong, but every answer tells the size.
    first = await remote.part(f"bytes=-{ZIP_TAIL}")
    if first is None:
        return None
    sparse = _SparseFile(first.total)
    sparse.add(first.start, first.data)
    return sparse


async def _fill(remote: _Remote, sparse: _SparseFile, gap: _NotDownloadedError) -> bool:
    """Download a part that was missed; False when the server does not give it."""
    start, end = gap.start, gap.end
    tail = max(0, sparse.size - ZIP_TAIL)
    if end > tail:  # the directory at the end: take all of it at once
        start, end = min(start, tail), sparse.size
    if end - start > PART_LIMIT:
        return False
    part = await remote.part(f"bytes={start}-{end - 1}")
    if part is None or part.total != sparse.size:
        return False
    sparse.add(part.start, part.data)
    return sparse.has(gap.start, gap.end)


def _zip_members(sparse: _SparseFile, select: Select) -> Members:
    """Extract from what is downloaded.

    Raises:
        _NotDownloadedError: The first gap that is in the way.
        NotImplementedError: A wanted member that is not left out is neither
            stored nor deflated. zipfile says the same of a member that it
            cannot unpack, and what else it raises for a file that it cannot
            read is in ``_UNREADABLE_ZIP``.
    """
    with zipfile.ZipFile(sparse) as archive:
        infos = sorted(archive.infolist(), key=lambda info: info.header_offset)
        found: dict[str, bytes] = {}
        left_out: set[str] = set()
        room = WHOLE_FILE_LIMIT
        full = False
        for position, info in enumerate(infos):
            if not select(info.filename):
                continue
            large = info.file_size > PART_LIMIT
            # The first member that finds no room ends the keeping for all
            # that follow. One that is too large by itself does not.
            full = full or (not large and info.file_size > room)
            if large or full:
                left_out.add(info.filename)
                continue
            if info.compress_type not in _PACKINGS:
                msg = f"{info.filename} is neither stored nor deflated"
                raise NotImplementedError(msg)
            # A member lasts until the next one starts, or until the directory.
            end = (
                infos[position + 1].header_offset
                if position + 1 < len(infos)
                else archive.start_dir
            )
            if not sparse.has(info.header_offset, end):
                raise _NotDownloadedError(info.header_offset, end)
            with archive.open(info) as content:
                # That is all of it, as it states no more. Read this way, a
                # member that holds more than it states is not unpacked any
                # further than that either.
                found[info.filename] = content.read(PART_LIMIT)
            room -= info.file_size
        return Members(found, frozenset(left_out))


async def read_tar_members(
    http: Http,
    url: str,
    select: Select,
    enough: Callable[[Mapping[str, bytes]], bool],
    *,
    patience: Patience = _DEFAULT_PATIENCE,
) -> Members | None:
    """Read the selected members of a remote tar file from its start.

    How the file is compressed, if it is, is told from its first bytes. Of a
    file compressed in more than one run only the first is unpacked, and the
    file then counts as cut off. The download stops once what was found is
    enough, and at the latest with the piece of the body that reaches
    ``WHOLE_FILE_LIMIT``.

    Args:
        http: The client for the server that has the file.
        url: The file's URL.
        select: Says for a member name whether its content is wanted. A member
            larger than ``PART_LIMIT`` is left out all the same and named as
            left out. So is the one that would make more than
            ``WHOLE_FILE_LIMIT`` of what is kept, and nothing that follows
            that one is read or named.
        enough: Says for the members found so far whether to stop there.
        patience: How long to ask, if not as long as the client does.

    Returns:
        What was read, what was left out and whether the file was cut off, or
        None when the server did not send the file or what it sent is not a
        tar file that Python reads: not one member of any kind could be made
        out in all that was downloaded.

    Raises:
        httpx.HTTPError: The transport failed.
    """
    async with http.stream(
        "GET",
        url,
        headers=_IDENTITY,
        retries=patience.retries,
        read_timeout=patience.read_timeout,
    ) as response:
        if response.status_code != httpx.codes.OK:
            return None
        data = bytearray()
        look_at = min(_TAR_FIRST_LOOK, WHOLE_FILE_LIMIT)
        # The body as it is stored: some servers name the compression of the
        # file itself as the encoding of the response.
        async for piece in response.aiter_raw():
            data += piece
            if len(data) < look_at:
                continue
            members = await asyncio.to_thread(_tar_members, bytes(data), select)
            if members is not None and enough(members.found):
                # What follows is not wanted, so it is not missed either.
                return replace(members, cut_off=False)
            if len(data) >= WHOLE_FILE_LIMIT:
                if members is None:
                    return None
                # All of the file may have come and still not all of it have
                # been read.
                whole = _is_whole(response, len(data))
                return replace(members, cut_off=members.cut_off or not whole)
            look_at = min(look_at * _TAR_LOOK_GROWTH, WHOLE_FILE_LIMIT)
    return await asyncio.to_thread(_tar_members, bytes(data), select)


def _is_whole(response: httpx.Response, received: int) -> bool:
    """Whether as much of a body has come as its server said there would be."""
    announced = response.headers.get("Content-Length", "")
    return announced.isdecimal() and received >= int(announced)


def _tar_members(data: bytes, select: Select) -> Members | None:
    """Extract what a tar stream holds that may have been cut off or damaged.

    Returns:
        The selected members that are whole and the names of those left out,
        or None when the data does not even start as a tar stream does. It is
        cut off unless tarfile came to the end of the archive while it still
        had data: at the empty block that ends a tar file, or at a block
        that is no header, where pip stops reading as well.

        Where the data runs out instead, at the place of a header or inside
        one, tarfile takes that for the end of the archive too and raises
        nothing. Here it counts as cut off. tarfile unpacks only the first
        run of a file that is compressed in several, and pip unpacks them
        all, so members may follow that were not seen. A file in one run
        that was written without the block that ends it cannot be told from
        that without unpacking it again, so it counts as cut off as well.
    """
    found: dict[str, bytes] = {}
    left_out: set[str] = set()
    room = WHOLE_FILE_LIMIT
    is_tar = False
    ended = False
    downloaded = _Downloaded(data)
    try:
        mode = "r|xz" if _LZMA_ALONE.match(data) else "r|*"
        with tarfile.open(fileobj=downloaded, mode=mode) as archive:
            for member in archive:
                is_tar = True
                # A link cannot be read from a stream, so it is not asked for.
                if not member.isfile() or not select(member.name):
                    continue
                name = member.name.removeprefix("./")
                large = member.size > PART_LIMIT
                if not large and member.size > room:
                    # No more is kept, so what follows is not looked at.
                    left_out.add(name)
                    break
                content = None if large else archive.extractfile(member)
                if content is None:
                    left_out.add(name)
                else:
                    found[name] = content.read()
                    room -= member.size
            else:
                # tarfile asks for more of the file only while it lacks
                # data for what it reads. So it has found nothing left only
                # if the data ran out before the archive ended.
                ended = not downloaded.ended
    except _UNREADABLE_TAR:
        # What was read before the stream ended or went wrong counts.
        pass
    if not is_tar:
        return None
    return Members(found, frozenset(left_out), cut_off=not ended)
