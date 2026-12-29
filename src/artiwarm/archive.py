# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Read a few small members out of a remote wheel or sdist.

A wheel is a zip file whose directory sits at its end, so its metadata can be
had with HTTP Range requests for a few kilobytes of a file of any size. An
sdist is a compressed tar stream that can only be read from the start, so a
bounded part of it is downloaded.
"""

import asyncio
import io
import re
import tarfile
import zipfile
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Self

import httpx

from artiwarm.http import Http

KIB: Final = 1024
MIB: Final = 1024 * KIB

# Enough for the zip directory of most wheels, and often for the metadata too,
# which wheel builders write last.
ZIP_TAIL: Final = 64 * KIB
# A server that ignores Range sends the whole file. Up to this size it is taken.
WHOLE_FILE_LIMIT: Final = 32 * MIB
# No metadata file or zip directory is larger than this.
PART_LIMIT: Final = 8 * MIB
# The directory, then one request per wanted member, and some slack.
_MAX_REQUESTS: Final = 6
# A stream is unpacked from its start at every look, so looks are spaced out.
_TAR_FIRST_LOOK: Final = 256 * KIB
_TAR_LOOK_GROWTH: Final = 4
_CONTENT_RANGE: Final = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
_UNSATISFIED_RANGE: Final = re.compile(r"bytes \*/(\d+)")
_IDENTITY: Final = {"Accept-Encoding": "identity"}

Select = Callable[[str], bool]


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


async def read_zip_members(
    http: Http, url: str, select: Select, size: int = 0
) -> Mapping[str, bytes] | None:
    """Read the selected members of a remote zip file with Range requests.

    Args:
        http: The client for the server that has the file.
        url: The file's URL.
        select: Says for a member name whether its content is wanted.
        size: The size of the file, if the index told it.

    Returns:
        The content of each selected member by name, or None when the file
        cannot be read this way: the server neither honours Range nor offers
        a file small enough to take whole, or it is not a zip file.

    Raises:
        httpx.HTTPError: The transport failed.
    """
    sparse = await _open(http, url, size)
    if sparse is None:
        return None
    for _ in range(_MAX_REQUESTS):
        try:
            return _zip_members(sparse, select)
        except _NotDownloadedError as gap:
            if not await _fill(http, url, sparse, gap):
                break
        except zipfile.BadZipFile:
            break
    return None


async def _open(http: Http, url: str, size: int) -> _SparseFile | None:
    """Start on a remote file, with its last bytes if the size is not known."""
    if size:
        return _SparseFile(size)
    # Some servers get this form of Range wrong, but every answer tells the size.
    first = await _get_range(http, url, f"bytes=-{ZIP_TAIL}")
    if first is None:
        return None
    sparse = _SparseFile(first.total)
    sparse.add(first.start, first.data)
    return sparse


async def _fill(
    http: Http, url: str, sparse: _SparseFile, gap: _NotDownloadedError
) -> bool:
    """Download a part that was missed; False when the server does not give it."""
    start, end = gap.start, gap.end
    tail = max(0, sparse.size - ZIP_TAIL)
    if end > tail:  # the directory at the end: take all of it at once
        start, end = min(start, tail), sparse.size
    if end - start > PART_LIMIT:
        return False
    part = await _get_range(http, url, f"bytes={start}-{end - 1}")
    if part is None or part.total != sparse.size:
        return False
    sparse.add(part.start, part.data)
    return sparse.has(gap.start, gap.end)


def _zip_members(sparse: _SparseFile, select: Select) -> dict[str, bytes]:
    """Extract from what is downloaded, or raise the first gap that is in the way."""
    with zipfile.ZipFile(sparse) as archive:
        infos = sorted(archive.infolist(), key=lambda info: info.header_offset)
        found: dict[str, bytes] = {}
        for position, info in enumerate(infos):
            if not select(info.filename):
                continue
            # A member lasts until the next one starts, or until the directory.
            end = (
                infos[position + 1].header_offset
                if position + 1 < len(infos)
                else archive.start_dir
            )
            if not sparse.has(info.header_offset, end):
                raise _NotDownloadedError(info.header_offset, end)
            found[info.filename] = archive.read(info)
        return found


async def _get_range(http: Http, url: str, spec: str) -> _Part | None:
    """Fetch a byte range, or the whole file when the server ignores Range.

    Returns:
        The bytes that came, which need not be the ones asked for. Without
        any bytes the part still tells the size of the file. None when the
        server gave neither.
    """
    headers = {**_IDENTITY, "Range": spec}
    async with http.stream("GET", url, headers=headers) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.status_code == httpx.codes.PARTIAL_CONTENT:
            match = _CONTENT_RANGE.fullmatch(content_range)
            if match is None:
                return None
            start, end, total = (int(number) for number in match.groups())
            length = end - start + 1
            if not 0 < length <= PART_LIMIT or end >= total:
                return _Part.size_only(total)
            data = await response.aread()
            # Artifactory has sent more or fewer bytes than it announced.
            return _Part(start, total, data) if len(data) == length else None
        if response.status_code == httpx.codes.REQUESTED_RANGE_NOT_SATISFIABLE:
            # PyPI's answer when the file is shorter than the end asked for.
            match = _UNSATISFIED_RANGE.fullmatch(content_range)
            return None if match is None else _Part.size_only(int(match[1]))
        if response.status_code == httpx.codes.OK:
            length = response.headers.get("Content-Length", "")
            if length.isdecimal() and int(length) <= WHOLE_FILE_LIMIT:
                data = await response.aread()
                return _Part(0, len(data), data)
        return None


async def read_tar_members(
    http: Http, url: str, select: Select, enough: Callable[[Mapping[str, bytes]], bool]
) -> Mapping[str, bytes] | None:
    """Read the selected members of a remote ``.tar.gz`` file from its start.

    The download stops once what was found is enough, and at
    ``WHOLE_FILE_LIMIT`` at the latest.

    Args:
        http: The client for the server that has the file.
        url: The file's URL.
        select: Says for a member name whether its content is wanted.
        enough: Says for the members found so far whether to stop there.

    Returns:
        The content of each selected member that was found, or None when the
        server did not send the file.

    Raises:
        httpx.HTTPError: The transport failed.
    """
    async with http.stream("GET", url, headers=_IDENTITY) as response:
        if response.status_code != httpx.codes.OK:
            return None
        data = bytearray()
        look_at = _TAR_FIRST_LOOK
        async for chunk in response.aiter_bytes():
            data += chunk
            if len(data) >= look_at:
                found = await asyncio.to_thread(_tar_members, bytes(data), select)
                if enough(found) or len(data) >= WHOLE_FILE_LIMIT:
                    return found
                look_at *= _TAR_LOOK_GROWTH
    return await asyncio.to_thread(_tar_members, bytes(data), select)


def _tar_members(data: bytes, select: Select) -> dict[str, bytes]:
    """Extract what a possibly cut off ``.tar.gz`` stream holds."""
    found: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as archive:
            for member in archive:
                if not member.isfile() or not select(member.name):
                    continue
                if member.size > PART_LIMIT:
                    continue
                content = archive.extractfile(member)
                if content is not None:
                    found[member.name.removeprefix("./")] = content.read()
    except (tarfile.TarError, EOFError, OSError, zlib.error):
        # The stream was cut off, or is not a tar file. What was read counts.
        pass
    return found
