# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""What a wheel or an sdist depends on, and which source is asked for it."""

import asyncio
import bz2
import gzip
import io
import logging
import lzma
import tarfile
import warnings
import zipfile
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import httpx
import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from typing_extensions import override

from artiwarm.artifactory import Artifactory
from artiwarm.config import ArtifactoryConfig
from artiwarm.http import READ_TIMEOUT, Http, new_client
from artiwarm.index import ACCEPT, DistFile, parse
from artiwarm.metadata import (
    BUILD_UNKNOWN,
    DEFAULT_BUILD_REQUIRES,
    FROM_SIBLING,
    READ_THROUGH_ARTIFACTORY,
    UNREADABLE,
    UNSTATED,
    Dependencies,
    MetadataReader,
    parse_build_requires,
    parse_core_metadata,
    parse_requires_txt,
)
from artiwarm.state import State
from tests.fake_artifactory import HOST, REPO
from tests.fake_pypi import (
    FILES_HOST,
    PYPI_FILES,
    PYPI_SIMPLE,
    FakePyPI,
    Hosted,
    Ranges,
    core_metadata,
    make_config,
    noise,
    sdist,
    wheel,
    zip_sdist,
)

PIECE: Final = 64 * 1024
SETUPTOOLS: Final = ["setuptools>=40.8.0"]
PYPROJECT: Final = b'[build-system]\nrequires = ["flit-core>=3.2"]\n'
FLIT: Final = ["flit-core>=3.2"]
WHEEL: Final = "demo-1.0-py3-none-any.whl"
PAGE: Final = b"<!DOCTYPE html><html><body>Sign in to go on.</body></html>"
# Core metadata that settles what is required, and that a wheel and an sdist
# of one release may share byte for byte.
FINAL: Final = core_metadata("demo", "1.0", requires=["idna"], metadata_version="2.2")
# The sdist of one release in both kinds of archive.
ARCHIVES: Final = ["demo-1.0.tar.gz", "demo-1.0.zip"]
# A limit for one member that small files go over, and lines that take a
# file over it: a comment in pyproject.toml and in requires.txt, and after an
# empty line the description in PKG-INFO.
SMALL_PART: Final = 4096
PADDING: Final = b"\n#" + b"x" * SMALL_PART + b"\n"


def texts(requirements: Sequence[Requirement]) -> list[str]:
    """Return requirements as they are written."""
    return [str(requirement) for requirement in requirements]


def stated(found: Dependencies | None) -> tuple[list[str], str, list[str]]:
    """Return what a record requires, for which Pythons, and what a build needs."""
    assert found is not None
    python = str(found.requires_python or "")
    return texts(found.requires), python, texts(found.build_requires)


def zipped(members: Mapping[str, bytes]) -> bytes:
    """Build a zip file with exactly these members."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in members.items():
            archive.writestr(path, content)
    return buffer.getvalue()


def pypi_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the warnings that the reader logged."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "artiwarm.metadata" and record.levelno == logging.WARNING
    ]


def unlisted(hosted: Hosted) -> DistFile:
    """Return a file of version 1.0 as Artifactory's page would list it."""
    return DistFile(hosted.filename, hosted.artifactory_url, Version("1.0"))


def archived(filename: str, members: Mapping[str, bytes]) -> bytes:
    """Build the sdist of demo 1.0 as the kind of archive that a file name says."""
    pack = zip_sdist if filename.endswith(".zip") else sdist
    return pack("demo", "1.0", members)


def zipped_in_order(*members: tuple[str, bytes]) -> bytes:
    """Build a zip file of members that may have the same name."""
    buffer = io.BytesIO()
    with (
        zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive,
        warnings.catch_warnings(),
    ):
        # zipfile warns of a name that it has written before.
        warnings.simplefilter("ignore", UserWarning)
        for name, content in members:
            archive.writestr(name, content)
    return buffer.getvalue()


def tarred(*members: tuple[str, bytes]) -> bytes:
    """Build a ``.tar.gz`` file of members that may have the same name."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in members:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


async def records(state: State) -> dict[str, str]:
    """Return every metadata record that a state file holds, by its key."""
    async with state._db.execute("SELECT filename, text FROM metadata") as cursor:
        rows = await cursor.fetchall()
    return {str(row["filename"]): str(row["text"]) for row in rows}


async def kept(state: State, key: str) -> tuple[list[str], str, list[str]]:
    """Return what the record under a key states."""
    text = await state.get_metadata(key)
    assert text is not None
    return stated(Dependencies.from_text(text))


async def no_sleep(_: float) -> None:
    """Return at once."""


class _Pieces(httpx.AsyncByteStream):
    """A response body that is sent in pieces, and notes each one that is taken."""

    def __init__(self, content: bytes, taken: list[int]) -> None:
        self._content = content
        self._taken = taken

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self._content), PIECE):
            piece = self._content[start : start + PIECE]
            self._taken.append(len(piece))
            yield piece


class InPieces(httpx.AsyncBaseTransport):
    """A server that sends what another one answers, a piece at a time.

    Like most servers, it also says in the body of a refusal what is wrong.
    """

    def __init__(self, server: httpx.AsyncBaseTransport, taken: list[int]) -> None:
        self._server = server
        self._taken = taken

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # No answer is there at once, so requests made at the same time overlap.
        await asyncio.sleep(0)
        whole = await self._server.handle_async_request(request)
        status, headers = whole.status_code, whole.headers
        if whole.is_error and not await whole.aread():
            whole = httpx.Response(status, headers=headers, text=whole.reason_phrase)
        body = _Pieces(await whole.aread(), self._taken)
        return httpx.Response(status, headers=whole.headers, stream=body)


class Holding(httpx.AsyncBaseTransport):
    """A server that holds one answer back until a test lets it go.

    Attributes:
        asked: Set once the request that is held back has arrived.
        let_go: Set by the test for the answer to be given.
    """

    def __init__(self, server: httpx.AsyncBaseTransport, ending: str) -> None:
        """Hold back the answer to requests for paths with one ending."""
        self._server = server
        self._ending = ending
        self.asked = asyncio.Event()
        self.let_go = asyncio.Event()

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(self._ending):
            self.asked.set()
            await self.let_go.wait()
        return await self._server.handle_async_request(request)


class Together(httpx.AsyncBaseTransport):
    """A server that answers nobody before a number of requests have arrived."""

    def __init__(self, server: httpx.AsyncBaseTransport, requests: int) -> None:
        self._server = server
        self._all_here = asyncio.Barrier(requests)

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await self._all_here.wait()
        return await self._server.handle_async_request(request)


class Restated(httpx.AsyncBaseTransport):
    """A server that gives the metadata files of another one a status of its own."""

    def __init__(self, server: httpx.AsyncBaseTransport, status: int) -> None:
        self._server = server
        self._status = status

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        answer = await self._server.handle_async_request(request)
        if not request.url.path.endswith(".metadata"):
            return answer
        return httpx.Response(self._status, content=await answer.aread())


@dataclass(frozen=True, slots=True)
class Site:
    """A PyPI behind an Artifactory, and what a reader needs to read them.

    Attributes:
        pypi: Both servers.
        art: The tool's view of the Artifactory.
        direct: A client for PyPI itself.
        state: An empty state file.
        stats: What the readers counted.
        taken: The sizes of the pieces of response bodies that were read.
    """

    pypi: FakePyPI
    art: Artifactory
    direct: Http
    state: State
    stats: Counter[str]
    taken: list[int]

    def reader(
        self, *, direct: bool = True, read_files: bool = False
    ) -> MetadataReader:
        """Return a reader.

        Args:
            direct: Whether it may ask PyPI itself.
            read_files: Whether it may read files through Artifactory.
        """
        return MetadataReader(
            self.art,
            self.state,
            self.direct if direct else None,
            pypi_files_url=PYPI_FILES,
            read_files=read_files,
            stats=self.stats,
        )

    async def listed(self, hosted: Hosted, *, by_pypi: bool = False) -> DistFile:
        """Return a file as the catalog hands it out, and forget the request.

        Args:
            hosted: The file.
            by_pypi: Take the page from PyPI and not from Artifactory. The
                file is addressed on Artifactory all the same, where nothing
                is known of a metadata file for it.
        """
        if by_pypi:
            url = f"{PYPI_SIMPLE}/{hosted.project}/"
            page = await self.direct.request("GET", url, headers={"Accept": ACCEPT})
        else:
            page = await self.art.get_index(hosted.project)
        releases = parse(
            page.text, page.headers["Content-Type"], str(page.url), hosted.project
        )
        self.pypi.requests.clear()
        self.taken.clear()
        [file] = [
            file
            for files in releases.files.values()
            for file in files
            if file.filename == hosted.filename
        ]
        if by_pypi:
            return replace(file, url=self.art.file_url(file.key), has_metadata=False)
        return file

    def asked(self, host: str, ending: str = "") -> list[str]:
        """Return the URLs that one host was asked for, in order.

        Args:
            host: The host.
            ending: What the path of the URL ends with, if only those count.
        """
        return [
            str(request.url)
            for request in self.pypi.requests
            if request.url.host == host and request.url.path.endswith(ending)
        ]


@pytest.fixture
async def site(tmp_path: Path, state: State) -> AsyncGenerator[Site]:
    """Return an empty PyPI and Artifactory; neither client ever waits."""
    pypi = FakePyPI()
    taken: list[int] = []
    art_http = Http(
        new_client(transport=InPieces(pypi.artifactory(), taken)),
        retries=0,
        sleep=no_sleep,
    )
    direct = Http(
        new_client(transport=InPieces(pypi.pypi(), taken)), retries=0, sleep=no_sleep
    )
    art = Artifactory(make_config(tmp_path).artifactory, art_http)
    yield Site(pypi, art, direct, state, Counter(), taken)
    await art_http.aclose()
    await direct.aclose()


# -- records ----------------------------------------------------------------------


def test_a_record_reads_back_as_it_was_written() -> None:
    written = Dependencies(
        (
            Requirement('idna[socks]>=2; python_version < "3.9" and extra == "net"'),
            Requirement("certifi"),
        ),
        SpecifierSet(">=3.8"),
        (Requirement("setuptools>=61"), Requirement("wheel")),
    )
    read = Dependencies.from_text(written.to_text())
    assert read is not None
    assert read.requires == written.requires
    assert read.requires_python == written.requires_python
    assert read.build_requires == written.build_requires


def test_a_file_that_needs_nothing_is_a_record_of_its_format_alone() -> None:
    assert Dependencies().to_text() == '{"format":3}'
    assert stated(Dependencies.from_text('{"format":3}')) == ([], "", [])


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Requires-Dist: idna",
        "null",
        "[]",
        '["idna"]',
        '{"format": 3, "requires": "idna"}',
        '{"format": 3, "requires_python": 3}',
        '{"format": 3, "build_requires": {"setuptools": ">=61"}}',
        '{"format": 3, "requires_dist": ["idna"]}',
        '{"format": 3, "requires": ["idna"], "version": 3}',
        '{"format": "3", "requires": ["idna"]}',
        # The first format, whose records may hold what was only assumed.
        "{}",
        '{"requires": ["idna"]}',
        '{"format": 1, "requires": ["idna"]}',
        # The second, in which a wheel and an sdist could have each other's.
        '{"format":2}',
        '{"format": 2, "requires": ["idna"]}',
        '{"format": 2, "build_requires": ["setuptools>=40.8.0"]}',
        # One that a later version may write.
        '{"format": 4, "requires": ["idna"]}',
    ],
)
def test_a_text_of_another_shape_is_not_a_record(text: str) -> None:
    assert Dependencies.from_text(text) is None


def test_a_record_of_the_format_that_is_written_is_read() -> None:
    text = '{"format": 3, "requires": ["idna"], "build_requires": ["flit-core>=3.2"]}'
    assert stated(Dependencies.from_text(text)) == (["idna"], "", FLIT)


def test_what_is_not_valid_in_a_record_is_left_out() -> None:
    text = (
        '{"format": 3, "requires": ["idna", "not valid !!"], '
        '"requires_python": "nonsense"}'
    )
    assert stated(Dependencies.from_text(text)) == (["idna"], "", [])


def test_two_records_that_say_the_same_are_still_two() -> None:
    assert Dependencies() != Dependencies()


# -- METADATA and PKG-INFO --------------------------------------------------------


def test_core_metadata_says_what_is_required_and_for_which_pythons() -> None:
    requires = ['idna>=3; python_version < "3.9"', 'pysocks; extra == "socks"']
    data = core_metadata("demo", "1.0", requires=requires, requires_python=">=3.8")
    core = parse_core_metadata(data)
    assert texts(core.requires) == requires
    assert core.requires_python == SpecifierSet(">=3.8")


def test_core_metadata_that_requires_nothing_gives_nothing() -> None:
    core = parse_core_metadata(core_metadata("demo", "1.0"))
    assert core.requires == ()
    assert core.requires_python is None


def test_an_invalid_requirement_in_core_metadata_is_left_out() -> None:
    requires = ["idna", "not valid !!", "certifi"]
    core = parse_core_metadata(core_metadata("demo", "1.0", requires=requires))
    assert texts(core.requires) == ["idna", "certifi"]


def test_an_invalid_requires_python_counts_as_none() -> None:
    data = core_metadata("demo", "1.0", requires=["idna"], requires_python=">=3.6.*")
    core = parse_core_metadata(data)
    assert core.requires_python is None
    assert texts(core.requires) == ["idna"]


@pytest.mark.parametrize(
    ("version", "dynamic", "static"),
    [
        ("1.2", [], False),
        ("2.1", [], False),
        ("2.2", [], True),
        ("2.4", [], True),
        ("2.2", ["Requires-Dist"], False),
        ("2.4", ["License", "requires-dist"], False),
        ("2.2", ["Requires-Python"], True),
        ("nonsense", [], False),
        pytest.param("2" * 5000, [], False, id="a number too long to read"),
    ],
)
def test_requirements_are_final_from_version_2_2_on_unless_declared_dynamic(
    version: str, dynamic: list[str], *, static: bool
) -> None:
    data = core_metadata("demo", "1.0", metadata_version=version, dynamic=dynamic)
    assert parse_core_metadata(data).static is static


def test_core_metadata_without_a_version_is_read_as_the_oldest() -> None:
    core = parse_core_metadata(b"Name: demo\nRequires-Dist: idna\n")
    assert texts(core.requires) == ["idna"]
    assert not core.static


def test_a_field_in_another_encoding_does_not_hide_the_others() -> None:
    data = b"Metadata-Version: 2.2\nAuthor: Jos\xe9\nRequires-Dist: idna\n"
    core = parse_core_metadata(data)
    assert texts(core.requires) == ["idna"]
    assert core.static


def test_the_description_is_not_read_for_requirements() -> None:
    description = b"\nRequires-Dist: other\nRequires-Python: <3\n"
    data = core_metadata("demo", "1.0", requires=["idna"]) + description
    core = parse_core_metadata(data)
    assert texts(core.requires) == ["idna"]
    assert core.requires_python is None


# -- pyproject.toml ---------------------------------------------------------------


def test_a_build_without_pyproject_toml_needs_what_pip_would_install() -> None:
    assert parse_build_requires(None) == DEFAULT_BUILD_REQUIRES
    assert texts(DEFAULT_BUILD_REQUIRES) == SETUPTOOLS


@pytest.mark.parametrize(
    "pyproject",
    [
        b"",
        b'[project]\nname = "demo"\n',
        b"[build-system",
        b'[build-system]\nrequires = ["caf\xe9"]\n',
        b'[build-system]\nbuild-backend = "flit_core.buildapi"\n',
        b'[build-system]\nrequires = "flit-core"\n',
        b"build-system = 3\n",
        b"deep = " + b"[" * 1_000 + b"]" * 1_000 + b"\n",
        b"huge = " + b"9" * 5_000 + b"\n",
    ],
    ids=[
        "empty",
        "no build-system table",
        "not TOML",
        "not UTF-8",
        "no requires",
        "requires is no list",
        "build-system is no table",
        "nested deeper than can be read",
        "a number longer than can be read",
    ],
)
def test_a_pyproject_toml_that_names_no_build_requirements_means_setuptools(
    pyproject: bytes,
) -> None:
    assert texts(parse_build_requires(pyproject)) == SETUPTOOLS


def test_build_requirements_are_read_and_an_invalid_one_is_left_out() -> None:
    pyproject = (
        b"[build-system]\n"
        b'requires = ["hatchling>=1.5", "not valid !!", "hatch-vcs"]\n'
        b'build-backend = "hatchling.build"\n'
    )
    assert texts(parse_build_requires(pyproject)) == ["hatchling>=1.5", "hatch-vcs"]


def test_a_build_that_says_it_needs_nothing_needs_nothing() -> None:
    assert parse_build_requires(b"[build-system]\nrequires = []\n") == ()


# -- requires.txt -----------------------------------------------------------------


def test_requires_txt_lists_one_requirement_on_a_line() -> None:
    data = b"idna>=2.5\n\n# written by setuptools\n  certifi  \nurllib3[socks]<3\n"
    assert texts(parse_requires_txt(data)) == [
        "idna>=2.5",
        "certifi",
        "urllib3[socks]<3",
    ]


def test_an_empty_requires_txt_requires_nothing() -> None:
    assert parse_requires_txt(b"") == ()


@pytest.mark.parametrize(
    ("header", "marker"),
    [
        ("[socks]", 'extra == "socks"'),
        ('[:python_version < "3.8"]', 'python_version < "3.8"'),
        (
            '[socks:sys_platform == "win32"]',
            'sys_platform == "win32" and extra == "socks"',
        ),
        (
            '[socks:os_name == "nt" or sys_platform == "win32"]',
            '(os_name == "nt" or sys_platform == "win32") and extra == "socks"',
        ),
        (
            '[ socks : python_version < "3" ]',
            'python_version < "3" and extra == "socks"',
        ),
    ],
)
def test_a_section_of_requires_txt_becomes_a_marker(header: str, marker: str) -> None:
    data = f"idna\n{header}\npysocks>=1.5\nwin-inet-pton\n".encode()
    assert texts(parse_requires_txt(data)) == [
        "idna",
        f"pysocks>=1.5; {marker}",
        f"win-inet-pton; {marker}",
    ]


def test_each_section_of_requires_txt_stands_for_itself() -> None:
    data = b'[socks]\npysocks\n[:python_version < "3"]\nenum34\n[]\nidna\n'
    assert texts(parse_requires_txt(data)) == [
        'pysocks; extra == "socks"',
        'enum34; python_version < "3"',
        "idna",
    ]


def test_a_marker_of_its_own_is_combined_with_the_one_of_the_section() -> None:
    data = b'[socks]\nwin-inet-pton; sys_platform == "win32" or os_name == "nt"\n'
    marker = '(sys_platform == "win32" or os_name == "nt") and extra == "socks"'
    assert texts(parse_requires_txt(data)) == [f"win-inet-pton; {marker}"]


def test_an_invalid_line_of_requires_txt_is_skipped() -> None:
    data = b"idna\nnot valid !!\ncaf\xe9\n[socks]\n???\npysocks\n"
    assert texts(parse_requires_txt(data)) == ["idna", 'pysocks; extra == "socks"']


def test_a_section_with_an_invalid_marker_is_left_out_and_no_more() -> None:
    data = (
        b"idna\n"
        b"[socks]\n"
        b"pysocks\n"
        b'[:python_version <<< "3"]\n'
        b"enum34\n"
        b"\n"
        b"futures\n"
        b"[tests]\n"
        b"pytest\n"
    )
    assert texts(parse_requires_txt(data)) == [
        "idna",
        'pysocks; extra == "socks"',
        'pytest; extra == "tests"',
    ]


# -- the state file ---------------------------------------------------------------


async def test_a_record_in_the_state_is_returned_without_asking_anybody(
    site: Site,
) -> None:
    file = await site.listed(site.pypi.add_wheel("demo", "1.0", requires=["other"]))
    kept = Dependencies((Requirement("idna>=3"),), SpecifierSet(">=3.9"))
    await site.state.set_metadata(file.filename, kept.to_text())
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (["idna>=3"], ">=3.9", [])
    assert site.pypi.requests == []
    assert site.stats == {}


async def test_a_record_is_looked_for_under_the_digest_of_the_metadata_file(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["other"])
    file = await site.listed(hosted)
    kept = Dependencies((Requirement("idna>=3"),))
    await site.state.set_metadata(f"sha256={hosted.metadata_sha256}", kept.to_text())
    assert stated(await site.reader().read(file)) == (["idna>=3"], "", [])
    assert site.pypi.requests == []


async def test_a_text_of_another_shape_in_the_state_is_read_again_and_replaced(
    site: Site,
) -> None:
    file = await site.listed(site.pypi.add_wheel("demo", "1.0", requires=["idna"]))
    await site.state.set_metadata(file.filename, '{"requires": ["other"]}')
    assert stated(await site.reader().read(file)) == (["idna"], "", [])
    text = await site.state.get_metadata(file.filename)
    assert text is not None
    assert stated(Dependencies.from_text(text)) == (["idna"], "", [])


async def test_what_was_read_is_kept_under_the_digest_of_the_metadata_file(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted)
    first = await site.reader().read(file)
    assert await site.state.get_metadata(f"sha256={hosted.metadata_sha256}")
    assert await site.state.get_metadata(file.filename) is None
    site.pypi.requests.clear()
    again = await site.reader().read(file)
    assert stated(again) == stated(first) == (["idna"], "", [])
    assert site.pypi.requests == []


async def test_without_a_digest_what_was_read_is_kept_under_the_file_name(
    site: Site,
) -> None:
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted)
    assert not file.metadata_sha256
    first = await site.reader().read(file)
    assert await site.state.get_metadata(file.filename)
    assert await site.state.get_metadata(f"sha256={hosted.metadata_sha256}") is None
    site.pypi.requests.clear()
    again = await site.reader().read(file)
    assert stated(again) == stated(first) == (["idna"], "", [])
    assert site.pypi.requests == []


async def test_what_was_read_of_an_sdist_is_kept_and_not_read_again(site: Site) -> None:
    members = {
        "PKG-INFO": core_metadata(
            "demo", "1.0", requires=["idna"], requires_python=">=3.8"
        ),
        "pyproject.toml": PYPROJECT,
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    first = await site.reader().read(file)
    assert await site.state.get_metadata(file.filename)
    site.pypi.requests.clear()
    again = await site.reader().read(file)
    assert stated(again) == stated(first) == (["idna"], ">=3.8", FLIT)
    assert site.pypi.requests == []


async def twins(
    site: Site, info: bytes = FINAL, more: Mapping[str, bytes] | None = None
) -> tuple[DistFile, DistFile, str]:
    """Put a wheel and an sdist on the site whose page states one metadata digest.

    Args:
        site: The site, which then offers metadata files.
        info: The METADATA of the wheel and the PKG-INFO of the sdist.
        more: What the sdist holds besides PKG-INFO and a pyproject.toml.

    Returns:
        The wheel and the sdist as Artifactory lists them, and the key of the
        record that is kept under their digest.
    """
    site.pypi.sidecars = True
    built = site.pypi.add(WHEEL, wheel("demo", "1.0", info), metadata=info)
    members = {"PKG-INFO": info, "pyproject.toml": PYPROJECT, **(more or {})}
    content = sdist("demo", "1.0", members)
    source = site.pypi.add("demo-1.0.tar.gz", content, metadata=info)
    files = await site.listed(built), await site.listed(source)
    assert files[0].metadata_sha256 == files[1].metadata_sha256 != ""
    return *files, f"sha256={built.metadata_sha256}"


async def test_an_sdist_does_not_take_the_record_of_a_wheel_with_the_same_metadata(
    site: Site,
) -> None:
    built, source, digest = await twins(site)
    reader = site.reader()
    assert stated(await reader.read(built)) == (["idna"], "", [])
    # The digest covers PKG-INFO and says nothing of pyproject.toml.
    assert stated(await reader.read(source)) == (["idna"], "", FLIT)
    assert await kept(site.state, digest) == (["idna"], "", [])
    assert await kept(site.state, source.filename) == (["idna"], "", FLIT)
    assert set(await records(site.state)) == {digest, source.filename}


async def test_a_wheel_does_not_take_the_record_of_an_sdist_with_the_same_metadata(
    site: Site,
) -> None:
    # As an older setuptools wrote them: what is required is in requires.txt.
    requires_txt = {"demo.egg-info/requires.txt": b"from-requires-txt\n"}
    built, source, digest = await twins(
        site, core_metadata("demo", "1.0"), requires_txt
    )
    reader = site.reader()
    assert stated(await reader.read(source)) == (["from-requires-txt"], "", FLIT)
    assert stated(await reader.read(built)) == ([], "", [])
    assert await kept(site.state, digest) == ([], "", [])
    assert await kept(site.state, source.filename) == (
        ["from-requires-txt"],
        "",
        FLIT,
    )
    assert set(await records(site.state)) == {digest, source.filename}


@pytest.mark.parametrize("order", ["wheel first", "sdist first", "at the same time"])
async def test_a_wheel_and_the_sdist_it_speaks_for_each_get_a_record_of_their_own(
    site: Site, order: str
) -> None:
    # Nothing in the sdist settles what it requires, so the wheel is read for it.
    info = core_metadata("demo", "1.0", requires_python=">=3.8")
    built, source, digest = await twins(site, info)
    release = (source, built)
    reader = site.reader()
    if order == "at the same time":
        of_wheel, of_sdist = await asyncio.gather(
            reader.read(built, release), reader.read(source, release)
        )
    elif order == "wheel first":
        of_wheel = await reader.read(built, release)
        of_sdist = await reader.read(source, release)
    else:
        of_sdist = await reader.read(source, release)
        of_wheel = await reader.read(built, release)
    assert stated(of_wheel) == ([], ">=3.8", [])
    assert stated(of_sdist) == ([], ">=3.8", FLIT)
    assert site.stats == {FROM_SIBLING: 1}
    assert await kept(site.state, digest) == ([], ">=3.8", [])
    assert await kept(site.state, source.filename) == ([], ">=3.8", FLIT)
    assert set(await records(site.state)) == {digest, source.filename}


@pytest.mark.parametrize(
    "text",
    ['{"format":2,"requires":["other"]}', '{"format":3,"requires":["other"]}'],
    ids=["as it was written for either file", "as it is written for a wheel"],
)
async def test_a_record_under_the_digest_of_its_metadata_is_not_taken_for_an_sdist(
    site: Site, text: str
) -> None:
    _, source, digest = await twins(site)
    await site.state.set_metadata(digest, text)
    assert stated(await site.reader().read(source)) == (["idna"], "", FLIT)
    assert len(site.asked(FILES_HOST, source.filename)) == 1
    assert await kept(site.state, source.filename) == (["idna"], "", FLIT)
    # The sdist's own record is beside it, and it stays for a wheel to look at.
    assert await site.state.get_metadata(digest) == text


@pytest.mark.parametrize(
    ("offered", "source"),
    [(True, False), (False, False), (False, True)],
    ids=["wheel under its digest", "wheel under its name", "sdist"],
)
async def test_a_record_of_the_format_before_is_read_again_and_replaced(
    site: Site, *, offered: bool, source: bool
) -> None:
    site.pypi.sidecars = offered
    if source:
        members = {"PKG-INFO": FINAL, "pyproject.toml": PYPROJECT}
        hosted = site.pypi.add_sdist("demo", "1.0", members)
    else:
        hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted)
    key = f"sha256={hosted.metadata_sha256}" if offered else file.filename
    before = '{"format":2,"requires":["other"],"build_requires":["other-build"]}'
    await site.state.set_metadata(key, before)
    expected = (["idna"], "", FLIT if source else [])
    assert stated(await site.reader().read(file)) == expected
    written = await records(site.state)
    assert set(written) == {key}
    assert written[key].startswith('{"format":3,')
    assert await kept(site.state, key) == expected
    site.pypi.requests.clear()
    assert stated(await site.reader().read(file)) == expected
    assert site.pypi.requests == []


async def test_wheels_with_the_same_metadata_share_one_record(site: Site) -> None:
    site.pypi.sidecars = True
    wheels = [
        site.pypi.add_wheel("demo", "1.0", tag=tag, requires=["idna"])
        for tag in ("py3-none-any", "cp312-cp312-win_amd64")
    ]
    files = [await site.listed(hosted) for hosted in wheels]
    assert files[0].metadata_sha256 == files[1].metadata_sha256 != ""
    reader = site.reader()
    assert stated(await reader.read(files[0])) == (["idna"], "", [])
    site.pypi.requests.clear()
    assert stated(await reader.read(files[1])) == (["idna"], "", [])
    assert site.pypi.requests == []
    assert set(await records(site.state)) == {f"sha256={wheels[0].metadata_sha256}"}


async def test_what_a_wheel_says_inside_is_kept_under_the_digest_that_it_has(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted)
    forged = core_metadata("demo", "1.0", requires=["other"])
    site.pypi.add(hosted.filename, hosted.content, metadata=forged)
    assert stated(await site.reader().read(file)) == (["idna"], "", [])
    # Neither server's metadata file has the digest that the page states, so
    # the wheel itself was read, and the METADATA inside it has that digest.
    assert site.asked(FILES_HOST, WHEEL) != []
    digest = f"sha256={file.metadata_sha256}"
    assert await kept(site.state, digest) == (["idna"], "", [])
    assert set(await records(site.state)) == {digest}


async def test_what_a_wheel_says_inside_is_not_kept_under_the_digest_of_another_file(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    shared = core_metadata("good", "1.0", requires=["idna"])
    good_wheel = wheel("good", "1.0", shared)
    good = site.pypi.add("good-1.0-py3-none-any.whl", good_wheel, metadata=shared)
    # The page of this wheel states the digest of the other one's metadata
    # file, which is also what is served as its own and not believed.
    inside = core_metadata("demo", "1.0", requires=["other"])
    odd = site.pypi.add(WHEEL, wheel("demo", "1.0", inside), metadata=shared)
    file = await site.listed(odd)
    assert file.metadata_sha256 == good.metadata_sha256 != ""
    assert stated(await site.reader().read(file)) == (["other"], "", [])
    assert await records(site.state) == {}
    # So it is read again the next time, and the other wheel gets its own.
    site.pypi.requests.clear()
    assert stated(await site.reader().read(file)) == (["other"], "", [])
    assert site.asked(FILES_HOST, WHEEL) != []
    found = await site.reader().read(await site.listed(good))
    assert stated(found) == (["idna"], "", [])
    digest = f"sha256={good.metadata_sha256}"
    assert await kept(site.state, digest) == (["idna"], "", [])
    assert set(await records(site.state)) == {digest}


async def test_the_record_of_an_sdist_is_kept_under_its_name_whatever_the_page_states(
    site: Site,
) -> None:
    _, source, _ = await twins(site)
    first = await site.reader().read(source)
    assert set(await records(site.state)) == {source.filename}
    site.pypi.requests.clear()
    again = await site.reader().read(source)
    assert stated(again) == stated(first) == (["idna"], "", FLIT)
    assert site.pypi.requests == []


@pytest.mark.parametrize(
    "marker",
    ['sys_platform != "dar\\\\x77in"', "sys_platform != 'dar\\x27w\"in'"],
    ids=["a backslash", "both quotation marks"],
)
async def test_what_would_not_be_read_back_as_it_was_read_is_not_kept(
    site: Site, marker: str
) -> None:
    hosted = site.pypi.add_wheel("demo", "1.0", requires=[f"idna; {marker}"])
    file = await site.listed(hosted)
    for _ in range(2):
        found = await site.reader().read(file)
        assert found is not None
        [requirement] = found.requires
        # packaging would write the text of the marker so that it reads as
        # "darwin", or not write it at all.
        assert requirement.marker is not None
        assert requirement.marker.evaluate({"sys_platform": "darwin"})
        assert await site.state.get_metadata(file.filename) is None


async def test_what_could_not_be_read_is_not_kept(site: Site) -> None:
    file = await site.listed(site.pypi.add_wheel("demo", "1.0"))
    assert await site.reader(direct=False).read(file) is None
    assert await site.state.get_metadata(file.filename) is None
    # A reader with more sources is not held back by it.
    assert stated(await site.reader().read(file)) == ([], "", [])


# -- wheels: the metadata file next to the wheel ----------------------------------


async def test_the_metadata_file_that_artifactory_offers_is_all_that_is_read(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    hosted = site.pypi.add_wheel(
        "demo", "1.0", requires=['idna; extra == "net"'], requires_python=">=3.8"
    )
    file = await site.listed(hosted)
    assert file.has_metadata
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (['idna; extra == "net"'], ">=3.8", [])
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.asked(FILES_HOST) == []
    assert site.stats == {}


async def test_a_metadata_file_that_artifactory_does_not_offer_is_asked_for_anyway(
    site: Site,
) -> None:
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted)
    assert not file.has_metadata
    site.pypi.sidecars = True
    assert stated(await site.reader().read(file)) == (["idna"], "", [])
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.asked(FILES_HOST) == []


async def test_after_three_misses_artifactory_is_not_asked_for_what_it_does_not_offer(
    site: Site,
) -> None:
    wheels = [site.pypi.add_wheel("demo", f"{n}.0") for n in range(5)]
    files = [await site.listed(hosted) for hosted in wheels]
    reader = site.reader(direct=False)
    assert [await reader.read(file) for file in files] == [None] * 5
    assert site.asked(HOST, ".metadata") == [
        f"{hosted.artifactory_url}.metadata" for hosted in wheels[:3]
    ]
    assert site.stats == {UNREADABLE: 5}


async def test_one_metadata_file_that_was_not_offered_but_there_keeps_the_asking_up(
    site: Site,
) -> None:
    wheels = [
        site.pypi.add_wheel("demo", f"{n}.0", requires=["idna"]) for n in range(6)
    ]
    files = [await site.listed(hosted) for hosted in wheels]
    reader = site.reader(direct=False)
    assert await reader.read(files[0]) is None
    site.pypi.sidecars = True
    assert stated(await reader.read(files[1])) == (["idna"], "", [])
    site.pypi.sidecars = False
    assert [await reader.read(file) for file in files[2:]] == [None] * 4
    assert len(site.asked(HOST, ".metadata")) == 6


async def test_a_metadata_file_that_is_offered_is_asked_for_whatever_was_missed(
    site: Site,
) -> None:
    wheels = [
        site.pypi.add_wheel("demo", f"{n}.0", requires=["idna"]) for n in range(5)
    ]
    unoffered = [await site.listed(hosted) for hosted in wheels[:4]]
    reader = site.reader(direct=False)
    assert [await reader.read(file) for file in unoffered[:3]] == [None] * 3
    site.pypi.sidecars = True
    offered = await site.listed(wheels[4])
    assert stated(await reader.read(offered)) == (["idna"], "", [])
    assert await reader.read(unoffered[3]) is None
    assert site.asked(HOST) == [f"{wheels[4].artifactory_url}.metadata"]


@pytest.mark.parametrize(
    "url",
    [
        "https://Artifactory.test/artifactory",
        "https://artifactory.test:443/artifactory",
    ],
    ids=["capital letter", "default port"],
)
async def test_artifactory_is_asked_however_its_address_is_written_down(
    site: Site, url: str
) -> None:
    # Quoted, the name of this file is written in another way. That tells the
    # address the page gave from one put together from the configuration.
    metadata = core_metadata("demo", "1.0+local", requires=["idna"])
    content = wheel("demo", "1.0+local", metadata)
    hosted = site.pypi.add("demo-1.0+local-py3-none-any.whl", content)
    cfg = ArtifactoryConfig.model_validate({"url": url, "repo": REPO})
    there = replace(site, art=Artifactory(cfg, site.art.http))
    file = await there.listed(hosted)
    found = await there.reader(direct=False, read_files=True).read(file)
    assert stated(found) == (["idna"], "", [])
    assert site.asked(HOST)[0] == f"{hosted.artifactory_url}.metadata"
    assert set(site.asked(HOST)[1:]) == {hosted.artifactory_url}


@pytest.mark.parametrize("host", [HOST, FILES_HOST])
async def test_a_metadata_file_is_asked_for_twice_where_no_answer_comes(
    site: Site, host: str
) -> None:
    file = await site.listed(site.pypi.add_wheel("demo", "1.0", requires=["idna"]))
    site.pypi.unreachable.add(host)
    await site.reader().read(file)
    assert len(site.asked(host, ".metadata")) == 2


async def test_pypi_is_asked_for_the_metadata_file_that_artifactory_does_not_have(
    site: Site,
) -> None:
    hosted = site.pypi.add_wheel(
        "demo", "1.0", requires=["idna"], requires_python=">=3.8", payload=100_000
    )
    file = await site.listed(hosted)
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (["idna"], ">=3.8", [])
    assert [str(request.url) for request in site.pypi.requests] == [
        f"{hosted.artifactory_url}.metadata",
        f"{hosted.pypi_url}.metadata",
    ]
    assert site.stats == {}


async def test_a_metadata_file_with_another_digest_than_the_page_gave_is_not_taken(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted)
    forged = core_metadata("demo", "1.0", requires=["other"])
    site.pypi.add(hosted.filename, hosted.content, metadata=forged)
    assert stated(await site.reader().read(file)) == (["idna"], "", [])
    # Neither server's metadata file was believed, so the wheel itself was read.
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.asked(FILES_HOST)[0] == f"{hosted.pypi_url}.metadata"
    assert set(site.asked(FILES_HOST)[1:]) == {hosted.pypi_url}


async def test_a_forged_metadata_file_alone_says_nothing(site: Site) -> None:
    site.pypi.sidecars = True
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted, by_pypi=True)
    forged = core_metadata("demo", "1.0", requires=["other"])
    site.pypi.add(hosted.filename, hosted.content, metadata=forged)
    site.pypi.pypi_ranges = "forbidden"
    assert await site.reader().read(file) is None
    assert site.stats == {UNREADABLE: 1}


@pytest.mark.parametrize(
    "answer",
    [
        PAGE,
        b"",
        b"Name: demo\nVersion: 1.0\nRequires-Dist: other\n",
        core_metadata("other", "1.0", requires=["other"]),
        core_metadata("demo", "2.0", requires=["other"]),
        core_metadata("demo", "one", requires=["other"]),
        core_metadata("demo", "1" * 5000, requires=["other"]),
    ],
    ids=[
        "page",
        "nothing",
        "no Metadata-Version",
        "another project",
        "another version",
        "no version that is valid",
        "a version too long to read",
    ],
)
async def test_an_answer_that_is_not_the_metadata_of_the_wheel_is_not_believed(
    site: Site, answer: bytes
) -> None:
    content = wheel("demo", "1.0", core_metadata("demo", "1.0", requires=["idna"]))
    hosted = site.pypi.add(WHEEL, content, metadata=answer)
    file = await site.listed(hosted)
    site.pypi.sidecars = True
    assert stated(await site.reader().read(file)) == (["idna"], "", [])
    # Neither server's answer was believed, so the wheel itself was read.
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.asked(FILES_HOST)[0] == f"{hosted.pypi_url}.metadata"
    assert set(site.asked(FILES_HOST)[1:]) == {hosted.pypi_url}


@pytest.mark.parametrize("status", [203, 206, 404])
async def test_a_metadata_file_is_believed_only_as_the_answer_that_is_the_whole_file(
    site: Site, status: int
) -> None:
    content = wheel("demo", "1.0", core_metadata("demo", "1.0", requires=["idna"]))
    beside = core_metadata("demo", "1.0", requires=["other"])
    file = await site.listed(site.pypi.add(WHEEL, content, metadata=beside))
    restated = Restated(InPieces(site.pypi.pypi(), site.taken), status)
    direct = Http(new_client(transport=restated), retries=0, sleep=no_sleep)
    reader = replace(site, direct=direct).reader()
    assert stated(await reader.read(file)) == (["idna"], "", [])
    await direct.aclose()


async def test_a_metadata_file_may_spell_the_name_and_version_in_its_own_way(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    metadata = core_metadata("Demo.Pkg", "1.0.0", requires=["idna"])
    content = wheel("demo_pkg", "1.0", metadata)
    hosted = site.pypi.add("demo_pkg-1.0-py3-none-any.whl", content, metadata=metadata)
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], "", [])
    assert [str(request.url) for request in site.pypi.requests] == [
        f"{hosted.artifactory_url}.metadata"
    ]


async def test_answers_that_are_not_metadata_do_not_keep_the_asking_up(
    site: Site,
) -> None:
    wheels = [
        site.pypi.add(
            f"demo-{n}.0-py3-none-any.whl",
            wheel("demo", f"{n}.0", core_metadata("demo", f"{n}.0")),
            metadata=PAGE,
        )
        for n in range(5)
    ]
    files = [await site.listed(hosted) for hosted in wheels]
    site.pypi.sidecars = True
    reader = site.reader(direct=False)
    assert [await reader.read(file) for file in files] == [None] * 5
    assert site.asked(HOST) == [
        f"{hosted.artifactory_url}.metadata" for hosted in wheels[:3]
    ]


# -- wheels: the wheel itself -----------------------------------------------------


@pytest.mark.parametrize("json_index", [False, True], ids=["html", "json"])
@pytest.mark.parametrize("metadata_first", [False, True], ids=["last", "first"])
async def test_a_wheel_without_a_metadata_file_is_read_from_pypi_in_parts(
    site: Site, *, json_index: bool, metadata_first: bool
) -> None:
    site.pypi.json_index = json_index
    metadata = core_metadata("demo", "1.0", requires=["idna"], requires_python=">=3.8")
    content = wheel(
        "demo", "1.0", metadata, payload=300_000, metadata_first=metadata_first
    )
    hosted = site.pypi.add(WHEEL, content)
    file = await site.listed(hosted)
    assert bool(file.size) is json_index
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (["idna"], ">=3.8", [])
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.asked(FILES_HOST)[0] == f"{hosted.pypi_url}.metadata"
    ranges = [request.headers["Range"] for request in site.pypi.requests[2:]]
    # Not every server answers a request for the last bytes of a file correctly.
    assert any(wanted.startswith("bytes=-") for wanted in ranges) is not json_index
    assert sum(site.taken) < len(content) / 2
    assert site.stats == {}


async def test_a_wheel_is_read_through_artifactory_when_that_is_allowed(
    site: Site,
) -> None:
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    hosted = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata, payload=300_000))
    file = await site.listed(hosted)
    found = await site.reader(direct=False, read_files=True).read(file)
    assert stated(found) == (["idna"], "", [])
    assert site.asked(FILES_HOST) == []
    parts = site.pypi.sent("GET", HOST)[1:]
    assert {str(request.url) for request in parts} == {hosted.artifactory_url}
    assert all("Range" in request.headers for request in parts)
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 1}


async def test_a_file_from_artifactorys_page_is_read_at_the_address_the_page_gave(
    site: Site,
) -> None:
    metadata = core_metadata("demo", "1.0+local", requires=["idna"])
    content = wheel("demo", "1.0+local", metadata)
    hosted = site.pypi.add("demo-1.0+local-py3-none-any.whl", content)
    file = await site.listed(hosted)
    found = await site.reader(direct=False, read_files=True).read(file)
    assert stated(found) == (["idna"], "", [])
    assert set(site.asked(HOST)) == {f"{file.url}.metadata", file.url}


async def test_a_wheel_is_not_read_through_artifactory_unless_that_is_allowed(
    site: Site,
) -> None:
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    hosted = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata))
    file = await site.listed(hosted)
    assert await site.reader(direct=False).read(file) is None
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.stats == {UNREADABLE: 1}


@pytest.mark.parametrize("pypi_ranges", ["ignored", "suffix-as-prefix"])
async def test_a_wheel_is_read_from_a_pypi_that_gets_requests_for_parts_wrong(
    site: Site, pypi_ranges: Ranges
) -> None:
    site.pypi.pypi_ranges = pypi_ranges
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    hosted = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata, payload=100_000))
    file = await site.listed(hosted)
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (["idna"], "", [])
    assert site.stats == {}


@pytest.mark.parametrize(
    "pypi_ranges", ["forbidden", "no-content-range", "one-byte-more"]
)
async def test_a_wheel_that_pypi_does_not_give_is_read_through_artifactory(
    site: Site, pypi_ranges: Ranges
) -> None:
    site.pypi.pypi_ranges = pypi_ranges
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    hosted = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata))
    file = await site.listed(hosted)
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (["idna"], "", [])
    assert hosted.pypi_url in site.asked(FILES_HOST)
    assert hosted.artifactory_url in site.asked(HOST)
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 1}


async def test_a_wheel_without_metadata_inside_is_not_read_a_second_time(
    site: Site,
) -> None:
    hosted = site.pypi.add(WHEEL, zipped({"demo/__init__.py": b""}))
    file = await site.listed(hosted)
    assert await site.reader(read_files=True).read(file) is None
    # PyPI served all of the wheel, so Artifactory is not asked for it as well.
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.stats == {UNREADABLE: 1}


async def test_a_wheel_whose_metadata_is_left_out_for_its_size_is_unreadable(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    metadata = core_metadata("demo", "1.0", requires=["idna"]) + PADDING
    hosted = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata))
    file = await site.listed(hosted)
    assert await site.reader(read_files=True).read(file) is None
    # The same wheel is everywhere, so Artifactory is not asked for it as well.
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.stats == {UNREADABLE: 1}
    assert await records(site.state) == {}


@pytest.mark.parametrize(
    "small",
    ["demo-1.0.dist-info/METADATA", "other-2.0.dist-info/METADATA"],
    ids=["under the same name", "in another folder"],
)
@pytest.mark.parametrize("small_first", [True, False])
async def test_a_wheel_with_a_metadata_left_out_for_its_size_says_nothing_by_another(
    site: Site, monkeypatch: pytest.MonkeyPatch, small: str, *, small_first: bool
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    members = [
        (small, core_metadata("demo", "1.0", requires=["other"])),
        (
            "demo-1.0.dist-info/METADATA",
            core_metadata("demo", "1.0", requires=["idna"]) + PADDING,
        ),
    ]
    content = zipped_in_order(*(members if small_first else reversed(members)))
    hosted = site.pypi.add(WHEEL, content)
    file = await site.listed(hosted)
    # Of two with one name pip reads the later, whichever that is here, and
    # a wheel with two such folders it refuses.
    assert await site.reader(read_files=True).read(file) is None
    # The same wheel is everywhere, so Artifactory is not asked for it as well.
    assert site.asked(HOST) == [f"{hosted.artifactory_url}.metadata"]
    assert site.stats == {UNREADABLE: 1}
    assert await records(site.state) == {}


async def test_a_wheel_is_read_through_artifactory_when_pypi_cannot_be_reached(
    site: Site,
) -> None:
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    hosted = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata))
    file = await site.listed(hosted)
    site.pypi.unreachable.add(FILES_HOST)
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (["idna"], "", [])
    assert hosted.artifactory_url in site.asked(HOST)
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 1}


async def test_an_address_that_cannot_be_asked_for_counts_as_a_source_that_failed(
    site: Site,
) -> None:
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    file = await site.listed(site.pypi.add(WHEEL, wheel("demo", "1.0", metadata)))
    odd = replace(file, url=f"{file.url}\x7f")
    assert await site.reader(read_files=True).read(odd) is None
    assert site.asked(HOST) == []
    assert len(site.asked(FILES_HOST)) == 2
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 1, UNREADABLE: 1}


async def test_an_address_that_pypi_cannot_be_asked_for_is_not_held_against_pypi(
    site: Site, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="artiwarm.metadata")
    wheels = [
        site.pypi.add_wheel("demo", f"{n}.0", requires=["idna"]) for n in range(4)
    ]
    files = [await site.listed(hosted) for hosted in wheels]
    # httpx takes no address of more than 65,536 characters.
    folder = "/packages/packages/"
    long = [
        replace(file, url=file.url.replace(folder, f"{folder}{'x' * 70_000}/"))
        for file in files[:3]
    ]
    reader = site.reader()
    assert [await reader.read(file) for file in long] == [None] * 3
    assert site.pypi.requests == []
    # Nothing was learned about PyPI, which is asked for the next file as ever.
    assert stated(await reader.read(files[3])) == (["idna"], "", [])
    assert site.asked(FILES_HOST) == [f"{wheels[3].pypi_url}.metadata"]
    assert pypi_warnings(caplog) == []


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        (WHEEL, wheel("demo", "1.0", core_metadata("demo", "1.0"))),
        ("demo-1.0.tar.gz", sdist("demo", "1.0", {"PKG-INFO": b"Name: demo\n"})),
        ("demo-1.0.zip", zip_sdist("demo", "1.0", {"PKG-INFO": b"Name: demo\n"})),
    ],
    ids=["wheel", "tar sdist", "zip sdist"],
)
async def test_a_file_is_waited_for_longer_when_artifactory_has_to_fetch_it_first(
    site: Site, filename: str, content: bytes
) -> None:
    # Another time than is waited when the configuration names none.
    cfg = site.art.cfg.model_copy(update={"warm_timeout_seconds": 600.0})
    there = replace(site, art=Artifactory(cfg, site.art.http))
    file = await there.listed(site.pypi.add(filename, content))
    site.pypi.pypi_ranges = "forbidden"
    assert await there.reader(read_files=True).read(file) is not None
    waited = {
        request.url.host: request.extensions["timeout"]["read"]
        for request in site.pypi.requests
        if request.url.path.endswith(filename)
    }
    assert waited == {FILES_HOST: READ_TIMEOUT, HOST: 600}


@pytest.mark.parametrize(("host", "direct"), [(FILES_HOST, True), (HOST, False)])
@pytest.mark.parametrize(
    ("filename", "content"),
    [
        (WHEEL, wheel("demo", "1.0", core_metadata("demo", "1.0"))),
        ("demo-1.0.tar.gz", sdist("demo", "1.0", {"PKG-INFO": b"Name: demo\n"})),
        ("demo-1.0.zip", zip_sdist("demo", "1.0", {"PKG-INFO": b"Name: demo\n"})),
    ],
    ids=["wheel", "tar sdist", "zip sdist"],
)
async def test_a_file_is_asked_for_twice_where_no_answer_comes(
    site: Site, filename: str, content: bytes, host: str, *, direct: bool
) -> None:
    file = await site.listed(site.pypi.add(filename, content))
    site.pypi.unreachable.add(host)
    await site.reader(direct=direct, read_files=True).read(file)
    # The clients of the site try nothing again unless they are told to.
    assert len(site.asked(host, filename)) == 2


async def test_only_the_metadata_of_the_wheel_itself_counts(site: Site) -> None:
    vendored = core_metadata("other", "2.0", requires=["other-dependency"])
    members = {
        "demo/_vendor/other-2.0.dist-info/METADATA": vendored,
        "demo-1.0.dist-info/METADATA": core_metadata("demo", "1.0", requires=["idna"]),
        "demo-1.0.data/METADATA": vendored,
        "METADATA": vendored,
    }
    file = await site.listed(site.pypi.add(WHEEL, zipped(members)))
    assert stated(await site.reader().read(file)) == (["idna"], "", [])


# -- files that PyPI's page listed ------------------------------------------------


async def test_a_file_from_pypis_page_is_looked_for_on_artifactory_like_any_other(
    site: Site,
) -> None:
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted, by_pypi=True)
    assert file.url == hosted.artifactory_url
    assert stated(await site.reader(read_files=True).read(file)) == (["idna"], "", [])
    assert [str(request.url) for request in site.pypi.requests] == [
        f"{hosted.artifactory_url}.metadata",
        f"{hosted.pypi_url}.metadata",
    ]
    assert await site.state.get_metadata(f"sha256={hosted.metadata_sha256}")


async def test_a_file_from_pypis_page_is_read_through_artifactory_at_its_place_there(
    site: Site,
) -> None:
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    hosted = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata))
    file = await site.listed(hosted, by_pypi=True)
    found = await site.reader(direct=False, read_files=True).read(file)
    assert stated(found) == (["idna"], "", [])
    assert site.asked(HOST)[0] == f"{hosted.artifactory_url}.metadata"
    assert set(site.asked(HOST)[1:]) == {hosted.artifactory_url}
    assert site.asked(FILES_HOST) == []
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 1}


async def test_a_file_name_is_quoted_in_what_pypi_is_asked_for(site: Site) -> None:
    hosted = site.pypi.add_wheel("demo", "1.0+local", requires=["idna"])
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], "", [])
    [request] = site.pypi.sent("GET", FILES_HOST)
    assert request.url.raw_path.endswith(b"/demo-1.0%2Blocal-py3-none-any.whl.metadata")


# -- a PyPI that cannot be reached ------------------------------------------------


async def test_after_three_failures_in_a_row_pypi_is_not_asked_again(
    site: Site, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="artiwarm.metadata")
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    sdists = [site.pypi.add_sdist("demo", f"{n}.0", members) for n in range(5)]
    files = [await site.listed(hosted) for hosted in sdists]
    site.pypi.unreachable.add(FILES_HOST)
    reader = site.reader(read_files=True)
    for file in files[:2]:
        assert stated(await reader.read(file)) == (["idna"], "", SETUPTOOLS)
    assert pypi_warnings(caplog) == []
    for file in files[2:]:
        assert stated(await reader.read(file)) == (["idna"], "", SETUPTOOLS)
    # Each of the first three was asked for a second time.
    twice = [hosted.pypi_url for hosted in sdists[:3] for _ in range(2)]
    assert site.asked(FILES_HOST) == twice
    [warning] = pypi_warnings(caplog)
    assert "PyPI cannot be reached" in warning
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 5}


async def test_files_that_fail_at_the_same_time_are_warned_about_once(
    site: Site, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="artiwarm.metadata")
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    sdists = [site.pypi.add_sdist("demo", f"{n}.0", members) for n in range(8)]
    files = [await site.listed(hosted) for hosted in sdists]
    site.pypi.unreachable.add(FILES_HOST)
    # No request fails before all eight are on their way, the first time and
    # when each is sent again.
    together = Together(site.pypi.pypi(), len(files))
    direct = Http(new_client(transport=together), retries=0, sleep=no_sleep)
    reader = replace(site, direct=direct).reader(read_files=True)
    found = await asyncio.gather(*(reader.read(file) for file in files))
    assert [stated(each) for each in found] == [(["idna"], "", SETUPTOOLS)] * 8
    assert len(site.asked(FILES_HOST)) == 16
    assert len(pypi_warnings(caplog)) == 1
    await direct.aclose()


async def test_another_reader_asks_pypi_again(site: Site) -> None:
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    sdists = [site.pypi.add_sdist("demo", f"{n}.0", members) for n in range(4)]
    files = [await site.listed(hosted) for hosted in sdists]
    site.pypi.unreachable.add(FILES_HOST)
    reader = site.reader()
    assert [await reader.read(file) for file in files[:3]] == [None] * 3
    site.pypi.unreachable.clear()
    assert await reader.read(files[3]) is None
    assert stated(await site.reader().read(files[3])) == (["idna"], "", SETUPTOOLS)


async def test_an_answer_from_pypi_starts_the_count_of_failures_again(
    site: Site, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="artiwarm.metadata")
    wheels = [
        site.pypi.add_wheel("demo", f"{n}.0", requires=["idna"]) for n in range(4)
    ]
    files = [await site.listed(hosted) for hosted in wheels]
    reader = site.reader()
    # The metadata file and the wheel itself: two failures for every wheel.
    site.pypi.unreachable.add(FILES_HOST)
    assert await reader.read(files[0]) is None
    site.pypi.unreachable.clear()
    assert stated(await reader.read(files[1])) == (["idna"], "", [])
    site.pypi.unreachable.add(FILES_HOST)
    assert await reader.read(files[2]) is None
    assert pypi_warnings(caplog) == []
    assert await reader.read(files[3]) is None
    assert len(pypi_warnings(caplog)) == 1
    asked = site.asked(FILES_HOST)
    assert wheels[2].pypi_url in asked
    assert f"{wheels[3].pypi_url}.metadata" in asked
    assert wheels[3].pypi_url not in asked


async def test_failures_with_an_answer_from_pypi_between_them_do_not_add_up(
    site: Site, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="artiwarm.metadata")
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    sdists = [site.pypi.add_sdist("demo", f"{n}.0", members) for n in range(6)]
    files = [await site.listed(hosted) for hosted in sdists]
    reader = site.reader()
    for lost, served in zip(files[::2], files[1::2], strict=True):
        site.pypi.unreachable.add(FILES_HOST)
        assert await reader.read(lost) is None
        site.pypi.unreachable.clear()
        assert stated(await reader.read(served)) == (["idna"], "", SETUPTOOLS)
    assert pypi_warnings(caplog) == []


async def test_pypi_stays_given_up_when_an_answer_from_it_still_arrives(
    site: Site, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="artiwarm.metadata")
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    sdists = [site.pypi.add_sdist("demo", f"{n}.0", members) for n in range(6)]
    files = [await site.listed(hosted) for hosted in sdists]
    slow = await site.listed(site.pypi.add_wheel("other", "1.0", requires=["idna"]))
    holding = Holding(site.pypi.pypi(), ".whl.metadata")
    direct = Http(new_client(transport=holding), retries=0, sleep=no_sleep)
    reader = replace(site, direct=direct).reader()
    late = asyncio.create_task(reader.read(slow))
    await holding.asked.wait()
    site.pypi.unreachable.add(FILES_HOST)
    assert [await reader.read(file) for file in files[:3]] == [None] * 3
    site.pypi.unreachable.clear()
    holding.let_go.set()
    assert stated(await late) == (["idna"], "", [])
    # PyPI answers again, but the reader said that it would not ask any more.
    assert [await reader.read(file) for file in files[3:]] == [None] * 3
    assert len(pypi_warnings(caplog)) == 1
    await direct.aclose()


async def test_an_artifactory_that_cannot_be_reached_is_not_held_against_pypi(
    site: Site, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="artiwarm.metadata")
    site.pypi.pypi_ranges = "forbidden"
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    sdists = [site.pypi.add_sdist("demo", f"{n}.0", members) for n in range(5)]
    files = [await site.listed(hosted) for hosted in sdists]
    site.pypi.unreachable.add(HOST)
    reader = site.reader(read_files=True)
    assert [await reader.read(file) for file in files] == [None] * 5
    assert pypi_warnings(caplog) == []
    assert site.asked(FILES_HOST) == [hosted.pypi_url for hosted in sdists]
    assert site.stats[UNREADABLE] == 5


async def test_a_wheel_is_read_from_pypi_when_artifactory_cannot_be_reached(
    site: Site,
) -> None:
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    hosted = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata))
    file = await site.listed(hosted)
    site.pypi.unreachable.add(HOST)
    assert stated(await site.reader().read(file)) == (["idna"], "", [])
    assert site.stats == {}


# -- sdists: what the archive says ------------------------------------------------


async def test_a_pkg_info_that_is_final_is_taken_as_it_is(site: Site) -> None:
    built = site.pypi.add_wheel("demo", "1.0", requires=["from-the-wheel"])
    members = {
        "PKG-INFO": core_metadata(
            "demo", "1.0", metadata_version="2.2", requires_python=">=3.9"
        ),
        "pyproject.toml": PYPROJECT,
        "demo.egg-info/requires.txt": b"from-requires-txt\n",
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file, (file, await site.listed(built)))
    assert stated(found) == ([], ">=3.9", FLIT)
    assert site.stats == {}


async def test_requirements_in_an_older_pkg_info_are_taken(site: Site) -> None:
    members = {
        "PKG-INFO": core_metadata(
            "demo", "1.0", requires=['idna; extra == "net"'], requires_python=">=3.8"
        ),
        "demo.egg-info/requires.txt": b"from-requires-txt\n",
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file)
    assert stated(found) == (['idna; extra == "net"'], ">=3.8", SETUPTOOLS)
    assert site.stats == {}


@pytest.mark.parametrize(
    ("version", "dynamic"), [("1.2", []), ("2.1", []), ("2.2", ["Requires-Dist"])]
)
async def test_requires_txt_says_what_a_pkg_info_that_is_not_final_leaves_out(
    site: Site, version: str, dynamic: list[str]
) -> None:
    info = core_metadata(
        "demo",
        "1.0",
        metadata_version=version,
        dynamic=dynamic,
        requires_python=">=3.8",
    )
    members = {
        "PKG-INFO": info,
        "demo.egg-info/PKG-INFO": info,
        "demo.egg-info/requires.txt": b'idna\n[:python_version < "3.9"]\nimportlib\n',
    }
    built = site.pypi.add_wheel("demo", "1.0", requires=["from-the-wheel"])
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file, (file, await site.listed(built)))
    expected = ["idna", 'importlib; python_version < "3.9"']
    assert stated(found) == (expected, ">=3.8", SETUPTOOLS)
    assert site.stats == {}


async def test_requires_txt_is_enough_without_a_pkg_info(site: Site) -> None:
    members = {"src/demo.egg-info/requires.txt": b"idna\n", "pyproject.toml": PYPROJECT}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    assert stated(await site.reader().read(file)) == (["idna"], "", FLIT)
    assert site.stats == {}
    assert await site.state.get_metadata(file.filename)


async def test_the_egg_info_folder_may_spell_the_name_of_the_project_in_its_own_way(
    site: Site,
) -> None:
    members = {
        "PKG-INFO": core_metadata("Demo.Pkg", "1.0"),
        "src/Demo_Pkg.egg-info/requires.txt": b"idna\n",
    }
    file = await site.listed(site.pypi.add_sdist("Demo.Pkg", "1.0", members))
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)


@pytest.mark.parametrize(
    ("project", "written", "folder"),
    [
        ("demo", "1.0-beta", "demo.egg-info"),
        ("demo-tools", "1.0-1", "src/demo_tools.egg-info"),
        ("demo-2", "1.0", "demo_2.egg-info"),
    ],
    ids=["a hyphen in the version", "hyphens in both", "a number in the name"],
)
async def test_the_top_folder_may_have_hyphens_in_the_name_and_in_the_version(
    site: Site, project: str, written: str, folder: str
) -> None:
    members = {
        "PKG-INFO": core_metadata(project, "1.0"),
        f"{folder}/requires.txt": b"idna\n",
    }
    content = sdist(project, written, members)
    file = await site.listed(site.pypi.add(f"{project}-1.0.tar.gz", content))
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)


@pytest.mark.parametrize(("length", "requires"), [(255, ["idna"]), (256, [])])
async def test_a_top_folder_with_a_longer_name_than_a_file_has_is_not_a_release(
    site: Site, length: int, requires: list[str]
) -> None:
    written = "1." + "0" * (length - len("demo-1."))
    members = {
        "PKG-INFO": core_metadata("demo", "1.0"),
        "demo.egg-info/requires.txt": b"idna\n",
    }
    content = sdist("demo", written, members)
    file = await site.listed(site.pypi.add("demo-1.0.tar.gz", content))
    assert stated(await site.reader().read(file)) == (requires, "", SETUPTOOLS)


@pytest.mark.parametrize("outermost_first", [True, False])
async def test_the_outermost_requires_txt_is_the_one_of_the_sdist(
    site: Site, *, outermost_first: bool
) -> None:
    outer = {"demo.egg-info/requires.txt": b"idna\n"}
    inner = {"src/demo.egg-info/requires.txt": b"other-dependency\n"}
    members = {
        "PKG-INFO": core_metadata("demo", "1.0"),
        **(outer | inner if outermost_first else inner | outer),
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)


@pytest.mark.parametrize(
    ("project", "folder"),
    [
        ("demo", "tests/fixtures/demo.egg-info"),
        ("demo", "tests/sample.egg-info"),
        ("demo", "sample.egg-info"),
        ("demo-tools", "demo.egg-info"),
        ("demo", "demo"),
    ],
    ids=[
        "deep inside",
        "of another project one folder below",
        "of another project at the top",
        "of a project whose name the name starts with",
        "in no egg-info folder",
    ],
)
async def test_a_requires_txt_elsewhere_in_an_sdist_is_not_the_one_of_the_sdist(
    site: Site, project: str, folder: str
) -> None:
    members = {
        "PKG-INFO": core_metadata(project, "1.0"),
        "pyproject.toml": PYPROJECT,
        f"{folder}/requires.txt": b"django<2\n",
    }
    file = await site.listed(site.pypi.add_sdist(project, "1.0", members))
    assert stated(await site.reader().read(file)) == ([], "", FLIT)
    assert site.stats == {UNSTATED: 1}


@pytest.mark.parametrize(
    "bundled",
    ["demo/_vendor/other.egg-info", "tests/sample.egg-info", "other.egg-info"],
    ids=["deep inside", "one folder below", "at the top"],
)
async def test_a_bundled_requires_txt_does_not_end_the_reading_before_the_own_one(
    site: Site, bundled: str
) -> None:
    members = {
        "PKG-INFO": core_metadata("demo", "1.0"),
        "pyproject.toml": PYPROJECT,
        f"{bundled}/requires.txt": b"other-dependency\n",
        "demo/data.bin": noise(600_000),
        "demo.egg-info/requires.txt": b"idna\n",
    }
    hosted = site.pypi.add_sdist("demo", "1.0", members)
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], "", FLIT)
    assert sum(site.taken) == len(hosted.content)


async def test_only_what_is_at_the_top_of_an_sdist_describes_it(site: Site) -> None:
    vendored = core_metadata("other", "2.0", requires=["other-dependency"])
    members = {
        "demo/_vendor/other-2.0/PKG-INFO": vendored,
        "demo/_vendor/other-2.0/pyproject.toml": PYPROJECT,
        "PKG-INFO": core_metadata("demo", "1.0", requires=["idna"]),
        "tests/PKG-INFO": vendored,
        "tests/pyproject.toml": PYPROJECT,
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)


async def test_an_sdist_whose_member_names_start_with_a_dot_is_read(site: Site) -> None:
    members = {
        "PKG-INFO": core_metadata("demo", "1.0"),
        "pyproject.toml": PYPROJECT,
        "demo.egg-info/requires.txt": b"idna\n",
    }
    hosted = site.pypi.add("demo-1.0.tar.gz", sdist("./demo", "1.0", members))
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], "", FLIT)


def lzma_alone(preset: int) -> Callable[[bytes], bytes]:
    """Return what packs in the older container of LZMA.

    The preset decides the size of the dictionary, which the file starts with.
    """
    return lambda plain: lzma.compress(plain, lzma.FORMAT_ALONE, preset=preset)


@pytest.mark.parametrize(
    ("ending", "pack"),
    [
        (".tgz", gzip.compress),
        (".tar.bz2", bz2.compress),
        (".tbz", bz2.compress),
        (".tar.xz", lzma.compress),
        (".txz", lzma.compress),
        (".tlz", lzma_alone(6)),
        (".tar.lz", lzma_alone(6)),
        *[
            pytest.param(".tar.lzma", lzma_alone(preset), id=f".tar.lzma-{preset}")
            for preset in range(10)
        ],
        (".tar", bytes),
    ],
)
async def test_an_sdist_that_is_a_tar_file_is_read_however_it_is_compressed(
    site: Site, ending: str, pack: Callable[[bytes], bytes]
) -> None:
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires=["idna"]),
        "pyproject.toml": PYPROJECT,
    }
    plain = gzip.decompress(sdist("demo", "1.0", members))
    hosted = site.pypi.add(f"demo-1.0{ending}", pack(plain))
    assert stated(await site.reader().read(unlisted(hosted))) == (["idna"], "", FLIT)
    assert site.asked(FILES_HOST) == [hosted.pypi_url]


@pytest.mark.parametrize("json_index", [False, True], ids=["html", "json"])
async def test_a_zip_sdist_is_read_in_parts(site: Site, *, json_index: bool) -> None:
    site.pypi.json_index = json_index
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires_python=">=3.8"),
        "pyproject.toml": PYPROJECT,
        "demo/data.bin": noise(300_000),
        "demo.egg-info/requires.txt": b"idna\n",
    }
    content = zip_sdist("demo", "1.0", members)
    hosted = site.pypi.add("demo-1.0.zip", content)
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], ">=3.8", FLIT)
    assert set(site.asked(FILES_HOST)) == {hosted.pypi_url}
    ranges = [request.headers["Range"] for request in site.pypi.requests]
    assert any(wanted.startswith("bytes=-") for wanted in ranges) is not json_index
    assert sum(site.taken) < len(content) / 2


async def test_what_building_an_sdist_needs_is_read_from_pyproject_toml(
    site: Site,
) -> None:
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires=["idna"]),
        "pyproject.toml": b'[build-system]\nrequires = ["hatchling", "hatch-vcs>=1"]\n',
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file)
    assert stated(found) == (["idna"], "", ["hatchling", "hatch-vcs>=1"])


@pytest.mark.parametrize("pyproject", [None, b"[tool.black]\nline-length = 88\n"])
async def test_an_sdist_that_names_no_build_requirements_is_built_with_setuptools(
    site: Site, pyproject: bytes | None
) -> None:
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    if pyproject is not None:
        members["pyproject.toml"] = pyproject
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)


# -- sdists: a wheel of the same release ------------------------------------------


async def test_a_wheel_of_the_release_says_what_the_sdist_does_not(site: Site) -> None:
    built = site.pypi.add_wheel(
        "demo", "1.0", requires=['idna; extra == "net"'], requires_python=">=3.8"
    )
    members = {"PKG-INFO": core_metadata("demo", "1.0"), "pyproject.toml": PYPROJECT}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    sibling = await site.listed(built)
    found = await site.reader().read(file, (file, sibling))
    assert stated(found) == (['idna; extra == "net"'], ">=3.8", FLIT)
    assert site.stats == {FROM_SIBLING: 1}
    # The wheel's own record is kept too, and without what building needs.
    text = await site.state.get_metadata(sibling.filename)
    assert text is not None
    assert stated(Dependencies.from_text(text)) == (
        ['idna; extra == "net"'],
        ">=3.8",
        [],
    )


async def test_an_sdist_that_says_nothing_is_taken_to_need_nothing(site: Site) -> None:
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires_python=">=3.8"),
        "setup.py": b"from setuptools import setup\nsetup()\n",
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file, (file,))
    assert stated(found) == ([], ">=3.8", SETUPTOOLS)
    assert site.stats == {UNSTATED: 1}
    # No source failed, so this is what the sdist says, and it is kept.
    assert await site.state.get_metadata(file.filename)


async def test_a_wheel_that_cannot_be_read_does_not_speak_for_the_sdist(
    site: Site,
) -> None:
    broken = site.pypi.add(WHEEL, b"not a zip file")
    members = {"PKG-INFO": core_metadata("demo", "1.0")}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file, (await site.listed(broken), file))
    assert stated(found) == ([], "", SETUPTOOLS)
    # Nobody asked about the wheel, so it is not counted as unreadable.
    assert site.stats == {UNSTATED: 1}


async def test_only_the_file_that_was_asked_about_is_counted_as_unreadable(
    site: Site,
) -> None:
    broken = site.pypi.add(WHEEL, b"not a zip file")
    members = {"setup.py": b"from setuptools import setup\nsetup()\n"}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    assert await site.reader().read(file, (await site.listed(broken), file)) is None
    assert site.stats == {UNREADABLE: 1}


async def test_what_is_assumed_while_a_wheel_of_the_release_cannot_be_read_is_not_kept(
    site: Site,
) -> None:
    metadata = core_metadata("demo", "1.0", requires=["idna"])
    built = site.pypi.add(WHEEL, wheel("demo", "1.0", metadata))
    members = {"PKG-INFO": core_metadata("demo", "1.0"), "pyproject.toml": PYPROJECT}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    release = (file, await site.listed(built))
    site.pypi.pypi_ranges = "no-content-range"
    assert stated(await site.reader().read(file, release)) == ([], "", FLIT)
    assert site.stats == {UNSTATED: 1}
    assert await site.state.get_metadata(file.filename) is None
    site.pypi.pypi_ranges = "honoured"
    assert stated(await site.reader().read(file, release)) == (["idna"], "", FLIT)
    assert site.stats == {UNSTATED: 1, FROM_SIBLING: 1}
    assert await site.state.get_metadata(file.filename)


async def test_an_sdist_that_cannot_be_read_is_described_by_a_wheel_of_the_release(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    built = site.pypi.add_wheel("demo", "1.0", requires=["idna"], requires_python=">=3")
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires=["from-the-sdist"]),
        "pyproject.toml": PYPROJECT,
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    sibling = await site.listed(built)
    found = await site.reader(direct=False).read(file, (file, sibling))
    assert stated(found) == (["idna"], ">=3", SETUPTOOLS)
    assert site.asked(HOST) == [f"{built.artifactory_url}.metadata"]
    assert site.stats == {FROM_SIBLING: 1, BUILD_UNKNOWN: 1}
    # What building it needs was assumed, so a run that can read it reads it.
    assert await site.state.get_metadata(file.filename) is None
    assert stated(await site.reader().read(file, (file, sibling))) == (
        ["from-the-sdist"],
        "",
        FLIT,
    )
    assert await site.state.get_metadata(file.filename)


async def test_an_sdist_that_cannot_be_read_and_has_no_wheel_is_unreadable(
    site: Site,
) -> None:
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    older = await site.listed(site.pypi.add_sdist("demo", "0.9", members))
    assert await site.reader(direct=False).read(file, (file, older)) is None
    assert site.pypi.requests == []
    assert site.stats == {UNREADABLE: 1}


async def test_an_sdist_that_holds_no_metadata_is_unreadable(site: Site) -> None:
    members = {"setup.py": b"from setuptools import setup\nsetup()\n"}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    # PyPI served all of the sdist, so Artifactory is not asked for it as well.
    assert await site.reader(read_files=True).read(file) is None
    assert site.asked(HOST) == []
    assert site.stats == {UNREADABLE: 1}


async def test_an_sdist_that_was_read_and_names_no_build_requirements_is_kept(
    site: Site,
) -> None:
    site.pypi.sidecars = True
    built = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    members = {"setup.py": b"from setuptools import setup\nsetup()\n"}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file, (file, await site.listed(built)))
    assert stated(found) == (["idna"], "", SETUPTOOLS)
    assert site.stats == {FROM_SIBLING: 1}
    assert await site.state.get_metadata(file.filename)


@pytest.mark.parametrize("filename", ["demo-1.0.tar.gz", "demo-1.0.zip"])
async def test_a_file_that_is_no_archive_is_unreadable(
    site: Site, filename: str
) -> None:
    hosted = site.pypi.add(filename, b"not an archive at all")
    file = await site.listed(hosted)
    assert await site.reader(read_files=True).read(file) is None
    # What PyPI sent says nothing about the file, so Artifactory is asked too.
    assert hosted.artifactory_url in site.asked(HOST)
    assert site.stats == {UNREADABLE: 1, READ_THROUGH_ARTIFACTORY: 1}


# -- sdists: where the archive is read from ---------------------------------------


async def test_an_sdist_is_read_from_pypi_even_when_artifactory_may_be_used(
    site: Site,
) -> None:
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    hosted = site.pypi.add_sdist("demo", "1.0", members)
    file = await site.listed(hosted)
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (["idna"], "", SETUPTOOLS)
    assert [str(request.url) for request in site.pypi.requests] == [hosted.pypi_url]
    assert site.stats == {}


@pytest.mark.parametrize("filename", ["demo-1.0.tar.gz", "demo-1.0.zip"])
async def test_an_sdist_is_read_through_artifactory_when_pypi_may_not_be_asked(
    site: Site, filename: str
) -> None:
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    pack = zip_sdist if filename.endswith(".zip") else sdist
    hosted = site.pypi.add(filename, pack("demo", "1.0", members))
    file = await site.listed(hosted)
    found = await site.reader(direct=False, read_files=True).read(file)
    assert stated(found) == (["idna"], "", SETUPTOOLS)
    assert set(site.asked(HOST)) == {hosted.artifactory_url}
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 1}


@pytest.mark.parametrize("filename", ["demo-1.0.tar.gz", "demo-1.0.zip"])
@pytest.mark.parametrize("trouble", ["refused", "unreachable"])
async def test_an_sdist_that_pypi_does_not_give_is_read_through_artifactory(
    site: Site, filename: str, trouble: str
) -> None:
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    pack = zip_sdist if filename.endswith(".zip") else sdist
    hosted = site.pypi.add(filename, pack("demo", "1.0", members))
    file = await site.listed(hosted)
    if trouble == "refused":
        site.pypi.pypi_ranges = "forbidden"
    else:
        site.pypi.unreachable.add(FILES_HOST)
    found = await site.reader(read_files=True).read(file)
    assert stated(found) == (["idna"], "", SETUPTOOLS)
    assert site.asked(FILES_HOST)[0] == hosted.pypi_url
    assert hosted.artifactory_url in site.asked(HOST)
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 1}


async def test_an_sdist_from_pypis_page_is_read_through_artifactory_at_its_place_there(
    site: Site,
) -> None:
    members = {"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}
    hosted = site.pypi.add_sdist("demo", "1.0", members)
    file = await site.listed(hosted, by_pypi=True)
    found = await site.reader(direct=False, read_files=True).read(file)
    assert stated(found) == (["idna"], "", SETUPTOOLS)
    assert [str(request.url) for request in site.pypi.requests] == [
        hosted.artifactory_url
    ]


# -- sdists: how much of the archive is read --------------------------------------


@pytest.mark.parametrize(
    ("start", "requires"),
    [
        ({"PKG-INFO": core_metadata("demo", "1.0", metadata_version="2.2")}, []),
        ({"PKG-INFO": core_metadata("demo", "1.0", requires=["idna"])}, ["idna"]),
        (
            {
                "PKG-INFO": core_metadata("demo", "1.0"),
                "demo.egg-info/requires.txt": b"certifi\n",
            },
            ["certifi"],
        ),
    ],
    ids=["final", "requirements in PKG-INFO", "requires.txt"],
)
async def test_an_sdist_is_read_no_further_than_until_it_has_said_everything(
    site: Site, start: dict[str, bytes], requires: list[str]
) -> None:
    members = {**start, "pyproject.toml": PYPROJECT, "demo/data.bin": noise(2_000_000)}
    hosted = site.pypi.add_sdist("demo", "1.0", members)
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (requires, "", FLIT)
    assert sum(site.taken) < len(hosted.content) / 2


@pytest.mark.parametrize(
    "late", ["PKG-INFO", "pyproject.toml", "demo.egg-info/requires.txt"]
)
async def test_an_sdist_is_read_on_for_what_comes_late_in_it(
    site: Site, late: str
) -> None:
    wanted = {
        "PKG-INFO": core_metadata("demo", "1.0", requires_python=">=3.8"),
        "pyproject.toml": PYPROJECT,
        "demo.egg-info/requires.txt": b"idna\n",
    }
    members = {name: content for name, content in wanted.items() if name != late}
    members["demo/data.bin"] = noise(600_000)
    members[late] = wanted[late]
    hosted = site.pypi.add_sdist("demo", "1.0", members)
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], ">=3.8", FLIT)
    assert sum(site.taken) == len(hosted.content)


async def test_an_sdist_that_never_says_everything_is_read_to_its_end(
    site: Site,
) -> None:
    members = {
        "PKG-INFO": core_metadata("demo", "1.0"),
        "pyproject.toml": PYPROJECT,
        "demo/data.bin": noise(600_000),
    }
    hosted = site.pypi.add_sdist("demo", "1.0", members)
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == ([], "", FLIT)
    assert sum(site.taken) == len(hosted.content)
    assert site.stats == {UNSTATED: 1}


async def test_an_sdist_cut_off_before_its_pyproject_toml_is_not_taken_to_have_none(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 3 * PIECE)
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires=["idna"]),
        "demo/data.bin": noise(600_000),
        "pyproject.toml": PYPROJECT,
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)
    assert sum(site.taken) == 3 * PIECE
    assert site.stats == {BUILD_UNKNOWN: 1}
    assert await site.state.get_metadata(file.filename) is None


async def test_an_sdist_cut_off_before_it_said_everything_is_read_again_next_time(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 3 * PIECE)
    members = {
        "PKG-INFO": core_metadata("demo", "1.0"),
        "pyproject.toml": PYPROJECT,
        "demo/data.bin": noise(600_000),
        "demo.egg-info/requires.txt": b"idna\n",
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    assert stated(await site.reader().read(file)) == ([], "", FLIT)
    assert site.stats == {UNSTATED: 1}
    assert await site.state.get_metadata(file.filename) is None


async def test_an_sdist_cut_off_before_anything_wanted_is_not_taken_to_hold_nothing(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", 3 * PIECE)
    built = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    members = {
        "demo/data.bin": noise(600_000),
        "PKG-INFO": core_metadata("demo", "1.0", requires=["from-the-sdist"]),
        "pyproject.toml": PYPROJECT,
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file, (file, await site.listed(built)))
    assert stated(found) == (["idna"], "", SETUPTOOLS)
    assert site.stats == {FROM_SIBLING: 1, BUILD_UNKNOWN: 1}
    assert await site.state.get_metadata(file.filename) is None


# -- sdists: what was not read of the archive -------------------------------------


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_a_pyproject_toml_left_out_for_its_size_is_not_taken_to_be_missing(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    site.pypi.sidecars = True
    members = {"PKG-INFO": FINAL, "pyproject.toml": PYPROJECT + PADDING}
    content = archived(filename, members)
    hosted = site.pypi.add(filename, content, metadata=FINAL)
    file = await site.listed(hosted)
    assert file.metadata_sha256
    for times in (1, 2):
        site.pypi.requests.clear()
        # With what pip builds a project that names nothing, which this one
        # is not known to be.
        found = await site.reader().read(file)
        assert stated(found) == (["idna"], "", SETUPTOOLS)
        assert site.stats == {BUILD_UNKNOWN: times}
        # Nothing was kept, so the sdist itself is read every time.
        assert hosted.pypi_url in site.asked(FILES_HOST)
        assert await records(site.state) == {}


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_an_sdist_seen_whole_without_a_pyproject_toml_is_built_with_setuptools(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    # A member that is not looked for is not missed, whatever its size.
    members = {"PKG-INFO": FINAL, "demo/data.bin": bytes(SMALL_PART + 1)}
    file = await site.listed(site.pypi.add(filename, archived(filename, members)))
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)
    # That is what pip does with it, so it is known and not assumed.
    assert site.stats == {}
    assert await kept(site.state, file.filename) == (["idna"], "", SETUPTOOLS)
    site.pypi.requests.clear()
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)
    assert site.pypi.requests == []


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_what_requires_txt_says_for_a_pkg_info_left_out_for_its_size_is_not_kept(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires=["from-pkg-info"]) + PADDING,
        "pyproject.toml": PYPROJECT,
        "demo.egg-info/requires.txt": b"from-requires-txt\n",
    }
    file = await site.listed(site.pypi.add(filename, archived(filename, members)))
    found = await site.reader().read(file)
    assert stated(found) == (["from-requires-txt"], "", FLIT)
    assert site.stats == {}
    assert await records(site.state) == {}


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_what_a_wheel_says_for_a_pkg_info_left_out_for_its_size_is_not_kept(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    built = site.pypi.add_wheel("demo", "1.0", requires=["from-the-wheel"])
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires=["from-pkg-info"]) + PADDING,
        "setup.py": b"from setuptools import setup\nsetup()\n",
    }
    file = await site.listed(site.pypi.add(filename, archived(filename, members)))
    sibling = await site.listed(built)
    found = await site.reader().read(file, (file, sibling))
    assert stated(found) == (["from-the-wheel"], "", SETUPTOOLS)
    # The sdist was seen whole and has no pyproject.toml: what building it
    # needs is known, and only what it requires is assumed.
    assert site.stats == {FROM_SIBLING: 1}
    assert set(await records(site.state)) == {sibling.filename}


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_an_sdist_whose_pkg_info_is_left_out_and_that_says_no_more_is_unreadable(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires=["from-pkg-info"]) + PADDING,
        "pyproject.toml": PYPROJECT,
    }
    hosted = site.pypi.add(filename, archived(filename, members))
    file = await site.listed(hosted)
    assert await site.reader(read_files=True).read(file) is None
    # The same sdist is everywhere, so Artifactory is not asked for it as well.
    assert site.asked(HOST) == []
    assert site.stats == {UNREADABLE: 1}
    assert await records(site.state) == {}


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_what_is_assumed_for_a_requires_txt_left_out_for_its_size_is_not_kept(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires_python=">=3.8"),
        "pyproject.toml": PYPROJECT,
        "demo.egg-info/requires.txt": b"from-requires-txt\n" + PADDING,
    }
    file = await site.listed(site.pypi.add(filename, archived(filename, members)))
    assert stated(await site.reader().read(file)) == ([], ">=3.8", FLIT)
    assert site.stats == {UNSTATED: 1}
    assert await records(site.state) == {}


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_what_a_wheel_says_for_a_requires_txt_left_out_for_its_size_is_not_kept(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    built = site.pypi.add_wheel("demo", "1.0", requires=["from-the-wheel"])
    members = {
        "PKG-INFO": core_metadata("demo", "1.0", requires_python=">=3.8"),
        "pyproject.toml": PYPROJECT,
        "demo.egg-info/requires.txt": b"from-requires-txt\n" + PADDING,
    }
    file = await site.listed(site.pypi.add(filename, archived(filename, members)))
    sibling = await site.listed(built)
    found = await site.reader().read(file, (file, sibling))
    assert stated(found) == (["from-the-wheel"], "", FLIT)
    assert site.stats == {FROM_SIBLING: 1}
    assert set(await records(site.state)) == {sibling.filename}


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_a_final_pkg_info_makes_up_for_a_requires_txt_left_out_for_its_size(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    members = {
        "PKG-INFO": FINAL,
        "pyproject.toml": PYPROJECT,
        "demo.egg-info/requires.txt": b"from-requires-txt\n" + PADDING,
    }
    file = await site.listed(site.pypi.add(filename, archived(filename, members)))
    assert stated(await site.reader().read(file)) == (["idna"], "", FLIT)
    assert site.stats == {}
    # Nothing stands in for the file that was left out, so nothing is assumed.
    assert await kept(site.state, file.filename) == (["idna"], "", FLIT)


@pytest.mark.parametrize("filename", ARCHIVES)
async def test_a_pyproject_toml_behind_more_than_is_kept_of_one_file_is_not_missing(
    site: Site, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    monkeypatch.setattr("artiwarm.archive.WHOLE_FILE_LIMIT", SMALL_PART)
    # The first leaves no room for the second, which ends the keeping. A zip
    # file still lists the third, and of a tar file nothing more is known.
    members = {
        "PKG-INFO": FINAL + b"\n" + b"x" * 3_000,
        "demo.egg-info/requires.txt": b"#" + b"x" * 3_000 + b"\n",
        "pyproject.toml": PYPROJECT,
    }
    hosted = site.pypi.add(filename, archived(filename, members))
    assert len(hosted.content) < SMALL_PART
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)
    assert site.stats == {BUILD_UNKNOWN: 1}
    assert await records(site.state) == {}


async def test_a_pyproject_toml_is_not_taken_while_another_of_the_sdist_was_left_out(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.archive.PART_LIMIT", SMALL_PART)
    later = b'[build-system]\nrequires = ["hatchling"]\n' + PADDING
    content = tarred(
        ("demo-1.0/PKG-INFO", FINAL),
        ("demo-1.0/pyproject.toml", PYPROJECT),
        ("demo-1.0/pyproject.toml", later),
    )
    file = await site.listed(site.pypi.add("demo-1.0.tar.gz", content))
    # pip unpacks the later one over the earlier, and that one was not read.
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)
    assert site.stats == {BUILD_UNKNOWN: 1}
    assert await records(site.state) == {}


async def test_an_sdist_that_ends_inside_a_member_is_not_taken_to_lack_what_may_follow(
    site: Site,
) -> None:
    members = {
        "PKG-INFO": FINAL,
        "demo/data.bin": noise(50_000),
        "pyproject.toml": PYPROJECT,
    }
    content = sdist("demo", "1.0", members)
    hosted = site.pypi.add("demo-1.0.tar.gz", content[: len(content) // 2])
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)
    assert sum(site.taken) == len(hosted.content)
    assert site.stats == {BUILD_UNKNOWN: 1}
    assert await records(site.state) == {}


async def test_an_sdist_that_ends_inside_a_member_after_it_said_everything_is_kept(
    site: Site,
) -> None:
    members = {
        "PKG-INFO": core_metadata("demo", "1.0"),
        "demo.egg-info/requires.txt": b"idna\n",
        "pyproject.toml": PYPROJECT,
        "demo/data.bin": noise(50_000),
    }
    content = sdist("demo", "1.0", members)
    hosted = site.pypi.add("demo-1.0.tar.gz", content[: len(content) // 2])
    file = await site.listed(hosted)
    assert stated(await site.reader().read(file)) == (["idna"], "", FLIT)
    assert site.stats == {}
    assert await kept(site.state, file.filename) == (["idna"], "", FLIT)


@pytest.mark.parametrize("how", ["gz", "bz2", "xz"])
@pytest.mark.parametrize(
    "into_header", [0, 200], ids=["where a member starts", "inside a header"]
)
async def test_an_sdist_compressed_in_two_runs_is_not_taken_to_lack_what_the_second_has(
    site: Site, how: str, into_header: int
) -> None:
    pack = {"gz": gzip.compress, "bz2": bz2.compress, "xz": lzma.compress}[how]
    members = {"PKG-INFO": FINAL, "pyproject.toml": PYPROJECT}
    plain = gzip.decompress(sdist("demo", "1.0", members))
    with tarfile.open(fileobj=io.BytesIO(plain)) as archive:
        first_run = archive.getmember("demo-1.0/pyproject.toml").offset + into_header
    content = pack(plain[:first_run]) + pack(plain[first_run:])
    file = await site.listed(site.pypi.add("demo-1.0.tar.gz", content))
    # pip unpacks both runs and builds with what the pyproject.toml names.
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)
    assert site.stats == {BUILD_UNKNOWN: 1}
    assert await records(site.state) == {}


async def test_an_sdist_without_the_block_that_ends_a_tar_file_is_not_taken_to_be_whole(
    site: Site,
) -> None:
    members = {"PKG-INFO": FINAL, "demo/__init__.py": b""}
    plain = gzip.decompress(sdist("demo", "1.0", members))
    with tarfile.open(fileobj=io.BytesIO(plain)) as archive:
        # The last member is empty, so the tar file ends where its data would be.
        end = archive.getmembers()[-1].offset_data
    content = gzip.compress(plain[:end])
    file = await site.listed(site.pypi.add("demo-1.0.tar.gz", content))
    # It has no pyproject.toml, but one that was cut short or goes on in a
    # second run looks the same.
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)
    assert site.stats == {BUILD_UNKNOWN: 1}
    assert await records(site.state) == {}


async def test_a_file_that_a_tar_sdist_holds_once_more_further_on_is_not_seen(
    site: Site,
) -> None:
    content = tarred(
        ("demo-1.0/PKG-INFO", FINAL),
        ("demo-1.0/pyproject.toml", PYPROJECT),
        ("demo-1.0/demo/data.bin", noise(600_000)),
        ("demo-1.0/pyproject.toml", b'[build-system]\nrequires = ["hatchling"]\n'),
    )
    hosted = site.pypi.add("demo-1.0.tar.gz", content)
    file = await site.listed(hosted)
    # pip unpacks the later one over the first. Only the download of every
    # sdist to its end would show it.
    assert stated(await site.reader().read(file)) == (["idna"], "", FLIT)
    assert sum(site.taken) < len(hosted.content) / 2
    assert await kept(site.state, file.filename) == (["idna"], "", FLIT)
