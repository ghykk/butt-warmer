# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""What a wheel or an sdist depends on, and which source is asked for it."""

import asyncio
import io
import logging
import zipfile
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from typing_extensions import override

from artiwarm.artifactory import Artifactory
from artiwarm.http import Http, new_client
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
from tests.fake_artifactory import HOST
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
        if whole.is_error and not whole.content:
            whole = httpx.Response(status, headers=headers, text=whole.reason_phrase)
        body = _Pieces(whole.content, self._taken)
        return httpx.Response(status, headers=whole.headers, stream=body)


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
        """Return a file as its project's page lists it, and forget the request.

        Args:
            hosted: The file.
            by_pypi: Take the page from PyPI and not from Artifactory.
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


def test_a_file_that_needs_nothing_is_an_empty_record() -> None:
    assert Dependencies().to_text() == "{}"
    assert stated(Dependencies.from_text("{}")) == ([], "", [])


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Requires-Dist: idna",
        "null",
        "[]",
        '["idna"]',
        '{"requires": "idna"}',
        '{"requires_python": 3}',
        '{"build_requires": {"setuptools": ">=61"}}',
    ],
)
def test_a_text_of_another_shape_is_not_a_record(text: str) -> None:
    assert Dependencies.from_text(text) is None


def test_what_is_not_valid_in_a_record_is_left_out() -> None:
    text = '{"requires": ["idna", "not valid !!"], "requires_python": "nonsense"}'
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
    ],
    ids=[
        "empty",
        "no build-system table",
        "not TOML",
        "not UTF-8",
        "no requires",
        "requires is no list",
        "build-system is no table",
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
    await site.state.set_metadata(file.filename, '["other"]')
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


async def test_a_wheel_without_metadata_inside_is_unreadable(site: Site) -> None:
    hosted = site.pypi.add(WHEEL, zipped({"demo/__init__.py": b""}))
    file = await site.listed(hosted)
    assert await site.reader(read_files=True).read(file) is None
    assert site.stats == {READ_THROUGH_ARTIFACTORY: 1, UNREADABLE: 1}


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


async def test_a_file_from_pypis_page_is_not_looked_for_on_artifactory(
    site: Site,
) -> None:
    hosted = site.pypi.add_wheel("demo", "1.0", requires=["idna"])
    file = await site.listed(hosted, by_pypi=True)
    assert file.url == hosted.pypi_url
    assert stated(await site.reader(read_files=True).read(file)) == (["idna"], "", [])
    assert [str(request.url) for request in site.pypi.requests] == [
        f"{hosted.pypi_url}.metadata"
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
    assert set(site.asked(HOST)) == {hosted.artifactory_url}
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
    assert site.asked(FILES_HOST) == [hosted.pypi_url for hosted in sdists[:3]]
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
    reader = site.reader(read_files=True)
    found = await asyncio.gather(*(reader.read(file) for file in files))
    assert [stated(each) for each in found] == [(["idna"], "", SETUPTOOLS)] * 8
    assert len(pypi_warnings(caplog)) == 1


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


@pytest.mark.parametrize("outermost_first", [True, False])
async def test_the_outermost_requires_txt_is_the_one_of_the_sdist(
    site: Site, *, outermost_first: bool
) -> None:
    own = {"demo.egg-info/requires.txt": b"idna\n"}
    vendored = {"demo/_vendor/other.egg-info/requires.txt": b"other-dependency\n"}
    members = {
        "PKG-INFO": core_metadata("demo", "1.0"),
        **(own | vendored if outermost_first else vendored | own),
    }
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    assert stated(await site.reader().read(file)) == (["idna"], "", SETUPTOOLS)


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


async def test_a_wheel_that_cannot_be_read_does_not_speak_for_the_sdist(
    site: Site,
) -> None:
    broken = site.pypi.add(WHEEL, b"not a zip file")
    members = {"PKG-INFO": core_metadata("demo", "1.0")}
    file = await site.listed(site.pypi.add_sdist("demo", "1.0", members))
    found = await site.reader().read(file, (await site.listed(broken), file))
    assert stated(found) == ([], "", SETUPTOOLS)
    assert site.stats[UNSTATED] == 1
    assert FROM_SIBLING not in site.stats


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
    assert await site.reader().read(file) is None
    assert site.stats == {UNREADABLE: 1}


@pytest.mark.parametrize("filename", ["demo-1.0.tar.gz", "demo-1.0.zip"])
async def test_a_file_that_is_no_archive_is_unreadable(
    site: Site, filename: str
) -> None:
    file = await site.listed(site.pypi.add(filename, b"not an archive at all"))
    assert await site.reader(read_files=True).read(file) is None
    assert site.stats[UNREADABLE] == 1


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
