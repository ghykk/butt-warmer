# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Tests of reading a project's page in the simple index, as HTML and as JSON."""

import json
import random
import sys
import threading
import warnings
import weakref
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx
import pytest
from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag
from packaging.utils import canonicalize_name
from packaging.version import Version

from artiwarm.index import (
    ACCEPT,
    EMPTY,
    UNAVAILABLE,
    DistFile,
    IndexFormatError,
    Releases,
    file_key,
    parse,
)
from tests.fake_artifactory import REPO, URL
from tests.fake_pypi import (
    JSON_TYPE,
    PYPI_FILES,
    PYPI_SIMPLE,
    FakePyPI,
    core_metadata,
)

DEMO = canonicalize_name("demo")
PAGE_URL = f"{URL}/api/pypi/{REPO}/simple/demo/"
ARTIFACTORY_FILES = f"{URL}/api/pypi/{REPO}/packages/packages"
# Where a file is kept, on PyPI and in Artifactory alike.
FOLDER = "ab/cd/0123456789abcdef"
DIGEST = "5e" * 32
OTHER_DIGEST = "d1" * 32
WHEEL = "demo-1.0-py3-none-any.whl"
SDIST = "demo-1.0.tar.gz"
NEWER_SDIST = "demo-2.0.tar.gz"
# More digits than Python turns into a number.
ABSURD = "9" * 5000
# A link that is no URL to Python: its host has half a bracket.
UNREADABLE = f'<a href="//[/{NEWER_SDIST}">{NEWER_SDIST}</a>'


def link(filename: str, attributes: str = "", fragment: str = "") -> str:
    """Write a link to a file the way Artifactory does."""
    href = f"../../packages/packages/{FOLDER}/{filename}{fragment}"
    return f'<a href="{href}" {attributes} rel="internal">{filename}</a><br/>\n'


def read_html(*links: str, head: str = "") -> Releases:
    """Read a page of project demo that Artifactory wrote as HTML."""
    body = "".join(links)
    page = f"<!DOCTYPE html><html><head>{head}</head><body>\n{body}</body></html>"
    return parse(page, "text/html", PAGE_URL, DEMO)


def entry(filename: str, **fields: object) -> dict[str, object]:
    """Describe a file as a JSON page does; "_" in a field's name stands for "-"."""
    named = {name.replace("_", "-"): value for name, value in fields.items()}
    return {"filename": filename, "url": f"{PYPI_FILES}/{FOLDER}/{filename}", **named}


def read_json(
    *entries: dict[str, object], project: str = "demo", page_url: str = PAGE_URL
) -> Releases:
    """Read a JSON page that lists these files."""
    page = {"meta": {"api-version": "1.1"}, "name": project, "files": entries}
    return parse(json.dumps(page), JSON_TYPE, page_url, canonicalize_name(project))


def only(releases: Releases) -> DistFile:
    """Return the one file that a page lists."""
    [[file]] = releases.files.values()
    return file


def names(releases: Releases) -> list[str]:
    """Name the files of a page, release by release in the order of the page."""
    return [file.filename for files in releases.files.values() for file in files]


def named(filename: str) -> DistFile:
    """Return a file of that name on PyPI."""
    return DistFile(filename, f"{PYPI_FILES}/{FOLDER}/{filename}", Version("1.0"))


def made_up_links(count: int) -> list[str]:
    """Make up links, the same in every run, of which many are ordinary.

    Each is put together from parts of ordinary links and, a third of the time,
    from parts that give a link another meaning or none.
    """
    ordinary = [
        *("../", "./", "packages/", "ab/", "demo-1.0", ".tar.gz", "-", "_", "%2B"),
        *("a", "1", "~", "+", "!", "https://files.test/", "http://files.test/"),
    ]
    unusual = [
        *("/", ".", "..", "//", "https://", "http://", "HTTPS://", "files.test", ":"),
        *(":8080", "?", "#", ";", "=", "&", "@", "[", "]", "\\", " ", "\t", "\n"),
        *("\x00", "\x7f", "\xa0", "é", ""),
    ]
    parts = ordinary * 3 + unusual
    choose = random.Random(2026)  # noqa: S311 -- no secret: the same links in every run
    return [
        "".join(choose.choices(parts, k=choose.randint(1, 6))) for _ in range(count)
    ]


def requested(page_url: str, href: str) -> str | None:
    """Return the URL that a link on a page stands for, as urljoin resolves it.

    The fragment of a link is no part of the URL. There is no URL for a link
    that Python does not take for one or that httpx would not request.
    """
    try:
        url = urljoin(page_url, href.partition("#")[0])
        httpx.Request("GET", url)
    except (ValueError, httpx.InvalidURL):
        return None
    return url if url.isprintable() else None


def served(transport: httpx.MockTransport, url: str) -> Releases:
    """Read the page of project demo that a server answers with."""
    with httpx.Client(transport=transport) as client:
        response = client.get(url, headers={"Accept": ACCEPT})
    return parse(response.text, response.headers["Content-Type"], url, DEMO)


def test_json_is_asked_for_first_and_html_as_a_second_choice() -> None:
    first, *others = ACCEPT.split(", ")
    assert first == JSON_TYPE
    assert others
    assert all("html;q=0.0" in other for other in others)


# -- HTML -----------------------------------------------------------------------


def test_an_html_page_lists_each_file_with_its_absolute_url_and_digest() -> None:
    releases = read_html(
        link(WHEEL, fragment=f"#sha256={DIGEST}"),
        link(SDIST, fragment=f"#sha256={OTHER_DIGEST}"),
    )
    assert releases.files == {
        Version("1.0"): (
            DistFile(
                filename=WHEEL,
                url=f"{ARTIFACTORY_FILES}/{FOLDER}/{WHEEL}",
                version=Version("1.0"),
                sha256=DIGEST,
            ),
            DistFile(
                filename=SDIST,
                url=f"{ARTIFACTORY_FILES}/{FOLDER}/{SDIST}",
                version=Version("1.0"),
                sha256=OTHER_DIGEST,
            ),
        )
    }


def test_an_html_page_says_nothing_that_it_has_no_attribute_for() -> None:
    file = only(read_html(link(SDIST)))
    assert file.requires_python is None
    assert file.sha256 == ""
    assert file.size == 0
    assert not file.yanked
    assert not file.has_metadata
    assert file.metadata_sha256 == ""


def test_requires_python_in_html_is_read_without_its_entities() -> None:
    file = only(read_html(link(SDIST, 'data-requires-python="&gt;=3.8,&lt;4"')))
    assert file.requires_python == SpecifierSet(">=3.8,<4")


@pytest.mark.parametrize(
    "attribute", ['data-yanked=""', "data-yanked", 'data-yanked="it was broken"']
)
def test_a_link_with_a_yanked_attribute_is_a_withdrawn_file(attribute: str) -> None:
    assert only(read_html(link(SDIST, attribute))).yanked


@pytest.mark.parametrize(
    ("attributes", "digest"),
    [
        (f'data-dist-info-metadata="sha256={DIGEST}"', DIGEST),
        (f'data-core-metadata="sha256={DIGEST}"', DIGEST),
        ('data-dist-info-metadata="true"', ""),
        ('data-core-metadata="true"', ""),
        (f'data-core-metadata="md5={DIGEST[:32]}"', ""),
        # The older name counts only where the newer one is missing (PEP 714).
        (
            f'data-dist-info-metadata="true" data-core-metadata="sha256={DIGEST}"',
            DIGEST,
        ),
        (f'data-dist-info-metadata="sha256={DIGEST}" data-core-metadata="true"', ""),
    ],
)
def test_a_link_may_offer_the_metadata_as_a_file_of_its_own(
    attributes: str, digest: str
) -> None:
    file = only(read_html(link(WHEEL, attributes)))
    assert file.has_metadata
    assert file.metadata_sha256 == digest


def test_a_digest_that_is_not_sha256_is_not_taken_for_one() -> None:
    file = only(read_html(link(SDIST, fragment=f"#md5={DIGEST[:32]}")))
    assert file.sha256 == ""


def test_the_file_name_is_the_end_of_the_link_and_not_its_text() -> None:
    href = f"../../packages/packages/{FOLDER}/demo-1.0%2Blocal.tar.gz"
    file = only(read_html(f'<a href="{href}#sha256={DIGEST}">the sources</a>'))
    assert file.filename == "demo-1.0+local.tar.gz"
    assert file.version == Version("1.0+local")
    assert file.url == f"{ARTIFACTORY_FILES}/{FOLDER}/demo-1.0%2Blocal.tar.gz"
    assert file.key == f"{FOLDER}/demo-1.0+local.tar.gz"


def test_the_digest_is_taken_off_the_url_of_a_link() -> None:
    href = f"{PYPI_FILES}/{FOLDER}/{SDIST}#sha256={DIGEST}"
    file = only(read_html(f'<a href="{href}">{SDIST}</a>'))
    assert file.url == f"{PYPI_FILES}/{FOLDER}/{SDIST}"
    assert file.sha256 == DIGEST


def test_a_link_without_a_target_is_passed_over() -> None:
    releases = read_html("<a>nothing</a>", '<a href="">nothing</a>', link(SDIST))
    assert names(releases) == [SDIST]


def test_a_newer_minor_version_of_the_html_format_is_read_without_a_warning() -> None:
    head = '<meta name="pypi:repository-version" content="1.4">'
    assert names(read_html(link(SDIST), head=head)) == [SDIST]


@pytest.fixture
def threads_that_switch_all_the_time() -> Iterator[None]:
    """Let threads take turns after every few instructions, not every 5 ms."""
    usual = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(usual)


@pytest.mark.usefixtures("threads_that_switch_all_the_time")
def test_pages_read_in_several_threads_leave_the_warning_filters_alone() -> None:
    readers, rounds = 8, 20
    head = '<meta name="pypi:repository-version" content="1.4">'
    wanted = [f"demo-{number}.0.tar.gz" for number in range(40)]
    links = [link(filename) for filename in wanted]
    together = threading.Barrier(readers)

    def read() -> list[list[str]]:
        together.wait()
        return [names(read_html(*links, head=head)) for _ in range(rounds)]

    before = list(warnings.filters)
    with ThreadPoolExecutor(max_workers=readers) as pool:
        running = [pool.submit(read) for _ in range(readers)]
        # A warning that got past the filter was raised as an error in its thread.
        read_by_each = [reader.result() for reader in running]
    assert read_by_each == [[wanted] * rounds] * readers
    assert warnings.filters == before


@pytest.mark.parametrize(
    "content_type",
    [
        "text/html",
        "text/html; charset=UTF-8",
        "application/vnd.pypi.simple.v1+html",
        "Text/HTML",
        " text/html ;charset=utf-8",
    ],
)
def test_a_page_that_is_called_html_is_read_as_html(content_type: str) -> None:
    releases = parse(link(SDIST), content_type, PAGE_URL, DEMO)
    assert names(releases) == [SDIST]


@pytest.mark.parametrize(
    ("content_type", "called"),
    [
        ("application/json", "application/json"),
        ("application/json; charset=utf-8", "application/json"),
        ("text/json", "text/json"),
        ("text/plain", "text/plain"),
        ("application/vnd.pypi.simple.v2+json", "application/vnd.pypi.simple.v2+json"),
        ("xtext/html", "xtext/html"),
        ("application/xhtml+xml", "application/xhtml+xml"),
        ("application/json, text/html", "application/json, text/html"),
        ("charset=utf-8; text/html", "charset=utf-8"),
        ("", "nothing at all"),
    ],
)
@pytest.mark.parametrize(
    "page", [json.dumps({"files": [entry(SDIST)]}), link(SDIST)], ids=["JSON", "HTML"]
)
def test_a_page_that_pip_would_not_take_for_an_index_page_is_an_error(
    page: str, content_type: str, called: str
) -> None:
    # Read as HTML, JSON has no links, and would pass for a project without files.
    with pytest.raises(IndexFormatError, match="served as") as raised:
        parse(page, content_type, PAGE_URL, DEMO)
    assert str(raised.value) == f"index page for demo is served as {called}"


@pytest.mark.parametrize(
    "rest",
    [", text/html; charset=utf-8", " charset=utf-8", "x"],
    ids=["sent twice", "no semicolon", "a longer name"],
)
def test_a_content_type_is_known_by_how_it_starts_as_pip_knows_it(rest: str) -> None:
    # A header that was sent twice is handed over as one, joined by a comma.
    assert names(parse(link(SDIST), "text/html" + rest, PAGE_URL, DEMO)) == [SDIST]
    page = json.dumps({"files": [entry(WHEEL)]})
    assert names(parse(page, JSON_TYPE + rest, PAGE_URL, DEMO)) == [WHEEL]


@pytest.mark.parametrize(
    "page",
    [
        '<meta name="pypi:repository-version" content="2.0">' + link(SDIST),
        '<meta name="pypi:repository-version" content="one">' + link(SDIST),
        # The version is stated for the page, wherever a link cannot be read.
        UNREADABLE + '<meta name="pypi:repository-version" content="2.0">',
        '<meta name="pypi:repository-version" content="one">' + UNREADABLE,
        # A character reference that Python refuses to read.
        link(SDIST) + f'<a href="{NEWER_SDIST}&#{ABSURD};">{NEWER_SDIST}</a>',
    ],
    ids=["2.0", "one", "link and 2.0", "one and link", "character reference"],
)
def test_html_that_cannot_be_read_as_an_index_page_is_an_error(page: str) -> None:
    with pytest.raises(IndexFormatError, match="unreadable index page for demo"):
        parse(page, "text/html", PAGE_URL, DEMO)


def test_markup_that_an_older_python_gives_up_on_is_an_error_of_the_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def give_up(_parser: HTMLParser, _position: int) -> int:
        # What Python 3.11.4 and 3.12.7 do with "<![word"; newer patch
        # releases read it as a comment.
        msg = "unknown status keyword 'word' in marked section"
        raise AssertionError(msg)

    monkeypatch.setattr(HTMLParser, "parse_html_declaration", give_up)
    with pytest.raises(IndexFormatError, match="unreadable index page for demo"):
        parse("<![word]>" + link(SDIST), "text/html", PAGE_URL, DEMO)


@pytest.mark.parametrize(
    "href",
    [
        # No URL to Python: a host with half a bracket, or with a character
        # that stands for others, as U+2100 stands for "a/c".
        f"//[/{NEWER_SDIST}",
        f"https://[::1/{FOLDER}/{NEWER_SDIST}",
        f"http://files.test]/{FOLDER}/{NEWER_SDIST}",
        f"https://files\u2100.test/{FOLDER}/{NEWER_SDIST}",
        # A fragment that is not of the form name=value.
        f"../../packages/packages/{FOLDER}/{NEWER_SDIST}#sha256",
    ],
)
def test_an_html_link_that_cannot_be_read_is_passed_over_and_the_others_kept(
    href: str,
) -> None:
    head = '<meta name="pypi:repository-version" content="1.4">'
    first = link(
        WHEEL,
        f'data-requires-python="&gt;=3.8" data-core-metadata="sha256={DIGEST}"',
        fragment=f"#sha256={OTHER_DIGEST}",
    )
    last = link(SDIST, 'data-yanked="it was broken"', fragment=f"#sha256={DIGEST}")
    odd = f'<a href="{href}" data-yanked>{NEWER_SDIST}</a>'
    releases = read_html(first, odd, last, odd, head=head)
    assert names(releases) == [WHEEL, SDIST]
    # Every other link says what it says on a page that is read in one go.
    assert releases.files == read_html(first, last, head=head).files


# -- JSON -----------------------------------------------------------------------


def test_a_json_page_lists_each_file_with_its_size_and_digest() -> None:
    releases = read_json(
        entry(WHEEL, hashes={"sha256": DIGEST}, size=1234, requires_python=">=3.8"),
        entry(SDIST, hashes={"sha256": OTHER_DIGEST}, size=5678, yanked=False),
    )
    assert releases.files == {
        Version("1.0"): (
            DistFile(
                filename=WHEEL,
                url=f"{PYPI_FILES}/{FOLDER}/{WHEEL}",
                version=Version("1.0"),
                requires_python=SpecifierSet(">=3.8"),
                sha256=DIGEST,
                size=1234,
            ),
            DistFile(
                filename=SDIST,
                url=f"{PYPI_FILES}/{FOLDER}/{SDIST}",
                version=Version("1.0"),
                sha256=OTHER_DIGEST,
                size=5678,
            ),
        )
    }


def test_a_json_page_says_nothing_that_it_has_no_field_for() -> None:
    file = only(read_json(entry(SDIST)))
    assert file == named(SDIST)
    assert file.requires_python is None
    assert file.sha256 == ""
    assert file.size == 0
    assert not file.yanked
    assert not file.has_metadata
    assert file.metadata_sha256 == ""


def test_fields_without_a_value_are_as_good_as_left_out() -> None:
    file = only(read_json(entry(SDIST, requires_python=None, size=None, hashes={})))
    assert file == named(SDIST)


def test_fields_that_are_null_are_as_good_as_left_out() -> None:
    stated = entry(
        SDIST,
        requires_python=None,
        size=None,
        hashes=None,
        yanked=None,
        core_metadata=None,
        dist_info_metadata=None,
    )
    assert only(read_json(stated)) == named(SDIST)


def test_fields_that_are_not_used_are_passed_over() -> None:
    page = {
        "meta": {"api-version": "1.4", "project-status": {"status": "archived"}},
        "name": "demo",
        "versions": ["1.0"],
        "alternate-locations": ["https://mirror.test/simple/demo/"],
        "files": [
            entry(
                SDIST,
                upload_time="2026-01-02T03:04:05Z",
                gpg_sig=False,
                provenance=None,
            )
        ],
    }
    releases = parse(json.dumps(page), JSON_TYPE, PAGE_URL, DEMO)
    assert only(releases) == named(SDIST)


@pytest.mark.parametrize(
    "content_type",
    [
        JSON_TYPE,
        f"{JSON_TYPE}; charset=utf-8",
        f"  {JSON_TYPE} ;charset=utf-8",
        "Application/Vnd.PyPI.Simple.V1+JSON",
    ],
)
def test_the_content_type_of_json_may_have_parameters_and_any_case(
    content_type: str,
) -> None:
    page = json.dumps({"files": [entry(SDIST, size=5678)]})
    assert only(parse(page, content_type, PAGE_URL, DEMO)).size == 5678


@pytest.mark.parametrize("yanked", [True, "it was broken"])
def test_a_json_entry_may_be_withdrawn_with_or_without_a_reason(
    yanked: object,
) -> None:
    assert only(read_json(entry(SDIST, yanked=yanked))).yanked


@pytest.mark.parametrize("yanked", [False, "", None])
def test_a_json_entry_is_not_withdrawn_by_a_value_that_is_false_or_empty(
    yanked: object,
) -> None:
    assert not only(read_json(entry(SDIST, yanked=yanked))).yanked


@pytest.mark.parametrize(
    ("fields", "digest"),
    [
        ({"core_metadata": {"sha256": DIGEST}}, DIGEST),
        ({"core_metadata": True}, ""),
        ({"core_metadata": {"blake2b": DIGEST}}, ""),
        ({"dist_info_metadata": {"sha256": DIGEST}}, DIGEST),
        ({"dist_info_metadata": True}, ""),
        # The older name counts only where the newer one is missing (PEP 714).
        (
            {
                "dist_info_metadata": {"sha256": OTHER_DIGEST},
                "core_metadata": {"sha256": DIGEST},
            },
            DIGEST,
        ),
        ({"dist_info_metadata": {"sha256": DIGEST}, "core_metadata": True}, ""),
        ({"dist_info_metadata": {"sha256": DIGEST}, "core_metadata": None}, DIGEST),
        # As pip reads it, digests say that the file exists, even when none is
        # named.
        ({"core_metadata": {}}, ""),
        ({"dist_info_metadata": {}}, ""),
        ({"dist_info_metadata": {"sha256": DIGEST}, "core_metadata": {}}, ""),
        ({"dist_info_metadata": False, "core_metadata": {}}, ""),
    ],
)
def test_a_json_entry_may_offer_the_metadata_as_a_file_of_its_own(
    fields: dict[str, object], digest: str
) -> None:
    file = only(read_json(entry(WHEEL, **fields)))
    assert file.has_metadata
    assert file.metadata_sha256 == digest


@pytest.mark.parametrize(
    "fields",
    [
        {"core_metadata": False},
        {"dist_info_metadata": False},
        # The newer name decides, also when it says no.
        {"core_metadata": False, "dist_info_metadata": {"sha256": DIGEST}},
        {"core_metadata": False, "dist_info_metadata": True},
    ],
)
def test_a_json_entry_may_say_that_there_is_no_metadata_file(
    fields: dict[str, object],
) -> None:
    file = only(read_json(entry(WHEEL, **fields)))
    assert not file.has_metadata
    assert file.metadata_sha256 == ""


def test_a_json_page_may_start_with_a_byte_order_mark() -> None:
    page = json.dumps({"files": [entry(SDIST)]}).encode("utf-8-sig")
    response = httpx.Response(200, headers={"Content-Type": JSON_TYPE}, content=page)
    assert response.text.startswith("\ufeff")
    assert only(parse(response.text, JSON_TYPE, PAGE_URL, DEMO)) == named(SDIST)


def test_a_page_without_a_version_is_read_as_version_1() -> None:
    page = json.dumps({"files": [entry(SDIST)]})
    assert names(parse(page, JSON_TYPE, PAGE_URL, DEMO)) == [SDIST]


@pytest.mark.parametrize("version", ["1.0", "1.4", "1.99"])
def test_a_newer_minor_version_of_the_json_format_is_read(version: str) -> None:
    page = json.dumps({"meta": {"api-version": version}, "files": [entry(SDIST)]})
    assert names(parse(page, JSON_TYPE, PAGE_URL, DEMO)) == [SDIST]


@pytest.mark.parametrize("version", ["2.0", "10.0", "0.9"])
def test_another_major_version_of_the_json_format_is_an_error(version: str) -> None:
    page = json.dumps({"meta": {"api-version": version}, "files": [entry(SDIST)]})
    with pytest.raises(IndexFormatError, match=f"demo has API version {version}"):
        parse(page, JSON_TYPE, PAGE_URL, DEMO)


@pytest.mark.parametrize(
    "page",
    [
        "",
        "<!DOCTYPE html><html></html>",
        '{"files": [',
        "[]",
        "{}",
        '{"files": "none"}',
        '{"files": {}}',
        '{"files": null}',
        '{"files": [], "meta": {"api-version": 1}}',
    ],
)
def test_json_of_the_wrong_shape_is_an_error(page: str) -> None:
    with pytest.raises(IndexFormatError, match="unreadable index page for demo"):
        parse(page, JSON_TYPE, PAGE_URL, DEMO)


@pytest.mark.parametrize(
    "odd",
    [
        NEWER_SDIST,
        None,
        [],
        {"filename": NEWER_SDIST},
        {"url": NEWER_SDIST},
        {"filename": None, "url": NEWER_SDIST},
        {"filename": NEWER_SDIST, "url": None},
        {"filename": NEWER_SDIST, "url": 2},
        {"filename": NEWER_SDIST, "url": "x", "size": "big"},
        {"filename": NEWER_SDIST, "url": "x", "hashes": []},
        {"filename": NEWER_SDIST, "url": "x", "hashes": {"sha256": None}},
        {"filename": NEWER_SDIST, "url": "x", "yanked": []},
        {"filename": NEWER_SDIST, "url": "x", "requires-python": 3},
        {"filename": NEWER_SDIST, "url": "x", "core-metadata": []},
    ],
)
def test_a_json_entry_of_the_wrong_shape_is_passed_over_and_the_others_kept(
    odd: object,
) -> None:
    page = json.dumps({"files": [entry(SDIST), odd, entry(WHEEL)]})
    assert names(parse(page, JSON_TYPE, PAGE_URL, DEMO)) == [SDIST, WHEEL]
    alone = json.dumps({"files": [odd]})
    assert not parse(alone, JSON_TYPE, PAGE_URL, DEMO)


# -- both formats ---------------------------------------------------------------


@pytest.mark.parametrize(
    "stated",
    [
        "python 3",
        ">=3.x",
        "3.8+",
        # A version that Python refuses to read, wherever it stands.
        pytest.param(f">={ABSURD}", id=">=absurd"),
        pytest.param(f"=={ABSURD}.*", id="==absurd.*"),
        pytest.param(f"!={ABSURD}.*", id="!=absurd.*"),
        pytest.param(f"==={ABSURD}", id="===absurd"),
        pytest.param(f">=3.8,=={ABSURD}.*", id=">=3.8,==absurd.*"),
        pytest.param(f"=={ABSURD}.*,<3", id="==absurd.*,<3"),
    ],
)
def test_an_invalid_requires_python_is_ignored_and_the_file_kept(stated: str) -> None:
    in_html = only(read_html(link(SDIST, f'data-requires-python="{stated}"')))
    in_json = only(read_json(entry(SDIST, requires_python=stated)))
    assert in_html.filename == in_json.filename == SDIST
    assert in_html.requires_python is None
    assert in_json.requires_python is None


@pytest.mark.parametrize(
    "stated", ["==3.*", "!=3.0.*,>=2.7", "~=3.8", "===3.12.4", ">=3.8,===3.x"]
)
def test_a_requires_python_with_a_wildcard_or_an_arbitrary_version_is_kept(
    stated: str,
) -> None:
    in_html = only(read_html(link(SDIST, f'data-requires-python="{stated}"')))
    in_json = only(read_json(entry(SDIST, requires_python=stated)))
    assert in_html.requires_python == in_json.requires_python == SpecifierSet(stated)


@pytest.mark.parametrize(
    "url",
    [
        f"{PYPI_FILES}/{FOLDER}/{SDIST}",
        f"http://mirror.test/{SDIST}",
        f"{ARTIFACTORY_FILES}/{FOLDER}/{SDIST}?x=../y",
    ],
)
def test_an_absolute_url_is_kept_as_it_is(url: str) -> None:
    assert only(read_json(entry(SDIST, url=url))).url == url


@pytest.mark.parametrize(
    "url",
    [f"{PYPI_FILES}/{FOLDER}/{SDIST}", f"../../packages/packages/{FOLDER}/{SDIST}"],
)
def test_the_digest_is_taken_off_the_url_of_a_json_entry(url: str) -> None:
    file = only(read_json(entry(SDIST, url=f"{url}#sha256={DIGEST}")))
    assert file.url == urljoin(PAGE_URL, url)
    assert file.sha256 == DIGEST
    assert file.key == f"{FOLDER}/{SDIST}"


@pytest.mark.parametrize(
    ("hashes", "fragment", "digest"),
    [
        # The digest that the entry states for itself comes first.
        ({"sha256": OTHER_DIGEST}, f"#sha256={DIGEST}", OTHER_DIGEST),
        ({"md5": DIGEST[:32]}, f"#sha256={DIGEST}", DIGEST),
        ({}, f"#sha256={DIGEST}", DIGEST),
        (None, f"#SHA256={DIGEST}", DIGEST),
        # Not a sha256 digest, and still no part of the URL.
        (None, f"#md5={DIGEST[:32]}", ""),
        (None, "#egg=demo", ""),
        (None, "#sha256", ""),
        (None, "#", ""),
    ],
)
def test_the_fragment_of_a_json_url_is_left_off_and_read_if_it_is_a_digest(
    hashes: dict[str, str] | None, fragment: str, digest: str
) -> None:
    url = f"{PYPI_FILES}/{FOLDER}/{SDIST}"
    file = only(read_json(entry(SDIST, url=url + fragment, hashes=hashes)))
    assert file.url == url
    assert file.sha256 == digest


def test_a_url_that_is_only_a_fragment_is_the_url_of_the_page() -> None:
    file = only(read_json(entry(SDIST, url=f"#sha256={DIGEST}")))
    assert file.url == PAGE_URL
    assert file.sha256 == DIGEST


def test_a_relative_url_is_resolved_against_the_url_of_the_page() -> None:
    releases = read_json(
        entry(WHEEL, url=f"../../packages/packages/{FOLDER}/{WHEEL}"),
        entry(SDIST, url=f"../../packages/packages/{FOLDER}/{SDIST}"),
        entry("demo-2.0.tar.gz", url="demo-2.0.tar.gz"),
        entry("demo-3.0.tar.gz", url="/files/demo-3.0.tar.gz"),
    )
    assert [file.url for files in releases.files.values() for file in files] == [
        f"{ARTIFACTORY_FILES}/{FOLDER}/{WHEEL}",
        f"{ARTIFACTORY_FILES}/{FOLDER}/{SDIST}",
        f"{PAGE_URL}demo-2.0.tar.gz",
        "https://artifactory.test/files/demo-3.0.tar.gz",
    ]


@pytest.mark.parametrize(
    "page_url", [PAGE_URL, PAGE_URL.removesuffix("/"), "https://mirror.test"]
)
@pytest.mark.parametrize(
    "href",
    [
        # What Artifactory and other servers write.
        f"../../packages/packages/{FOLDER}/{SDIST}",
        f"../{SDIST}",
        f"./{SDIST}",
        f"./../{SDIST}",
        SDIST,
        f"files/{SDIST}",
        f"files/{SDIST}?download=1",
        f"../../../../../../../../{SDIST}",
        f"https://files.test/{FOLDER}/{SDIST}",
        f"http://files.test:8080/{FOLDER}/{SDIST}",
        # What nobody writes, and still has one meaning.
        f"/files/{SDIST}",
        f"//mirror.test/files/{SDIST}",
        f"?file={SDIST}",
        f"{SDIST}?",
        f"files/{SDIST};",
        f"files//{SDIST}",
        f"..//{SDIST}",
        "files//",
        f" {SDIST}",
        f"files/ {SDIST}",
        f"files\t/{SDIST}",
        f"\n{SDIST}",
        " ",
        "https://",
        "http://",
        f"https:///files/{SDIST}",
        f"https:{SDIST}",
        f"https://files.test//{SDIST}",
        f"https://files.test/./{SDIST}",
        f"https://files.test/../{SDIST}",
        f"https://files.test/{SDIST}?",
        f"HTTPS://files.test/{SDIST}",
        f"../../files/./{SDIST}",
        f"../../files/../{SDIST}",
        f"files/.hidden/{SDIST}",
        f".hidden/{SDIST}",
        f"..files/{SDIST}",
        f"c:files/{SDIST}",
        f"files/c:{SDIST}",
        "..",
        ".",
        "../",
        "./",
        "",
    ],
)
def test_a_url_is_resolved_as_urljoin_resolves_it(page_url: str, href: str) -> None:
    file = only(read_json(entry(SDIST, url=href), page_url=page_url))
    assert file.url == urljoin(page_url, href)


@pytest.mark.parametrize(
    "page_url",
    [
        PAGE_URL,
        PAGE_URL.removesuffix("/"),
        "https://mirror.test",
        "http://mirror.test:8080/simple//demo/?format=json",
    ],
)
def test_any_link_is_resolved_as_urljoin_resolves_it(page_url: str) -> None:
    links = {
        f"demo-{number}.tar.gz": href for number, href in enumerate(made_up_links(4000))
    }
    releases = read_json(
        *(entry(filename, url=href) for filename, href in links.items()),
        page_url=page_url,
    )
    listed = {
        file.filename: file.url for files in releases.files.values() for file in files
    }
    assert listed == {
        filename: url
        for filename, href in links.items()
        if (url := requested(page_url, href)) is not None
    }
    assert 0 < len(listed) < len(links)


def test_every_file_that_a_page_of_made_up_links_lists_can_be_used() -> None:
    hrefs = made_up_links(4000)
    releases = read_json(*(entry(SDIST, url=href) for href in hrefs))
    listed = releases.files[Version("1.0")]
    assert 0 < len(listed) < len(hrefs)
    for file in listed:
        assert file.url.isprintable()
        assert httpx.Request("GET", file.url).url == file.url
        assert "#" not in file.url
        assert file.key == file_key(file.url)
        assert file.tags == frozenset()
        assert file.build == ()


@pytest.mark.parametrize(
    "url",
    [
        # No URL to Python: a host with half a bracket.
        f"//[/{NEWER_SDIST}",
        f"https://[files.test/{FOLDER}/{NEWER_SDIST}",
        f"http://files.test]/{FOLDER}/{NEWER_SDIST}",
        # Characters that httpx refuses to put into a request.
        f"files\x00/{NEWER_SDIST}",
        f"../../packages/packages/\x1b{FOLDER}/{NEWER_SDIST}",
        f"https://files.test/\x7f/{NEWER_SDIST}",
        f"{NEWER_SDIST}?file=\x01",
        # A port, a number or a name of the host, or a length that it refuses.
        f"https://files.test:https/{FOLDER}/{NEWER_SDIST}",
        f"https://1.2.3.999/{FOLDER}/{NEWER_SDIST}",
        f"https://xn--a/{FOLDER}/{NEWER_SDIST}",
        f"https://xn--\xe9.test/{FOLDER}/{NEWER_SDIST}",
        f"https://files.test/{'x' * 66_000}/{NEWER_SDIST}",
        f"../../packages/{'x' * 66_000}/{NEWER_SDIST}",
        # A host that it takes on its own and not with the name of the file.
        f"https://{'x' * 65_520}/{NEWER_SDIST}",
    ],
)
def test_a_file_whose_url_cannot_be_requested_is_passed_over_and_the_others_kept(
    url: str,
) -> None:
    releases = read_json(entry(SDIST), entry(NEWER_SDIST, url=url), entry(WHEEL))
    assert names(releases) == [SDIST, WHEEL]


@pytest.mark.parametrize("host", ["files.test:https", "1.2.3.999", "xn--a"])
def test_every_file_of_a_host_that_cannot_be_requested_is_passed_over(
    host: str,
) -> None:
    there = [
        entry(filename, url=f"https://{host}/{FOLDER}/{filename}")
        for filename in (NEWER_SDIST, "demo-3.0.tar.gz", "demo-4.0.tar.gz")
    ]
    releases = read_json(entry(SDIST), *there, entry(WHEEL))
    assert names(releases) == [SDIST, WHEEL]


def test_an_html_link_that_httpx_would_not_request_is_passed_over() -> None:
    odd = f'<a href="files\x01/{NEWER_SDIST}">{NEWER_SDIST}</a>'
    assert names(read_html(link(SDIST), odd, link(WHEEL))) == [SDIST, WHEEL]


def test_versions_are_listed_newest_first() -> None:
    releases = read_json(
        entry("demo-1.0.tar.gz"),
        entry("demo-10.0.tar.gz"),
        entry("demo-2.0rc1.tar.gz"),
        entry("demo-2.0.tar.gz"),
        entry("demo-1.0.post1.tar.gz"),
        entry("demo-9.9.dev0.tar.gz"),
    )
    assert [str(version) for version in releases.versions] == [
        "10.0",
        "9.9.dev0",
        "2.0",
        "2.0rc1",
        "1.0.post1",
        "1.0",
    ]
    assert set(releases.versions) == set(releases.files)


def test_the_files_of_a_release_are_kept_together_in_the_order_of_the_page() -> None:
    releases = read_json(
        entry("demo-2.0.tar.gz"),
        entry("demo-1.0-cp312-cp312-win_amd64.whl"),
        entry("demo-2.0-py3-none-any.whl"),
        entry("demo-1.0.tar.gz"),
        entry("demo-1.0-py3-none-any.whl"),
    )
    assert releases
    assert releases.count == 5
    assert releases.versions == (Version("2.0"), Version("1.0"))
    assert [file.filename for file in releases.files[Version("2.0")]] == [
        "demo-2.0.tar.gz",
        "demo-2.0-py3-none-any.whl",
    ]
    assert [file.filename for file in releases.files[Version("1.0")]] == [
        "demo-1.0-cp312-cp312-win_amd64.whl",
        "demo-1.0.tar.gz",
        "demo-1.0-py3-none-any.whl",
    ]


def test_two_spellings_of_a_version_are_one_release() -> None:
    releases = read_json(
        entry("demo-1.0.tar.gz"),
        entry("demo-1.0.0-py3-none-any.whl"),
        entry("demo-v1.tar.gz"),
    )
    assert releases.versions == (Version("1.0"),)
    assert releases.count == 3
    assert len(releases.files[Version("1")]) == 3


def test_a_page_without_files_is_a_project_without_releases() -> None:
    for releases in (read_html(), read_json(), EMPTY):
        assert not releases
        assert releases.files == {}
        assert releases.versions == ()
        assert releases.count == 0


def test_a_page_that_could_not_be_read_is_empty_and_not_the_empty_page() -> None:
    assert not UNAVAILABLE
    assert UNAVAILABLE.files == {}
    assert UNAVAILABLE.versions == ()
    assert UNAVAILABLE.count == 0
    assert UNAVAILABLE is not EMPTY
    assert UNAVAILABLE != EMPTY


def test_what_is_known_about_a_page_is_kept_for_that_page_alone() -> None:
    first, second = read_json(entry(SDIST)), read_json(entry(SDIST))
    known = weakref.WeakKeyDictionary[Releases, str]()
    known[first] = "the first page"
    assert first.files == second.files
    assert first != second
    assert known.get(first) == "the first page"
    assert known.get(second) is None


@pytest.mark.parametrize(
    "filename",
    [
        # Another project's.
        "other-1.0.tar.gz",
        "other-1.0-py3-none-any.whl",
        "demo_extras-1.0.tar.gz",
        "demo_extras-1.0-py3-none-any.whl",
        "demo-extras-1.0.tar.gz",
        # No version that pip reads.
        "demo.tar.gz",
        "demo-latest.tar.gz",
        "demo-latest-py3-none-any.whl",
        "demo-1.0-final.zip",
        pytest.param(f"demo-{ABSURD}.tar.gz", id="an sdist of an absurd version"),
        pytest.param(
            f"demo-{ABSURD}-py3-none-any.whl", id="a wheel of an absurd version"
        ),
        # Not the name of a wheel.
        "demo-1.0.whl",
        "demo-1.0-py3-none.whl",
        "demo-1.0-1-py3-none-any-extra.whl",
        "demo-1.0-final-py3-none-any.whl",
        pytest.param(f"demo-1.0-{ABSURD}-py3-none-any.whl", id="an absurd build tag"),
        # Formats that pip does not or no longer install, and files that are no
        # packages.
        "demo-1.0-py3.12.egg",
        "demo-1.0.win-amd64.exe",
        "demo-1.0.win-amd64.msi",
        "demo-1.0.egg",
        "demo-1.0.exe",
        "demo-1.0.msi",
        "demo-1.0.tar.Z",
        "demo-1.0.tar.zst",
        "demo-1.0.TAR.GZ",
        "demo-1.0.gz",
        "demo-1.0.bz2",
        "demo-1.0.xz",
        "demo-1.0.rpm",
        "demo-1.0.tar.gz.asc",
        "demo-1.0-py3-none-any.whl.metadata",
    ],
)
def test_a_file_that_pip_would_not_install_for_the_project_is_left_out(
    filename: str,
) -> None:
    in_json = read_json(entry(filename), entry(SDIST))
    in_html = read_html(link(filename), link(SDIST))
    assert names(in_json) == names(in_html) == [SDIST]
    assert in_json.count == in_html.count == 1


@pytest.mark.parametrize("extension", [".tar.gz", ".zip"])
def test_an_sdist_is_listed_in_the_archive_formats_that_are_read(
    extension: str,
) -> None:
    filename = f"demo-1.0{extension}"
    in_json = only(read_json(entry(filename)))
    in_html = only(read_html(link(filename)))
    assert in_json.filename == in_html.filename == filename
    assert in_json.version == in_html.version == Version("1.0")
    assert not in_json.is_wheel


@pytest.mark.parametrize(
    "extension",
    [
        *(".tgz", ".tar", ".tar.bz2", ".tbz"),
        *(".tar.xz", ".txz", ".tlz", ".tar.lz", ".tar.lzma"),
    ],
)
def test_an_sdist_in_an_archive_format_that_is_not_read_is_left_out(
    extension: str,
) -> None:
    # pip installs from these as well. Listed, such a file would stand in for
    # a readable sdist of its release, and its dependencies would be unknown.
    filename = f"demo-1.0{extension}"
    in_json = read_json(entry(filename), entry("demo-1.0.zip"))
    in_html = read_html(link(filename), link("demo-1.0.zip"))
    assert names(in_json) == names(in_html) == ["demo-1.0.zip"]
    assert in_json.count == in_html.count == 1


@pytest.mark.parametrize(
    ("project", "filename", "version"),
    [
        ("demo", "demo-1.0.tar.gz", "1.0"),
        ("demo", "demo-1.0.zip", "1.0"),
        ("demo", "Demo-1.0.tar.gz", "1.0"),
        ("demo", "DEMO-1.0-py3-none-any.whl", "1.0"),
        ("demo", "demo-1.0-1-py3-none-any.whl", "1.0"),
        ("demo", "demo-1!2.0.tar.gz", "1!2.0"),
        ("demo", "demo-1.0+local.1.tar.gz", "1.0+local.1"),
        # Hyphens in the version, as old releases have them.
        ("demo", "demo-1.0-1.tar.gz", "1.0.post1"),
        ("demo", "demo-2.0-rc1.zip", "2.0rc1"),
        ("pymupdf", "PyMuPDF-1.14.19.post-2.tar.gz", "1.14.19.post2"),
        # Hyphens in the name, however they are written.
        ("foo-bar", "foo-bar-1.0.tar.gz", "1.0"),
        ("foo-bar", "foo_bar-1.0.tar.gz", "1.0"),
        ("foo-bar", "Foo.Bar-1.0.zip", "1.0"),
        ("foo-bar", "foo-bar-1.0-1.tar.gz", "1.0.post1"),
        ("foo-bar", "foo_bar-2.0-rc1.zip", "2.0rc1"),
        ("foo-bar", "Foo_Bar-1.0-py3-none-any.whl", "1.0"),
        ("a-b-c", "a-b_c-2.0.post-1.tar.gz", "2.0.post1"),
    ],
)
def test_the_version_is_what_follows_the_name_of_the_project(
    project: str, filename: str, version: str
) -> None:
    file = only(read_json(entry(filename), project=project))
    assert file.filename == filename
    assert file.version == Version(version)


@pytest.mark.parametrize(
    ("project", "filename"),
    [
        ("foo", "foo-bar-1.0.tar.gz"),
        ("foo", "foo_bar-1.0.tar.gz"),
        ("foo", "foo_bar-1.0-py3-none-any.whl"),
        ("foo-bar", "foo-1.0.tar.gz"),
        ("foo-bar", "foo-bar-baz-1.0.tar.gz"),
        ("foo-bar", "foo_bar_baz-1.0-py3-none-any.whl"),
    ],
)
def test_a_project_does_not_get_the_files_of_one_with_a_similar_name(
    project: str, filename: str
) -> None:
    assert not read_json(entry(filename), project=project)


# -- one file -------------------------------------------------------------------


def test_a_wheel_is_told_from_an_sdist_by_the_end_of_its_name() -> None:
    assert named(WHEEL).is_wheel
    assert not named(SDIST).is_wheel
    assert not named("demo-1.0.zip").is_wheel
    assert not named("demo.whl-1.0.tar.gz").is_wheel


def test_a_wheel_has_the_tags_of_its_name() -> None:
    tags = "cp312-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64"
    assert named(f"demo-1.0-{tags}.whl").tags == parse_tag(tags)
    assert named(WHEEL).tags == parse_tag("py3-none-any")
    assert len(named("demo-1.0-py2.py3-none-any.whl").tags) == 2


def test_an_sdist_has_no_tags_and_no_build_tag() -> None:
    assert named(SDIST).tags == frozenset()
    assert named(SDIST).build == ()


def test_the_build_tag_of_a_wheel_orders_by_its_number() -> None:
    first, second, second_b, tenth = (
        named(WHEEL),
        named("demo-1.0-2-py3-none-any.whl"),
        named("demo-1.0-2b-py3-none-any.whl"),
        named("demo-1.0-10-py3-none-any.whl"),
    )
    assert first.build == ()
    assert second.build == (2, "")
    assert second_b.build == (2, "b")
    assert tenth.build == (10, "")
    assert first.build < second.build < second_b.build < tenth.build
    assert second.tags == first.tags


@pytest.mark.parametrize(
    "filename",
    [
        "demo-1.0-py3-none.whl",
        "demo-1.0-final-py3-none-any.whl",
        "demo-latest-py3-none-any.whl",
        "de mo-1.0-py3-none-any.whl",
        pytest.param(f"demo-{ABSURD}-py3-none-any.whl", id="an absurd version"),
        pytest.param(f"demo-1.0-{ABSURD}-py3-none-any.whl", id="an absurd build tag"),
    ],
)
def test_a_wheel_with_a_name_that_is_not_valid_has_no_tags(filename: str) -> None:
    assert named(filename).is_wheel
    assert named(filename).tags == frozenset()
    assert named(filename).build == ()


@pytest.mark.parametrize(
    ("url", "key"),
    [
        (f"{PYPI_FILES}/{FOLDER}/{SDIST}", f"{FOLDER}/{SDIST}"),
        (f"{ARTIFACTORY_FILES}/{FOLDER}/{SDIST}", f"{FOLDER}/{SDIST}"),
        (
            f"{PYPI_FILES}/{FOLDER}/{SDIST}?download=1#sha256={DIGEST}",
            f"{FOLDER}/{SDIST}",
        ),
        (
            f"{PYPI_FILES}/{FOLDER}/demo-1.0%2Blocal.tar.gz",
            f"{FOLDER}/demo-1.0+local.tar.gz",
        ),
        (f"{ARTIFACTORY_FILES}/{FOLDER}/demo-1%211.0.zip", f"{FOLDER}/demo-1!1.0.zip"),
        # The layout of PyPI before files were kept by their digest.
        (f"{PYPI_FILES}/source/d/demo/{SDIST}", f"source/d/demo/{SDIST}"),
        (f"{ARTIFACTORY_FILES}/source/d/demo/{SDIST}", f"source/d/demo/{SDIST}"),
        # Not the layout of PyPI at all.
        (f"https://mirror.test/files/demo/{SDIST}", f"files/demo/{SDIST}"),
        (f"https://mirror.test/{SDIST}", SDIST),
    ],
)
def test_a_file_is_known_by_its_path_below_packages(url: str, key: str) -> None:
    assert file_key(url) == key
    assert DistFile(SDIST, url, Version("1.0")).key == key


# -- as the servers write their pages -------------------------------------------


@pytest.mark.parametrize("fmt", ["html", "json"])
def test_a_page_that_artifactory_serves_is_read_in_either_format(fmt: str) -> None:
    pypi = FakePyPI(json_index=fmt == "json", sidecars=True)
    wheel = pypi.add_wheel("demo", "1.0", requires_python=">=3.8,<4")
    sdist = pypi.add_sdist(
        "demo", "1.0", {"PKG-INFO": core_metadata("demo", "1.0")}, yanked=True
    )
    releases = served(pypi.artifactory(), PAGE_URL)
    assert releases.files == {
        Version("1.0"): (
            DistFile(
                filename=wheel.filename,
                url=wheel.artifactory_url,
                version=Version("1.0"),
                requires_python=SpecifierSet(">=3.8,<4"),
                sha256=wheel.sha256,
                size=len(wheel.content) if fmt == "json" else 0,
                has_metadata=True,
                metadata_sha256=wheel.metadata_sha256,
            ),
            DistFile(
                filename=sdist.filename,
                url=sdist.artifactory_url,
                version=Version("1.0"),
                sha256=sdist.sha256,
                size=len(sdist.content) if fmt == "json" else 0,
                yanked=True,
            ),
        )
    }


def test_a_file_has_the_same_key_on_pypi_and_in_artifactory() -> None:
    pypi = FakePyPI()
    wheel = pypi.add_wheel("demo", "1.0+local")
    from_artifactory = only(served(pypi.artifactory(), PAGE_URL))
    from_pypi = only(served(pypi.pypi(), f"{PYPI_SIMPLE}/demo/"))
    assert from_artifactory.url == wheel.artifactory_url
    assert from_pypi.url == wheel.pypi_url
    assert from_artifactory.key == from_pypi.key == wheel.key
