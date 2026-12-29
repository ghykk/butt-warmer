# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

import pytest

from artiwarm.artifactory import (
    ELSEWHERE,
    Artifactory,
    ArtifactoryError,
    Attempt,
    Cached,
)
from artiwarm.config import ArtifactoryConfig, Method
from artiwarm.http import Http
from artiwarm.index import ACCEPT
from tests.fake_artifactory import REPO, URL, FakeArtifactory
from tests.helpers import Clock

WHEEL = "demo-1.0-py3-none-any.whl"


async def test_a_cached_file_is_found_through_the_storage_api(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL, b"content")
    assert await art.lookup(file.key) is None
    fake.store(file)
    found = await art.lookup(file.key)
    assert found == Cached(f"packages/{file.key}", 7, file.sha256)
    assert not fake.sent("HEAD", URL)


async def test_looking_in_the_cache_does_not_fetch_the_file(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = set(Method)
    file = fake.add(WHEEL)
    assert await art.lookup(file.key) is None
    assert not fake.holds(file)


@pytest.mark.parametrize("layout", ["packages/", "", "packages/packages/"])
async def test_where_files_sit_in_the_cache_is_found_out_once(
    fake: FakeArtifactory, art: Artifactory, layout: str
) -> None:
    fake.layout = layout
    file = fake.add(WHEEL)
    fake.store(file)
    assert art.layout is None
    found = await art.lookup(file.key)
    assert found is not None
    assert found.path == layout + file.key
    assert art.layout == layout
    asked = len(fake.requests)
    await art.lookup(file.key)
    assert len(fake.requests) == asked + 1


async def test_a_layout_from_an_earlier_run_is_not_searched_for_again(
    fake: FakeArtifactory, art: Artifactory, http: Http
) -> None:
    fake.layout = ""
    art = Artifactory(art.cfg, http, layout="")
    file = fake.add(WHEEL)
    assert await art.lookup(file.key) is None
    assert len(fake.requests) == 1


@pytest.mark.parametrize("status", [400, 403, 500])
async def test_without_the_storage_api_the_cache_is_asked_directly(
    fake: FakeArtifactory, art: Artifactory, status: int
) -> None:
    fake.storage_status = status
    file = fake.add(WHEEL, b"content")
    other = fake.add("other-2.0.tar.gz")
    fake.store(file)
    found = await art.lookup(file.key)
    assert found == Cached(f"packages/{file.key}", 7, file.sha256)
    assert await art.lookup(other.key) is None
    # The storage API is given up on after its first refusal.
    assert len(fake.sent("GET", "/api/storage/")) == 1


async def test_a_cache_that_cannot_be_read_at_all_is_an_error(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.storage_status = 403
    fake.cache_status = 403
    with pytest.raises(ArtifactoryError, match="cannot see what is cached"):
        await art.lookup("aa/bb/cc/" + WHEEL)


@pytest.mark.parametrize("storage_status", [200, 403])
async def test_rejected_credentials_are_an_error(
    fake: FakeArtifactory, art: Artifactory, storage_status: int
) -> None:
    fake.token = "secret"  # noqa: S105
    fake.storage_status = storage_status
    with pytest.raises(ArtifactoryError, match="rejected the credentials"):
        await art.lookup("aa/bb/cc/" + WHEEL)
    with pytest.raises(ArtifactoryError, match="rejected the credentials"):
        await art.get_index("demo")


async def test_the_index_is_asked_for_in_every_format_we_read(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    await art.get_index("demo")
    request = fake.requests[-1]
    assert request.url == f"{URL}/api/pypi/{REPO}/simple/demo/"
    assert request.headers["Accept"] == ACCEPT


def test_a_file_url_is_the_one_in_the_index(art: Artifactory) -> None:
    url = art.file_url("aa/bb/cc/demo-1.0+local.tar.gz")
    path = "packages/packages/aa/bb/cc/demo-1.0%2Blocal.tar.gz"
    assert url == f"{URL}/api/pypi/{REPO}/{path}"


def test_the_cache_repository_is_named_after_the_remote_one() -> None:
    cfg = ArtifactoryConfig.model_validate({"url": URL + "/", "repo": "pypi"})
    assert cfg.url == URL
    assert cfg.cache_repo == "pypi-cache"


async def test_a_head_request_gives_the_size_and_transfers_nothing(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL, b"12345")
    attempt = await art.fetch(Method.HEAD, file.key, file.url)
    assert attempt == Attempt(200, size=5)
    assert attempt.ok
    assert [request.method for request in fake.requests] == ["HEAD"]


async def test_the_sync_api_makes_artifactory_fetch_without_sending_the_file(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.SYNC}
    file = fake.add(WHEEL, bytes(3_000_000))
    attempt = await art.fetch(Method.SYNC, file.key, file.url)
    assert attempt.ok
    assert attempt.received < 100
    assert fake.holds(file)
    [request] = fake.requests
    assert request.url.path == f"/artifactory/api/download/{REPO}/packages/{file.key}"
    assert dict(request.url.params) == {"content": "progress", "mark": "1048576"}


async def test_the_sync_api_is_tried_with_each_layout_until_one_fits(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.SYNC}
    fake.layout = "packages/packages/"
    file = fake.add(WHEEL)
    assert (await art.fetch(Method.SYNC, file.key, file.url)).ok
    assert len(fake.requests) == 3


async def test_a_refusal_by_the_sync_api_is_reported(
    fake: FakeArtifactory, art: Artifactory, http: Http
) -> None:
    file = fake.add(WHEEL)
    attempt = await art.fetch(Method.SYNC, file.key, file.url)
    assert attempt == Attempt(400)
    assert not attempt.ok
    assert str(attempt) == "HTTP 400"
    fake.sync_status = 403
    fake.requests.clear()
    art = Artifactory(art.cfg, http, layout="packages/")
    assert await art.fetch(Method.SYNC, file.key, file.url) == Attempt(403)
    assert len(fake.requests) == 1


async def test_a_range_request_takes_one_byte(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.RANGE}
    file = fake.add(WHEEL, bytes(200_000))
    attempt = await art.fetch(Method.RANGE, file.key, file.url)
    # The answer names the size of the whole file, not of the part it brings.
    assert attempt == Attempt(206, received=1, size=200_000)
    assert fake.requests[0].headers["Range"] == "bytes=0-0"
    assert fake.holds(file)


async def test_a_server_that_ignores_the_range_is_not_read_from(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.ranges = False
    fake.caching = {Method.ABORT}
    file = fake.add(WHEEL, bytes(200_000))
    attempt = await art.fetch(Method.RANGE, file.key, file.url)
    assert attempt == Attempt(200, received=0, size=200_000)
    assert fake.holds(file)


async def test_a_download_can_be_closed_after_the_headers(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.ABORT}
    file = fake.add(WHEEL, bytes(200_000))
    attempt = await art.fetch(Method.ABORT, file.key, file.url)
    assert attempt == Attempt(200, received=0, size=200_000)
    assert fake.holds(file)


async def test_a_full_download_reads_the_whole_file_uncompressed(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL, bytes(200_000))
    attempt = await art.fetch(Method.STREAM, file.key, file.url)
    assert attempt == Attempt(200, received=200_000, size=200_000)
    assert fake.requests[0].headers["Accept-Encoding"] == "identity"
    assert fake.holds(file)


@pytest.mark.parametrize("method", list(Method))
async def test_a_refused_file_is_reported_and_not_read(
    fake: FakeArtifactory, art: Artifactory, method: Method
) -> None:
    fake.caching = set(Method) - {Method.SYNC}
    file = fake.add(WHEEL)
    fake.blocked.add(file.key)
    attempt = await art.fetch(method, file.key, file.url)
    assert attempt.status == (400 if method is Method.SYNC else 403)
    assert (attempt.received, attempt.size) == (0, 0)
    assert not fake.holds(file)


@pytest.mark.parametrize("method", list(Method))
async def test_a_lost_connection_is_reported_not_raised(
    art: Artifactory, method: Method
) -> None:
    art.cfg = art.cfg.model_copy(update={"url": "https://elsewhere.test"})
    url = "https://elsewhere.test/" + WHEEL
    attempt = await art.fetch(method, "aa/bb/cc/" + WHEEL, url)
    assert attempt == Attempt(error="ConnectError")
    assert not attempt.ok
    assert str(attempt) == "ConnectError"


@pytest.mark.parametrize(
    "method", [Method.HEAD, Method.RANGE, Method.ABORT, Method.STREAM]
)
async def test_an_answer_that_states_no_size_tells_none(
    fake: FakeArtifactory, art: Artifactory, method: Method
) -> None:
    fake.tells_sizes = False
    file = fake.add(WHEEL, bytes(200_000))
    attempt = await art.fetch(method, file.key, file.url)
    assert attempt.ok
    assert attempt.size == 0


async def test_the_sync_api_tells_no_size(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.SYNC}
    file = fake.add(WHEEL, bytes(200_000))
    attempt = await art.fetch(Method.SYNC, file.key, file.url)
    assert attempt.ok
    assert attempt.size == 0


async def test_a_head_request_that_is_refused_tells_no_size(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL, b"12345")
    fake.head_status = 405
    attempt = await art.fetch(Method.HEAD, file.key, file.url)
    # The length that the answer states is the length of the refusal.
    assert attempt == Attempt(405)
    assert attempt.definite


async def test_a_head_request_asks_for_the_file_as_it_is(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL)
    await art.fetch(Method.HEAD, file.key, file.url)
    # Compressed, the stated length would not be the size of the file.
    assert fake.requests[0].headers["Accept-Encoding"] == "identity"


@pytest.mark.parametrize(
    ("attempt", "definite"),
    [
        (Attempt(200), True),
        (Attempt(206), True),
        (Attempt(403), True),
        (Attempt(404), True),
        (Attempt(405), True),
        (Attempt(500), True),
        (Attempt(429), False),
        (Attempt(502), False),
        (Attempt(503), False),
        (Attempt(504), False),
        (Attempt(error="ReadTimeout"), False),
    ],
)
def test_an_answer_is_definite_unless_asking_again_might_change_it(
    attempt: Attempt, *, definite: bool
) -> None:
    assert attempt.definite is definite


async def test_a_fetch_is_tried_again_once_after_a_passing_failure(
    fake: FakeArtifactory, art: Artifactory, clock: Clock
) -> None:
    file = fake.add(WHEEL)
    fake.broken.add(file.key)
    for method in (Method.HEAD, Method.RANGE, Method.ABORT, Method.STREAM):
        fake.requests.clear()
        attempt = await art.fetch(method, file.key, file.url)
        assert attempt == Attempt(502)
        assert len(fake.requests) == 2
    assert clock.waits == [1.0] * 4


async def test_a_head_answer_without_a_length_gives_no_size(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    attempt = await art.fetch(Method.HEAD, "aa/bb/cc/" + WHEEL, URL + "/missing")
    assert attempt == Attempt(404)
    assert len(fake.requests) == 1


async def test_waiting_looks_again_until_the_file_shows_up(
    fake: FakeArtifactory, art: Artifactory, clock: Clock
) -> None:
    fake.settle_lookups = 4
    file = fake.add(WHEEL)
    fake.store(file)
    found = await art.wait_cached(file.key, 30)
    assert found is not None
    assert found.sha256 == file.sha256
    # Each wait is twice the one before: a small file is seen soon, and a
    # large one does not cost a request every quarter of a second.
    assert clock.waits == [0.25, 0.5, 1, 2]


async def test_waiting_ends_when_the_time_is_up(
    fake: FakeArtifactory, art: Artifactory, clock: Clock
) -> None:
    file = fake.add(WHEEL)
    assert await art.wait_cached(file.key, 30) is None
    # One more wait of ten seconds would end after the thirty are over.
    assert clock.waits == [0.25, 0.5, 1, 2, 4, 8, 10]
    assert len(fake.requests) == 3 * 8


async def test_no_patience_means_one_look(
    fake: FakeArtifactory, art: Artifactory, clock: Clock
) -> None:
    file = fake.add(WHEEL)
    assert await art.wait_cached(file.key, 0) is None
    # One request for each place the file could be in.
    assert len(fake.requests) == 3
    assert clock.waits == []


async def test_a_metadata_file_is_downloaded_whole(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL, requires=("idna>=3",))
    attempt = await art.fetch_metadata(file.url + ".metadata")
    assert attempt == Attempt(200, received=len(file.metadata))
    [request] = fake.requests
    assert request.method == "GET"
    assert "Range" not in request.headers


async def test_a_metadata_file_that_is_not_served_is_an_answer_too(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL)
    fake.metadata_status = 404
    attempt = await art.fetch_metadata(file.url + ".metadata")
    assert attempt == Attempt(404)
    assert not attempt.ok


@pytest.mark.parametrize(
    "method", [Method.HEAD, Method.RANGE, Method.ABORT, Method.STREAM]
)
async def test_an_address_that_is_no_url_fails_the_one_file(
    fake: FakeArtifactory, art: Artifactory, method: Method
) -> None:
    file = fake.add(WHEEL)
    attempt = await art.fetch(method, file.key, file.url + "\x00")
    assert attempt == Attempt(error="InvalidURL")
    assert not fake.requests


async def test_a_metadata_address_that_is_no_url_is_an_answer_too(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL)
    attempt = await art.fetch_metadata(file.url + "\x00.metadata")
    assert attempt == Attempt(error="InvalidURL")


@pytest.mark.parametrize(
    "method", [Method.HEAD, Method.RANGE, Method.ABORT, Method.STREAM]
)
@pytest.mark.parametrize(
    "address",
    [
        "https://files.pythonhosted.test/packages/demo-1.0-py3-none-any.whl",
        # The same server's name on another port, and without encryption.
        f"{URL.replace('.test', '.test:8443')}/api/pypi/{REPO}/packages/demo.whl",
        f"{URL.replace('https:', 'http:')}/api/pypi/{REPO}/packages/demo.whl",
    ],
)
async def test_a_file_whose_address_is_on_another_server_is_not_asked_for(
    fake: FakeArtifactory, art: Artifactory, method: Method, address: str
) -> None:
    file = fake.add(WHEEL)
    attempt = await art.fetch(method, file.key, address)
    assert attempt == Attempt(error=ELSEWHERE)
    assert not attempt.definite
    assert not fake.requests


async def test_the_sync_api_asks_artifactory_whatever_the_address_says(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.SYNC}
    file = fake.add(WHEEL)
    address = "https://files.pythonhosted.test/packages/demo-1.0-py3-none-any.whl"
    attempt = await art.fetch(Method.SYNC, file.key, address)
    assert attempt.ok
    assert fake.holds(file)
    assert all(request.url.host == "artifactory.test" for request in fake.requests)


async def test_a_metadata_file_on_another_server_is_not_asked_for(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    address = "https://files.pythonhosted.test/packages/demo.whl.metadata"
    assert await art.fetch_metadata(address) == Attempt(error=ELSEWHERE)
    assert not fake.requests


async def test_an_address_on_this_server_is_asked_however_it_is_written(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.HEAD}
    file = fake.add(WHEEL)
    shouting = file.url.replace(
        "https://artifactory.test", "HTTPS://Artifactory.TEST:443"
    )
    assert shouting != file.url
    attempt = await art.fetch(Method.HEAD, file.key, shouting)
    assert attempt.ok
    assert fake.holds(file)


async def test_a_lost_connection_while_fetching_metadata_is_an_answer_too(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    file = fake.add(WHEEL)
    fake.down = True
    attempt = await art.fetch_metadata(file.url + ".metadata")
    assert attempt == Attempt(error="ConnectError")
