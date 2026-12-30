# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

import asyncio
import logging
from collections.abc import AsyncGenerator
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from artiwarm.artifactory import ELSEWHERE, Artifactory, ArtifactoryError
from artiwarm.config import GIB, MIB, Config, LimitsConfig, Method, PypiConfig
from artiwarm.plan import Item
from artiwarm.state import Skip, State
from artiwarm.warm import Methods, Totals, Trial, Warmer, probe, settle_seconds
from tests.fake_artifactory import CACHE, HOST, FakeArtifactory, Upstream
from tests.helpers import Clock, logged

pytestmark = pytest.mark.usefixtures("no_waiting")

EVERY_CHEAP_METHOD_FAILED = {
    Method.HEAD: False,
    Method.SYNC: False,
    Method.RANGE: False,
    Method.ABORT: False,
}


async def feed(*files: Upstream | Item) -> AsyncGenerator[Item]:
    for file in files:
        yield file.item() if isinstance(file, Upstream) else file


def small(fake: FakeArtifactory, count: int, name: str = "small") -> list[Upstream]:
    """Add files too small to try a method out on."""
    return [
        fake.add(f"{name}-{n}.0-py3-none-any.whl", bytes(100)) for n in range(count)
    ]


def medium(fake: FakeArtifactory, count: int) -> list[Upstream]:
    """Add files of the size that methods are tried out on."""
    return [
        fake.add(f"medium-{n}.0-py3-none-any.whl", bytes(MIB)) for n in range(count)
    ]


class Run:
    """Everything one run needs, with limits that tests set."""

    def __init__(
        self, art: Artifactory, state: State, clock: Clock, tmp_path: Path
    ) -> None:
        self.art = art
        self.state = state
        self.clock = clock
        self.path = tmp_path / "state.sqlite3"

    def warmer(
        self,
        verdicts: dict[Method, bool] | None = None,
        forced: Method | None = None,
        limits: dict[str, float] | None = None,
    ) -> Warmer:
        cfg = Config(
            artifactory=self.art.cfg,
            pypi=PypiConfig(),
            limits=LimitsConfig.model_validate({"downloads": 1, **(limits or {})}),
            exclude=frozenset(),
            state=self.path,
            tiers=(),
            warnings=(),
        )
        methods = Methods(verdicts or {}, forced, clock=self.clock)
        return Warmer(cfg, self.art, self.state, methods, clock=self.clock)

    async def __call__(self, *files: Upstream | Item, **limits: float) -> Totals:
        return await self.warmer(limits=limits).run(feed(*files))


@pytest.fixture
def run(art: Artifactory, state: State, clock: Clock, tmp_path: Path) -> Run:
    return Run(art, state, clock, tmp_path)


def test_a_head_request_comes_first_whatever_the_size() -> None:
    methods = Methods({})
    for size in (0, 100, MIB, 9 * MIB, 3 * GIB):
        assert methods.candidates(size)[0] is Method.HEAD
        assert methods.candidates(size)[-1] is Method.STREAM
    assert methods.relies_on(Method.HEAD)
    assert not methods.relies_on(Method.RANGE)


def test_the_methods_in_between_are_tried_out_on_files_of_a_middling_size() -> None:
    methods = Methods({})
    assert methods.candidates(0) == (Method.HEAD, Method.STREAM)
    assert methods.candidates(MIB - 1) == (Method.HEAD, Method.STREAM)
    assert methods.candidates(MIB) == tuple(Method)
    assert methods.candidates(8 * MIB) == tuple(Method)
    assert methods.candidates(8 * MIB + 1) == (Method.HEAD, Method.STREAM)


def test_what_is_known_decides_for_files_of_every_size() -> None:
    methods = Methods({Method.HEAD: False, Method.RANGE: True})
    assert methods.candidates(100) == (Method.RANGE, Method.STREAM)
    assert methods.candidates(MIB) == (
        Method.SYNC,
        Method.RANGE,
        Method.ABORT,
        Method.STREAM,
    )
    assert methods.relies_on(Method.RANGE)
    assert not methods.relies_on(Method.HEAD)


def test_a_method_named_in_the_configuration_is_the_only_one() -> None:
    methods = Methods({Method.HEAD: True}, forced=Method.ABORT)
    assert methods.candidates(100) == (Method.ABORT,)
    assert methods.candidates(MIB) == (Method.ABORT,)
    assert methods.relies_on(Method.ABORT)
    assert not methods.relies_on(Method.HEAD)
    assert not methods.relies_on(Method.STREAM)
    assert methods.record(Method.ABORT, MIB, worked=True) is None
    assert methods.record(Method.ABORT, MIB, worked=False) is None


def test_one_file_in_the_cache_proves_that_a_method_works() -> None:
    methods = Methods({})
    assert methods.record(Method.RANGE, MIB, worked=True) is True
    assert methods.record(Method.RANGE, MIB, worked=True) is None
    assert methods.candidates(100) == (Method.HEAD, Method.RANGE, Method.STREAM)


def test_the_first_file_that_a_head_request_cached_is_worth_noting() -> None:
    methods = Methods({})
    assert methods.record(Method.HEAD, 100, worked=True) is True
    assert methods.record(Method.HEAD, 100, worked=True) is None


def test_three_failures_in_a_row_rule_out_a_method_that_never_worked() -> None:
    methods = Methods({})
    assert methods.record(Method.HEAD, 100, worked=False) is None
    assert methods.record(Method.HEAD, 100, worked=False) is None
    assert methods.relies_on(Method.HEAD)
    assert methods.record(Method.HEAD, 100, worked=False) is False
    assert not methods.relies_on(Method.HEAD)
    assert not methods.proven(Method.HEAD)
    assert methods.candidates(100) == (Method.STREAM,)
    # A file that was on its way meanwhile brings nothing new.
    assert methods.record(Method.HEAD, 100, worked=False) is None


def test_a_method_being_tried_out_is_ruled_out_the_same_way() -> None:
    methods = Methods({})
    assert methods.record(Method.SYNC, MIB, worked=False) is None
    assert methods.record(Method.SYNC, MIB, worked=False) is None
    assert methods.record(Method.SYNC, MIB, worked=False) is False
    assert Method.SYNC not in methods.candidates(MIB)


def test_the_failures_have_to_come_in_a_row() -> None:
    methods = Methods({})
    for _ in range(4):
        assert methods.record(Method.HEAD, 100, worked=False) is None
        assert methods.record(Method.HEAD, 100, worked=False) is None
        assert methods.record(Method.HEAD, 100, worked=True) in {None, True}
    assert methods.relies_on(Method.HEAD)


def test_a_method_that_worked_here_before_is_only_left_out_for_a_while(
    clock: Clock,
) -> None:
    methods = Methods({Method.HEAD: True, Method.RANGE: True}, clock=clock)
    assert methods.record(Method.HEAD, 100, worked=False) is None
    assert methods.record(Method.HEAD, 100, worked=False) is None
    assert methods.record(Method.HEAD, 100, worked=False) is False
    assert not methods.relies_on(Method.HEAD)
    assert methods.candidates(100) == (Method.RANGE, Method.STREAM)
    # Nor is it tried out like a method nothing is known about.
    assert Method.HEAD not in methods.candidates(MIB)
    # What it did before is not forgotten: a HEAD request still fetches here.
    assert methods.proven(Method.HEAD)
    assert not methods.head_is_free
    # A file that was on its way meanwhile brings nothing new.
    assert methods.record(Method.HEAD, 100, worked=False) is None

    clock.now += 599
    assert not methods.relies_on(Method.HEAD)
    clock.now += 1
    assert methods.relies_on(Method.HEAD)
    assert methods.candidates(100) == (Method.HEAD, Method.RANGE, Method.STREAM)
    # It gets the same three chances again, and the same time out.
    assert methods.record(Method.HEAD, 100, worked=False) is None
    assert methods.record(Method.HEAD, 100, worked=False) is None
    assert methods.record(Method.HEAD, 100, worked=False) is False
    assert not methods.relies_on(Method.HEAD)


def test_a_file_that_shows_up_after_all_ends_the_time_out(clock: Clock) -> None:
    methods = Methods({Method.HEAD: True}, clock=clock)
    for _ in range(3):
        methods.record(Method.HEAD, 100, worked=False)
    assert not methods.relies_on(Method.HEAD)
    assert methods.record(Method.HEAD, 20 * MIB, worked=True) is None
    assert methods.relies_on(Method.HEAD)


def test_a_big_file_that_did_not_show_up_says_nothing_about_a_method() -> None:
    methods = Methods({})
    for _ in range(5):
        # It may simply still have been on its way.
        assert methods.record(Method.HEAD, 8 * MIB + 1, worked=False) is None
    assert methods.relies_on(Method.HEAD)
    for _ in range(2):
        assert methods.record(Method.HEAD, 8 * MIB, worked=False) is None
    assert methods.record(Method.HEAD, 8 * MIB, worked=False) is False


def test_a_big_file_that_did_show_up_proves_a_method() -> None:
    methods = Methods({})
    assert methods.record(Method.SYNC, 3 * GIB, worked=True) is True
    assert methods.relies_on(Method.SYNC)


def test_a_method_that_was_ruled_out_can_prove_itself_again() -> None:
    methods = Methods({Method.HEAD: False})
    assert not methods.proven(Method.HEAD)
    assert methods.record(Method.HEAD, 100, worked=True) is True
    assert methods.relies_on(Method.HEAD)
    assert methods.proven(Method.HEAD)


def test_a_head_request_asks_for_sizes_only_where_it_was_seen_to_fetch_nothing() -> (
    None
):
    assert not Methods({}).head_is_free
    assert not Methods({Method.HEAD: True}).head_is_free
    assert Methods({Method.HEAD: False}).head_is_free
    # Seen by an earlier run, whatever this run is told to use.
    assert Methods({Method.HEAD: False}, forced=Method.STREAM).head_is_free
    assert not Methods({}, forced=Method.STREAM).head_is_free


def test_a_full_download_is_never_ruled_out() -> None:
    methods = Methods({Method.HEAD: False})
    for _ in range(5):
        assert methods.record(Method.STREAM, 100, worked=False) is None
    assert methods.candidates(100) == (Method.STREAM,)


def test_artifactory_gets_time_in_proportion_to_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()
    assert settle_seconds(Method.HEAD, 0, 1800) == 15
    assert settle_seconds(Method.RANGE, 200 * MIB, 1800) == 115
    assert settle_seconds(Method.ABORT, 100 * GIB, 1800) == 1800
    # After these Artifactory had the whole file before it finished answering.
    assert settle_seconds(Method.SYNC, 100 * GIB, 1800) == 15
    assert settle_seconds(Method.STREAM, 100 * GIB, 1800) == 15


async def test_where_a_head_request_is_enough_nothing_is_downloaded(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    little = small(fake, 3)
    [middling] = medium(fake, 1)
    big = fake.add("big-1.0-py3-none-any.whl", bytes(9 * MIB))
    sdist = fake.add("source-1.0.tar.gz", bytes(2000))
    files = [little[0], middling, big, sdist, little[1], little[2]]
    totals = await run(*files)
    assert totals.warmed == 6
    assert totals.warmed_bytes == 10 * MIB + 2300
    assert totals.transferred == 0
    assert await state.method_verdicts() == {Method.HEAD: True}
    # One request for each file, from the first file on and whatever its size.
    assert [len(fake.sent("HEAD", file.url)) for file in files] == [1] * 6
    assert not fake.sent("GET", "/api/pypi/")
    assert not fake.sent("GET", "/api/download/")


async def test_a_server_that_needs_full_downloads_is_found_out(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.caching = {Method.STREAM}
    first, second, third, fourth = medium(fake, 4)
    little = small(fake, 2)
    files = [little[0], first, second, third, fourth, little[1]]
    totals = await run(*files)
    assert totals.warmed == 6
    assert totals.failed == 0
    assert totals.warmed_bytes == 4 * MIB + 200
    # Everything came down once, plus one byte for each range request.
    assert totals.transferred == 4 * MIB + 200 + 3
    assert await state.method_verdicts() == EVERY_CHEAP_METHOD_FAILED
    # A HEAD request was given up after the third file it did nothing for.
    assert [len(fake.sent("HEAD", file.url)) for file in files] == [1, 1, 1, 0, 0, 0]
    # The methods in between were tried on three files of a suitable size.
    for file in (first, second, third):
        assert len(fake.sent("GET", file.url)) == 3
        assert len(fake.sent("GET", f"/api/download/pypi-remote/packages/{file.key}"))
    for file in (fourth, *little):
        assert len(fake.sent("GET", file.url)) == 1
        assert not fake.sent("GET", f"/api/download/pypi-remote/packages/{file.key}")
    assert all(fake.holds(file) for file in files)


async def test_the_sync_api_is_used_where_it_works(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.caching = {Method.SYNC, Method.STREAM}
    files = medium(fake, 4)
    totals = await run(*files)
    assert totals.warmed == 4
    assert totals.transferred < 1000
    assert await state.method_verdicts() == {Method.SYNC: True, Method.HEAD: False}
    assert [len(fake.sent("HEAD", file.url)) for file in files] == [1, 1, 1, 0]
    assert not fake.sent("GET", "/api/pypi/")


async def test_a_size_that_only_the_answer_tells_decides_what_is_tried_next(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.caching = {Method.RANGE, Method.STREAM}
    [file] = medium(fake, 1)
    totals = await run(file.item(size=0))
    # The HEAD request did not fetch the file, but it told that the file has
    # a size to try the other methods out on.
    assert (totals.warmed, totals.transferred) == (1, 1)
    assert await state.method_verdicts() == {Method.RANGE: True}


async def test_a_big_file_that_a_head_request_did_not_bring_decides_nothing(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.caching = {Method.STREAM}
    files = [fake.add(f"big-{n}.0-py3-none-any.whl", bytes(9 * MIB)) for n in range(4)]
    totals = await run(*files)
    assert totals.warmed == 4
    # Artifactory may just have needed longer than the tool waited.
    assert await state.method_verdicts() == {}
    assert [len(fake.sent("HEAD", file.url)) for file in files] == [1] * 4


async def test_a_busy_server_does_not_cost_a_method_its_standing(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.head_status = 503
    files = small(fake, 4)
    totals = await run(*files)
    assert (totals.warmed, totals.transferred) == (4, 400)
    assert await state.method_verdicts() == {}
    # Each HEAD request was sent a second time before a download was tried.
    assert [len(fake.sent("HEAD", file.url)) for file in files] == [2] * 4


async def test_a_server_that_refuses_head_requests_is_found_out(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.head_status = 405
    files = small(fake, 4)
    totals = await run(*files)
    assert totals.warmed == 4
    assert await state.method_verdicts() == {Method.HEAD: False}
    assert [len(fake.sent("HEAD", file.url)) for file in files] == [1, 1, 1, 0]


async def test_what_earlier_runs_learned_is_used_from_the_first_file(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.caching = {Method.RANGE, Method.STREAM}
    files = medium(fake, 2)
    warmer = run.warmer({Method.HEAD: False, Method.SYNC: False, Method.RANGE: True})
    totals = await warmer.run(feed(*files))
    assert totals.warmed == 2
    assert totals.transferred == 2
    assert all(request.method == "GET" for request in fake.requests)
    # Nothing new was learned, so nothing was written.
    assert await state.method_verdicts() == {}


async def test_a_method_that_worked_before_comes_back_after_a_while(
    fake: FakeArtifactory,
    run: Run,
    state: State,
    clock: Clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    files = small(fake, 7)
    await state.set_method_verdict(Method.HEAD, works=True)
    warmer = run.warmer(await state.method_verdicts())
    five_done = asyncio.Event()

    def count(totals: Totals) -> None:
        if totals.warmed == 5:
            five_done.set()

    warmer.on_progress = count

    async def a_slow_quarter_of_an_hour() -> AsyncGenerator[Item]:
        fake.caching = {Method.STREAM}
        for file in files[:5]:
            yield file.item()
        await five_done.wait()
        await clock.sleep(15 * 60)
        fake.caching = {Method.HEAD, Method.STREAM}
        for file in files[5:]:
            yield file.item()

    totals = await warmer.run(a_slow_quarter_of_an_hour())
    assert totals.warmed == 7
    # Three files in vain, two without it, and then it was tried again.
    asked_with_head = [len(fake.sent("HEAD", file.url)) for file in files]
    assert asked_with_head == [1, 1, 1, 0, 0, 1, 1]
    assert totals.transferred == 500
    [record] = logged(caplog)
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        "Artifactory did not cache 3 files in a row after a HEAD request, which it "
        "has done before. It is left out for the next 10 minutes."
    )
    # The next run starts with it, too.
    assert await state.method_verdicts() == {Method.HEAD: True}


async def test_a_head_request_that_never_did_anything_is_given_up_for_good(
    fake: FakeArtifactory, run: Run, state: State, caplog: pytest.LogCaptureFixture
) -> None:
    fake.caching = {Method.STREAM}
    files = small(fake, 4)
    totals = await run(*files)
    assert totals.warmed == 4
    assert await state.method_verdicts() == {Method.HEAD: False}
    assert [len(fake.sent("HEAD", file.url)) for file in files] == [1, 1, 1, 0]
    [record] = logged(caplog)
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        "Artifactory does not cache a file after a HEAD request. It is left out "
        "from now on; artiwarm probe tests it afresh."
    )


async def test_what_the_methods_do_is_logged_when_it_is_found_out(
    fake: FakeArtifactory, run: Run, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="artiwarm")
    fake.caching = {Method.RANGE, Method.STREAM}
    await run(*medium(fake, 4))
    told = [(record.levelno, record.getMessage()) for record in logged(caplog)]
    no_use = "Artifactory does not cache a file after"
    left_out = "It is left out from now on; artiwarm probe tests it afresh."
    assert told == [
        (logging.INFO, "Artifactory caches a file after a one-byte range request."),
        # Every file went through the HEAD request, so losing it costs something.
        (logging.WARNING, f"{no_use} a HEAD request. {left_out}"),
        # The sync download API was only being tried out.
        (logging.INFO, f"{no_use} the sync download API. {left_out}"),
    ]


async def test_a_forced_method_is_used_alone_and_nothing_is_learned(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.caching = {Method.ABORT, Method.STREAM}
    files = medium(fake, 2)
    totals = await run.warmer(forced=Method.ABORT).run(feed(*files))
    assert totals.warmed == 2
    assert totals.transferred == 0
    assert await state.method_verdicts() == {}
    assert not fake.sent("HEAD", "/api/pypi/")


async def test_files_already_in_the_cache_are_noted_not_fetched(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    files = small(fake, 3)
    fake.store(files[0])
    fake.store(files[2])
    totals = await run(*files)
    assert (totals.found_cached, totals.warmed, totals.already_cached) == (2, 1, 2)
    assert not fake.sent("HEAD", files[0].url)
    assert not fake.sent("GET", files[0].url)
    assert await state.skip_reason(files[0].key, recheck_days=14) is Skip.CACHED
    [summary] = await state.summary()
    assert (summary.cached, summary.by_tool) == (3, 1)


async def test_a_second_run_does_not_ask_about_what_it_knows(
    fake: FakeArtifactory, run: Run
) -> None:
    files = small(fake, 3)
    await run(*files)
    fake.requests.clear()
    totals = await run(*files)
    assert (totals.planned, totals.known_cached, totals.warmed) == (3, 3, 0)
    assert not fake.requests


async def test_a_run_stops_at_its_size_limit(fake: FakeArtifactory, run: Run) -> None:
    files = medium(fake, 5)
    totals = await run(*files, gib_per_run=2.5 * MIB / GIB)
    assert totals.warmed == 2
    # The third file hit the limit, and the fourth was already on its way.
    assert (totals.planned, totals.deferred) == (4, 2)
    assert totals.stop_reason.startswith("the size limit of 0.00244141 GiB")
    assert not totals.gave_up
    assert [fake.holds(file) for file in files] == [True, True, False, False, False]


async def test_files_fetched_at_once_share_the_size_limit(
    fake: FakeArtifactory, run: Run
) -> None:
    files = medium(fake, 5)
    totals = await run(*files, gib_per_run=2.5 * MIB / GIB, downloads=4)
    assert totals.warmed == 2
    assert totals.warmed_bytes == 2 * MIB


async def test_a_file_that_fails_leaves_its_share_of_the_size_limit_to_others(
    fake: FakeArtifactory, run: Run
) -> None:
    files = medium(fake, 4)
    fake.blocked.add(files[0].key)
    totals = await run(*files, gib_per_run=2.5 * MIB / GIB)
    assert (totals.failed, totals.warmed, totals.deferred) == (1, 2, 1)


async def test_a_file_counts_towards_the_size_limit_with_the_size_it_really_has(
    fake: FakeArtifactory, run: Run
) -> None:
    files = medium(fake, 5)
    understated = [file.item(size=10) for file in files]
    totals = await run(*understated, gib_per_run=2.5 * MIB / GIB)
    # The third still seemed to fit. After it, the limit was plainly passed.
    assert (totals.warmed, totals.warmed_bytes) == (3, 3 * MIB)
    assert "size limit" in totals.stop_reason


async def test_a_file_bigger_than_the_whole_limit_is_taken_first_thing(
    fake: FakeArtifactory, run: Run
) -> None:
    files = medium(fake, 2)
    totals = await run(*files, gib_per_run=0.5 * MIB / GIB)
    assert totals.warmed == 1
    assert "size limit" in totals.stop_reason


async def test_a_run_stops_at_its_file_limit(fake: FakeArtifactory, run: Run) -> None:
    files = small(fake, 4)
    fake.store(files[0])
    totals = await run(*files, files_per_run=2)
    # A file that is cached already does not count.
    assert (totals.found_cached, totals.warmed, totals.deferred) == (1, 2, 1)
    assert totals.stop_reason == "the limit of 2 files per run"


async def test_a_run_without_a_size_limit_takes_every_file(
    fake: FakeArtifactory, run: Run
) -> None:
    totals = await run(*medium(fake, 5), gib_per_run=0)
    assert (totals.warmed, totals.warmed_bytes, totals.deferred) == (5, 5 * MIB, 0)
    assert not totals.stop_reason


async def test_a_run_without_a_file_limit_takes_every_file(
    fake: FakeArtifactory, run: Run
) -> None:
    totals = await run(*small(fake, 4), files_per_run=0)
    assert (totals.warmed, totals.deferred) == (4, 0)
    assert not totals.stop_reason


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        ({"gib_per_run": 0, "files_per_run": 2}, "the limit of 2 files per run"),
        (
            {"gib_per_run": 2.5 * MIB / GIB, "files_per_run": 0},
            "the size limit of 0.00244141 GiB per run",
        ),
    ],
)
async def test_a_limit_that_is_switched_off_leaves_the_other_one_in_force(
    fake: FakeArtifactory, run: Run, limits: dict[str, float], reason: str
) -> None:
    totals = await run(*medium(fake, 4), **limits)
    assert totals.warmed == 2
    assert totals.stop_reason == reason


async def test_a_run_stops_at_its_time_limit(
    fake: FakeArtifactory, run: Run, clock: Clock
) -> None:
    first, second, third = small(fake, 3)

    async def slowly() -> AsyncGenerator[Item]:
        yield first.item()
        yield second.item()
        await clock.sleep(31 * 60)
        yield third.item()

    totals = await run.warmer(limits={"minutes_per_run": 30}).run(slowly())
    assert totals.stop_reason == "the time limit of 30 min per run"
    assert fake.holds(first)
    assert not fake.holds(third)
    # The second file was next in line, and stays there for the next run.
    assert (totals.planned, totals.warmed, totals.deferred) == (2, 1, 1)
    assert not [request for request in fake.requests if second.key in str(request.url)]


async def test_a_run_inside_its_time_limit_is_not_stopped(
    fake: FakeArtifactory, run: Run, clock: Clock
) -> None:
    first, second = small(fake, 2)

    async def slowly() -> AsyncGenerator[Item]:
        yield first.item()
        await clock.sleep(29 * 60)
        yield second.item()

    totals = await run.warmer(limits={"minutes_per_run": 30}).run(slowly())
    assert (totals.warmed, totals.stop_reason) == (2, "")


async def test_a_file_over_the_size_cap_is_left_out(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    [large] = medium(fake, 1)
    little = small(fake, 2)
    totals = await run(little[0], large, little[1], max_file_gib=0.5 * MIB / GIB)
    assert (totals.warmed, totals.too_large, totals.failed) == (2, 1, 0)
    assert totals.stop_reason == ""
    assert not fake.holds(large)
    assert await state.skip_reason(large.key, recheck_days=14) is None


async def test_one_request_fetches_a_file_and_tells_the_size_the_index_did_not(
    fake: FakeArtifactory, run: Run
) -> None:
    [large] = medium(fake, 1)
    [little] = small(fake, 1)
    totals = await run(large.item(size=0), little.item(size=0))
    assert (totals.warmed, totals.warmed_bytes) == (2, MIB + 100)
    assert totals.transferred == 0
    asked = [request for request in fake.requests if "/api/pypi/" in str(request.url)]
    assert [request.method for request in asked] == ["HEAD", "HEAD"]


async def test_sizes_that_only_the_answers_tell_count_towards_the_size_limit(
    fake: FakeArtifactory, run: Run
) -> None:
    files = medium(fake, 5)
    unsized = [file.item(size=0) for file in files]
    totals = await run(*unsized, gib_per_run=2.5 * MIB / GIB)
    # The third file was asked for while there was room left. Only its answer
    # showed that it took the run past the limit.
    assert (totals.warmed, totals.warmed_bytes) == (3, 3 * MIB)
    assert totals.stop_reason.startswith("the size limit")
    assert [fake.holds(file) for file in files] == [True, True, True, False, False]


async def test_a_file_over_the_size_cap_is_fetched_when_only_the_answer_tells(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    [large] = medium(fake, 1)
    [little] = small(fake, 1)
    totals = await run(
        large.item(size=0), little.item(size=0), max_file_gib=0.5 * MIB / GIB
    )
    # The request that told the size is the one that made Artifactory fetch
    # the file. The run says what happened instead of calling it left out.
    assert (totals.warmed, totals.too_large, totals.oversized) == (2, 0, 1)
    assert fake.holds(large)
    assert await state.skip_reason(large.key, recheck_days=14) is Skip.CACHED


async def test_a_file_found_to_be_over_the_size_cap_is_not_asked_for_again(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.caching = {Method.STREAM}
    [large] = medium(fake, 1)
    [little] = small(fake, 1)
    totals = await run(
        large.item(size=0), little.item(size=0), max_file_gib=0.5 * MIB / GIB
    )
    assert (totals.warmed, totals.failed, totals.oversized) == (1, 1, 1)
    assert not fake.holds(large)
    assert not fake.sent("GET", large.url)
    [failure] = await state.failures()
    assert failure.error == (
        "1.0 MiB is more than max_file_gib allows; only the request for it told "
        "its size, and it was not asked for again"
    )
    # The file said nothing about HEAD requests: nothing else was tried on it.
    assert await state.method_verdicts() == {}


async def test_a_size_is_asked_for_first_where_that_fetches_nothing(
    fake: FakeArtifactory, run: Run
) -> None:
    fake.caching = {Method.STREAM}
    [large] = medium(fake, 1)
    [little] = small(fake, 1)
    warmer = run.warmer({Method.HEAD: False}, limits={"max_file_gib": 0.5 * MIB / GIB})
    totals = await warmer.run(feed(large.item(size=0), little.item(size=0)))
    assert (totals.warmed, totals.too_large, totals.oversized) == (1, 1, 0)
    assert len(fake.sent("HEAD", large.url)) == 1
    assert not fake.sent("GET", large.url)
    assert totals.transferred == 100


async def test_whatever_request_fetches_a_file_can_tell_its_size(
    fake: FakeArtifactory, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A second for this file, where the other tests give Artifactory no time.
    monkeypatch.setattr("artiwarm.warm.ASSUMED_BYTES_PER_SECOND", MIB)
    fake.caching = {Method.RANGE}
    fake.settle_lookups = 2
    [file] = medium(fake, 1)
    warmer = run.warmer(forced=Method.RANGE, limits={"max_file_gib": 0.5 * MIB / GIB})
    totals = await warmer.run(feed(file.item(size=0)))
    # The answer to the range request told the size. That is why the tool
    # waited long enough for the file, and how it knows the file is too big.
    assert (totals.warmed, totals.failed, totals.oversized) == (1, 0, 1)
    assert not fake.sent("HEAD", file.url)


async def test_a_size_that_no_answer_states_is_taken_from_the_cache(
    fake: FakeArtifactory, run: Run
) -> None:
    fake.tells_sizes = False
    files = medium(fake, 3)
    unsized = [file.item(size=0) for file in files]
    totals = await run(
        *unsized, max_file_gib=0.5 * MIB / GIB, gib_per_run=1.5 * MIB / GIB
    )
    assert (totals.warmed, totals.warmed_bytes) == (2, 2 * MIB)
    assert totals.oversized == 2
    assert totals.stop_reason.startswith("the size limit")


async def test_a_refused_file_is_recorded_and_left_for_later(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    refused, fine = small(fake, 2)
    fake.blocked.add(refused.key)
    totals = await run(refused, fine)
    assert (totals.warmed, totals.failed) == (1, 1)
    [failure] = await state.failures()
    assert failure.filename == refused.filename
    assert failure.error.startswith("refused by Artifactory (HTTP 403)")
    fake.requests.clear()
    totals = await run(refused, fine)
    assert (totals.not_due, totals.known_cached, totals.failed) == (1, 1, 0)
    assert not fake.requests


async def test_a_file_whose_address_is_on_another_server_fails_with_the_reason(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    astray, fine = small(fake, 2)
    address = f"https://files.pythonhosted.test/packages/{astray.key}"
    totals = await run(replace(astray.item(), url=address), fine)
    assert (totals.warmed, totals.failed) == (1, 1)
    [failure] = await state.failures()
    assert (failure.filename, failure.error) == (astray.filename, ELSEWHERE)
    # Nothing went to that server, and no way of asking is blamed for it.
    assert all(request.url.host == HOST for request in fake.requests)
    assert await state.method_verdicts() == {Method.HEAD: True}


async def test_a_file_whose_key_is_too_long_for_a_url_fails_alone(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    odd, fine = small(fake, 2)
    key = f"{'a' * 2**16}/{odd.key}"
    totals = await run(replace(odd.item(), key=key), fine)
    assert (totals.warmed, totals.failed) == (1, 1)
    [failure] = await state.failures()
    assert failure.filename == odd.filename
    assert failure.error == "its place in the cache has no valid URL: URL too long"


async def test_a_failed_download_is_recorded_with_its_status(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    [file] = small(fake, 1)
    fake.broken.add(file.key)
    totals = await run(file)
    assert totals.failed == 1
    [failure] = await state.failures()
    assert failure.error == "HTTP 502"


async def test_a_file_that_differs_from_the_index_is_a_failure(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fetched, found = small(fake, 2)
    fake.store(found, b"something else")
    totals = await run(fetched.item(sha256="0" * 64), found)
    assert (totals.failed, totals.warmed, totals.found_cached) == (2, 0, 0)
    errors = [failure.error for failure in await state.failures()]
    assert all(error.startswith("checksum mismatch") for error in errors)


async def test_a_file_without_a_digest_in_the_index_is_taken_as_it_is(
    fake: FakeArtifactory, run: Run
) -> None:
    [file] = small(fake, 1)
    totals = await run(file.item(sha256=""))
    assert totals.warmed == 1


async def test_metadata_that_the_index_offers_is_asked_for_once_the_file_is_cached(
    fake: FakeArtifactory, run: Run
) -> None:
    [file] = small(fake, 1)
    totals = await run(file.item(metadata=True))
    assert (totals.warmed, totals.metadata_missing) == (1, 0)
    assert str(fake.requests[-1].url) == file.url + ".metadata"
    assert len(fake.sent("GET", ".metadata")) == 1
    # What the run reports as downloaded is file content, and this is not.
    assert totals.transferred == 0


async def test_metadata_is_asked_for_when_somebody_else_cached_the_file(
    fake: FakeArtifactory, run: Run
) -> None:
    [file] = small(fake, 1)
    fake.store(file)
    totals = await run(file.item(metadata=True))
    assert (totals.found_cached, totals.warmed) == (1, 0)
    assert len(fake.sent("GET", ".metadata")) == 1


async def test_no_metadata_is_asked_for_when_the_index_offers_none(
    fake: FakeArtifactory, run: Run
) -> None:
    [file] = small(fake, 1)
    await run(file)
    assert not fake.sent("GET", ".metadata")


async def test_no_metadata_is_asked_for_when_the_file_could_not_be_cached(
    fake: FakeArtifactory, run: Run
) -> None:
    [file] = small(fake, 1)
    fake.blocked.add(file.key)
    totals = await run(file.item(metadata=True))
    assert (totals.failed, totals.metadata_missing) == (1, 0)
    assert not fake.sent("GET", ".metadata")


async def test_metadata_that_is_not_served_is_reported_and_the_file_is_kept(
    fake: FakeArtifactory, run: Run, state: State, caplog: pytest.LogCaptureFixture
) -> None:
    [file] = small(fake, 1)
    fake.metadata_status = 404
    totals = await run(file.item(metadata=True))
    assert (totals.warmed, totals.failed, totals.metadata_missing) == (1, 0, 1)
    assert await state.skip_reason(file.key, recheck_days=14) is Skip.CACHED
    [record] = logged(caplog)
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        f"Artifactory offers metadata for {file.filename} but does not serve it: "
        "HTTP 404"
    )


async def test_a_lost_connection_while_asking_for_metadata_is_reported_too(
    fake: FakeArtifactory, run: Run, caplog: pytest.LogCaptureFixture
) -> None:
    [file] = small(fake, 1)
    fake.unreachable = ".metadata"
    totals = await run(file.item(metadata=True))
    assert (totals.warmed, totals.failed, totals.metadata_missing) == (1, 0, 1)
    [record] = logged(caplog)
    assert record.getMessage().endswith("does not serve it: ConnectError")


async def test_only_the_first_missing_metadata_files_are_warned_about(
    fake: FakeArtifactory, run: Run, caplog: pytest.LogCaptureFixture
) -> None:
    fake.metadata_status = 404
    files = small(fake, 22)
    totals = await run(*(file.item(metadata=True) for file in files))
    assert (totals.warmed, totals.metadata_missing) == (22, 22)
    # Missing metadata does not count towards giving up, as failed files do.
    assert not totals.gave_up
    assert len(logged(caplog)) == 20


async def test_a_request_cut_off_by_a_proxy_still_counts_once_the_file_is_cached(
    fake: FakeArtifactory, run: Run
) -> None:
    [file] = small(fake, 1)
    fake.cut_off.add(file.key)
    totals = await run(file)
    assert (totals.warmed, totals.failed) == (1, 0)


async def test_a_cache_that_never_shows_a_file_stops_the_run(
    fake: FakeArtifactory, run: Run
) -> None:
    fake.caching = set()
    files = small(fake, 5)
    with pytest.raises(ArtifactoryError) as caught:
        await run(*files)
    assert str(caught.value) == (
        f"downloads succeed, but no file shows up in {CACHE}; "
        "artifactory.cache_repo must name the cache of the remote repository that "
        "fetches from PyPI"
    )
    assert len(fake.sent("GET", "/api/pypi/")) == 3


async def test_a_forced_method_that_caches_nothing_stops_the_run(
    fake: FakeArtifactory, run: Run
) -> None:
    fake.caching = {Method.STREAM}
    files = small(fake, 5)
    with pytest.raises(ArtifactoryError) as caught:
        await run.warmer(forced=Method.HEAD).run(feed(*files))
    assert str(caught.value) == (
        "Artifactory answers a HEAD request with success, but no file shows up in "
        f"{CACHE}; either artifactory.method = head is not enough to make this "
        "server fetch a file, or artifactory.cache_repo must name the cache of "
        "the remote repository that fetches from PyPI"
    )
    assert len(fake.sent("HEAD", "/api/pypi/")) == 3


async def test_single_files_that_do_not_show_up_are_ordinary_failures(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.caching = set()
    files = small(fake, 5)
    fake.store(files[0])
    totals = await run(*files)
    assert (totals.found_cached, totals.failed) == (1, 4)
    [failure, *_] = await state.failures()
    assert failure.error == f"request accepted, but the file never appeared in {CACHE}"


async def test_rejected_credentials_stop_the_run(
    fake: FakeArtifactory, run: Run
) -> None:
    fake.token = "secret"  # noqa: S105
    with pytest.raises(ArtifactoryError, match="rejected the credentials"):
        await run(*small(fake, 3))


@pytest.mark.parametrize(
    "error", [ArtifactoryError("index gone"), httpx.ConnectError("index gone")]
)
async def test_a_plan_that_cannot_go_on_ends_the_run_with_its_own_error(
    fake: FakeArtifactory, run: Run, error: Exception
) -> None:
    [file] = small(fake, 1)

    async def plan() -> AsyncGenerator[Item]:
        yield file.item()
        raise error

    with pytest.raises(type(error)) as caught:
        await run.warmer().run(plan())
    # The error itself, not a group of errors from the tasks of the run.
    assert caught.value is error
    # The file that was next in line was still fetched.
    assert fake.holds(file)


async def test_a_lost_connection_fails_the_file_not_the_run(
    fake: FakeArtifactory, run: Run, state: State
) -> None:
    fake.down = True
    totals = await run(*small(fake, 2))
    assert totals.failed == 2
    [failure, _] = await state.failures()
    assert failure.error == "ConnectError talking to Artifactory"


async def test_a_run_gives_up_after_many_failures_in_a_row(
    fake: FakeArtifactory, run: Run
) -> None:
    files = small(fake, 40)
    fake.blocked.update(file.key for file in files)
    totals = await run(*files)
    assert totals.failed == 25
    assert totals.gave_up
    assert totals.stop_reason.startswith("25 failures in a row, the last one: refused")
    assert totals.deferred == 1


async def test_a_success_in_between_keeps_the_run_going(
    fake: FakeArtifactory, run: Run
) -> None:
    bad = small(fake, 48, "bad")
    [good] = small(fake, 1, "good")
    fake.blocked.update(file.key for file in bad)
    totals = await run(*bad[:24], good, *bad[24:])
    assert (totals.failed, totals.warmed) == (48, 1)
    assert not totals.gave_up
    assert totals.stop_reason == ""


async def test_progress_is_reported_after_every_file(
    fake: FakeArtifactory, run: Run
) -> None:
    seen: list[int] = []
    warmer = run.warmer()
    warmer.on_progress = lambda totals: seen.append(totals.warmed)
    await warmer.run(feed(*small(fake, 3)))
    assert seen == [1, 2, 3]


def outcome(trials: list[Trial]) -> dict[Method, bool | None]:
    return {trial.method: trial.works for trial in trials}


async def test_probing_a_server_where_a_head_request_is_enough(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    files = [*small(fake, 1), *medium(fake, 2)]
    trials = await probe(art, feed(*files))
    assert outcome(trials) == {Method.HEAD: True}
    assert (trials[0].filename, trials[0].detail) == (files[0].filename, "file cached")
    assert [fake.holds(file) for file in files] == [True, False, False]


async def test_probing_a_server_that_needs_full_downloads(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.STREAM}
    files = medium(fake, 6)
    # A file that cannot be downloaded at all is passed over.
    fake.broken.add(files[4].key)
    trials = await probe(art, feed(*files))
    assert outcome(trials) == {**EVERY_CHEAP_METHOD_FAILED, Method.STREAM: True}
    used = [files[0], files[1], files[2], files[3], files[5]]
    assert [trial.filename for trial in trials] == [file.filename for file in used]
    assert trials[1].detail == "answered HTTP 400"
    assert trials[2].detail.startswith("answered HTTP 206, but the file was not cached")
    assert trials[4].detail == "file cached, 1.0 MiB of it sent to this machine"
    # The sync API refused its file, and the download that checked why cached it.
    cached = [file for file in files if fake.holds(file)]
    assert cached == [files[1], files[5]]


async def test_probing_stops_at_the_first_method_that_works(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.RANGE, Method.STREAM}
    trials = await probe(art, feed(*medium(fake, 6)))
    assert outcome(trials) == {
        Method.HEAD: False,
        Method.SYNC: False,
        Method.RANGE: True,
    }
    assert trials[2].detail == "file cached, 1 B of it sent to this machine"


async def test_probing_can_go_through_every_method(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = set(Method)
    files = [*small(fake, 1), *medium(fake, 5)]
    # Without a size from the index, and a HEAD request would cache the file.
    items = [file.item(size=0) for file in files]
    trials = await probe(art, feed(*items[:2], *files[2:]), every=True)
    assert outcome(trials) == dict.fromkeys(Method, True)
    assert trials[0].detail == "file cached"
    assert not fake.holds(files[1])
    assert len(fake.sent("HEAD", "/api/pypi/")) == 1


async def test_probing_skips_files_that_cannot_settle_the_question(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.STREAM}
    cached, refused = small(fake, 2)
    huge = fake.add("huge-1.0-py3-none-any.whl", bytes(9 * MIB))
    fake.store(cached)
    fake.blocked.add(refused.key)
    first, second = medium(fake, 2)
    trials = await probe(art, feed(cached, refused, huge, first, second))
    assert outcome(trials) == {
        Method.HEAD: False,
        Method.SYNC: False,
        Method.RANGE: None,
        Method.ABORT: None,
        Method.STREAM: None,
    }
    assert [trial.filename for trial in trials[:2]] == [first.filename, second.filename]
    assert trials[2].detail == "not tested: no suitable uncached file found"
    assert not fake.sent("HEAD", cached.url)


async def test_probing_learns_sizes_with_head_once_that_is_harmless(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.ABORT, Method.STREAM}
    [little] = small(fake, 1)
    files = [little, *medium(fake, 4)]
    trials = await probe(art, feed(*(file.item(size=0) for file in files)))
    assert outcome(trials) == {
        Method.HEAD: False,
        Method.SYNC: False,
        Method.RANGE: False,
        Method.ABORT: True,
    }
    assert trials[0].size == 100
    assert trials[3].size == MIB


async def test_probing_cannot_test_the_rest_where_asking_for_a_size_fetches_the_file(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = set(Method)
    files = medium(fake, 4)
    items = [file.item(size=0) for file in files]
    trials = await probe(art, feed(*items), every=True)
    assert outcome(trials) == {Method.HEAD: True} | dict.fromkeys(list(Method)[1:])
    reason = (
        "not tested: the index gives no file sizes, and a HEAD request for one "
        "makes this Artifactory fetch the file"
    )
    assert [trial.detail for trial in trials[1:]] == [reason] * 4
    # Nothing but the first file was asked for.
    assert [fake.holds(file) for file in files] == [True, False, False, False]
    assert len(fake.sent("HEAD", "/api/pypi/")) == 1
    assert not fake.sent("GET", "/api/pypi/")


async def test_probing_blames_the_files_where_the_index_gives_their_sizes(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = set(Method)
    first, unsized, *rest = small(fake, 4)
    trials = await probe(art, feed(first, unsized.item(size=0), *rest), every=True)
    assert outcome(trials) == {Method.HEAD: True} | dict.fromkeys(list(Method)[1:])
    reason = "not tested: no suitable uncached file found"
    assert [trial.detail for trial in trials[1:]] == [reason] * 4


async def test_a_sync_api_that_sends_the_file_is_no_gain(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = {Method.SYNC, Method.STREAM}
    fake.sync_sends_file = True
    trials = await probe(art, feed(*medium(fake, 6)))
    assert trials[1].works is False
    assert trials[1].detail == "file cached, but all 1.0 MiB of it were sent back"


async def test_probing_a_cache_that_never_shows_a_file(
    fake: FakeArtifactory, art: Artifactory
) -> None:
    fake.caching = set()
    trials = await probe(art, feed(*medium(fake, 6)))
    assert outcome(trials) == {**EVERY_CHEAP_METHOD_FAILED, Method.STREAM: False}
    assert trials[4].detail.startswith("answered HTTP 200, but the file was not cached")


async def test_probing_gives_up_after_looking_at_many_files(
    fake: FakeArtifactory, art: Artifactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.warm.PROBE_LOOKUPS", 3)
    files = small(fake, 10)
    for file in files:
        fake.store(file)
    trials = await probe(art, feed(*files))
    assert outcome(trials) == dict.fromkeys(Method)
    assert len(fake.requests) == 3
