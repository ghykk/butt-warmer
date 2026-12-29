# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from artiwarm.config import Method
from artiwarm.plan import Item
from artiwarm.state import (
    FORMAT,
    Failure,
    Skip,
    State,
    StateError,
    StateLockedError,
    TierSummary,
    open_state,
)
from tests.helpers import DAY, Clock

HOUR = DAY / 24


def planned(filename: str, *, tier: str = "base", size: int = 10) -> Item:
    project, version = filename.split("-")[:2]
    return Item(
        key=f"aa/bb/cc/{filename}",
        url=f"https://artifactory.test/{filename}",
        project=project,
        version=version,
        filename=filename,
        size=size,
        sha256="index-digest",
        tier=tier,
    )


WHEEL = planned("demo-1.0-py3-none-any.whl")


async def cache(state: State, item: Item, *, by_tool: bool = True) -> None:
    await state.record_cached(
        item, path=f"packages/{item.key}", size=item.size, sha256="d", by_tool=by_tool
    )


async def test_a_file_never_seen_is_not_skipped(state: State) -> None:
    assert await state.skip_reason(WHEEL.key, recheck_days=14) is None


async def test_a_cached_file_is_skipped_until_it_is_due_for_a_check(
    state: State, clock: Clock
) -> None:
    await cache(state, WHEEL)
    assert await state.skip_reason(WHEEL.key, recheck_days=14) is Skip.CACHED
    clock.pass_days(13.9)
    assert await state.skip_reason(WHEEL.key, recheck_days=14) is Skip.CACHED
    clock.pass_days(0.2)
    assert await state.skip_reason(WHEEL.key, recheck_days=14) is None


async def test_with_no_recheck_time_every_run_asks_artifactory(state: State) -> None:
    await cache(state, WHEEL)
    assert await state.skip_reason(WHEEL.key, recheck_days=0) is None


async def test_a_failed_file_waits_longer_after_each_failure(
    state: State, clock: Clock
) -> None:
    waits: list[float] = []
    for attempt in range(1, 9):
        await state.record_failed(WHEEL, f"error {attempt}")
        [failure] = await state.failures()
        assert failure.attempts == attempt
        assert failure.error == f"error {attempt}"
        waits.append((failure.retry_at - clock.now) / HOUR)
        clock.pass_days(30)
    assert waits == [6, 12, 24, 48, 96, 192, 336, 336]


async def test_a_failed_file_is_skipped_until_its_next_try(
    state: State, clock: Clock
) -> None:
    await state.record_failed(WHEEL, "HTTP 500")
    assert await state.skip_reason(WHEEL.key, recheck_days=14) is Skip.WAITING
    clock.pass_days(0.26)
    assert await state.skip_reason(WHEEL.key, recheck_days=14) is None


async def test_success_clears_a_failure(state: State) -> None:
    await state.record_failed(WHEEL, "HTTP 500")
    await state.record_failed(WHEEL, "HTTP 500")
    await cache(state, WHEEL)
    assert await state.failures() == []
    assert await state.skip_reason(WHEEL.key, recheck_days=14) is Skip.CACHED
    await state.record_failed(WHEEL, "checksum mismatch")
    [failure] = await state.failures()
    assert failure == Failure(WHEEL.filename, "checksum mismatch", 1, failure.retry_at)


async def test_the_summary_counts_per_tier_in_the_order_first_seen(
    state: State,
) -> None:
    await cache(state, planned("zlib-1.0.tar.gz", tier="wide", size=1000))
    await cache(state, WHEEL, by_tool=False)
    await cache(state, planned("demo-1.0.tar.gz", size=5))
    await cache(state, planned("other-2.0.tar.gz"))
    await state.record_failed(planned("broken-1.0.tar.gz"), "HTTP 403")
    assert await state.summary() == [
        TierSummary(
            "wide", projects=1, cached=1, cached_bytes=1000, by_tool=1, failed=0
        ),
        TierSummary("base", projects=3, cached=3, cached_bytes=25, by_tool=2, failed=1),
    ]


async def test_a_file_this_tool_fetched_stays_counted_as_such(state: State) -> None:
    await cache(state, WHEEL, by_tool=True)
    await cache(state, WHEEL, by_tool=False)
    [summary] = await state.summary()
    assert summary.by_tool == 1


async def test_failures_come_newest_first_and_can_be_limited(
    state: State, clock: Clock
) -> None:
    for number in range(5):
        await state.record_failed(planned(f"demo-{number}.0.tar.gz"), "HTTP 500")
        clock.pass_days(1)
    failures = await state.failures(limit=3)
    assert [failure.filename for failure in failures] == [
        "demo-4.0.tar.gz",
        "demo-3.0.tar.gz",
        "demo-2.0.tar.gz",
    ]


async def test_what_was_learned_about_methods_is_kept(state: State) -> None:
    assert await state.method_verdicts() == {}
    await state.set_method_verdict(Method.HEAD, works=False)
    await state.set_method_verdict(Method.RANGE, works=True)
    await state.set_method_verdict(Method.HEAD, works=True)
    verdicts = await state.method_verdicts()
    assert verdicts == {Method.HEAD: True, Method.RANGE: True}


async def test_the_layout_of_the_cache_is_kept(state: State) -> None:
    assert await state.layout() is None
    await state.set_layout("packages/")
    await state.set_layout("")
    assert await state.layout() == ""


async def test_metadata_is_kept_per_file(state: State) -> None:
    assert await state.get_metadata(WHEEL.filename) is None
    await state.set_metadata(WHEEL.filename, '{"requires": []}')
    await state.set_metadata(WHEEL.filename, '{"requires": ["idna"]}')
    assert await state.get_metadata(WHEEL.filename) == '{"requires": ["idna"]}'


async def test_the_top_packages_are_kept_for_a_month(
    state: State, clock: Clock
) -> None:
    assert await state.top_packages() is None
    assert await state.top_packages(even_if_old=True) is None
    await state.set_top_packages(("boto3", "urllib3"))
    clock.pass_days(29)
    assert await state.top_packages() == ("boto3", "urllib3")
    clock.pass_days(2)
    assert await state.top_packages() is None
    assert await state.top_packages(even_if_old=True) == ("boto3", "urllib3")


async def test_everything_is_still_there_after_reopening(
    tmp_path: Path, clock: Clock
) -> None:
    path = tmp_path / "kept.sqlite3"
    async with open_state(path, clock=clock) as state:
        await cache(state, WHEEL)
        await state.set_method_verdict(Method.SYNC, works=True)
    async with open_state(path, clock=clock) as state:
        assert await state.skip_reason(WHEEL.key, recheck_days=14) is Skip.CACHED
        assert await state.method_verdicts() == {Method.SYNC: True}


async def test_only_one_run_at_a_time_may_change_the_state(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    async with open_state(path, exclusive=True) as state:
        await cache(state, WHEEL)
        with pytest.raises(StateLockedError, match="another artiwarm run"):
            async with open_state(path, exclusive=True):
                pytest.fail("the second run got in")
        # Looking is allowed while a run is going on.
        async with open_state(path) as reader:
            assert len(await reader.summary()) == 1
    async with open_state(path, exclusive=True):
        pass


async def test_the_folder_of_the_state_file_is_made(tmp_path: Path) -> None:
    path = tmp_path / "var" / "lib" / "state.sqlite3"
    async with open_state(path) as state:
        await cache(state, WHEEL)
    assert path.is_file()


async def test_a_folder_that_cannot_be_made_is_said_in_words(tmp_path: Path) -> None:
    in_the_way = tmp_path / "var"
    in_the_way.write_text("a file where the folder should be", encoding="utf-8")
    path = in_the_way / "state.sqlite3"
    with pytest.raises(
        StateError, match=r"cannot use the state file .*state\.sqlite3: "
    ):
        async with open_state(path, exclusive=True):
            pytest.fail("opened a state file inside a file")


async def test_a_state_file_that_cannot_be_opened_is_said_in_words(
    tmp_path: Path,
) -> None:
    with pytest.raises(StateError, match=r"cannot open the state file .*: unable to"):
        async with open_state(tmp_path):
            pytest.fail("opened a folder as a state file")


async def test_a_state_file_that_cannot_be_opened_leaves_no_thread_behind(
    tmp_path: Path,
) -> None:
    before = set(threading.enumerate())
    with pytest.raises(StateError):
        async with open_state(tmp_path):
            pytest.fail("opened a folder as a state file")
    # A thread that is still at it here would report to the event loop once
    # more, and the loop may be closed by then, as it is when a command ends.
    assert set(threading.enumerate()) <= before


async def test_a_file_that_is_no_database_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    path.write_text("Not a database, whatever the name says. " * 30, encoding="utf-8")
    with pytest.raises(StateError, match=r"cannot use the state file .*: file is not"):
        async with open_state(path):
            pytest.fail("opened a text file as a state file")
    # Nothing holds the file afterwards, so it can be moved out of the way.
    path.unlink()


async def test_the_state_file_says_which_format_it_has(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    async with open_state(path):
        pass
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (FORMAT,)


async def test_a_state_file_of_a_later_version_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute(f"PRAGMA user_version = {FORMAT + 1}")
        db.execute("CREATE TABLE files (something_else TEXT)")
    before = path.read_bytes()
    with pytest.raises(StateError, match=f"it has format {FORMAT + 1}, written by"):
        async with open_state(path):
            pytest.fail("opened a state file that a later version wrote")
    assert path.read_bytes() == before
