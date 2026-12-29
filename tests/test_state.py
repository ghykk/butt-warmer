# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

from pathlib import Path

import pytest

from artiwarm.config import Method
from artiwarm.plan import Item
from artiwarm.state import (
    Failure,
    Skip,
    State,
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
