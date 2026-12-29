# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Make Artifactory fetch the planned files, within the limits of one run."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Final

import httpx

from artiwarm.artifactory import Artifactory, ArtifactoryError, Attempt, Cached
from artiwarm.config import GIB, MIB, Config, Method
from artiwarm.console import counted, human
from artiwarm.plan import Item
from artiwarm.state import Skip, State

log = logging.getLogger(__name__)

# An untested method is tried on files in this size range only. A smaller file
# can be complete in the socket buffers before a closed connection is noticed,
# which proves nothing, and a larger one makes a failed test a long wait.
TRIAL_MIN_BYTES: Final = MIB
TRIAL_MAX_BYTES: Final = 8 * MIB
TRIAL_FAILURES: Final = 2
DEMOTE_AFTER: Final = 3
ABORT_AFTER: Final = 25
UNVERIFIED_LIMIT: Final = 3
PROBE_LOOKUPS: Final = 300
LOGGED_FAILURES: Final = 20
SETTLE_SECONDS: Final = 15.0
ASSUMED_BYTES_PER_SECOND: Final = 2 * MIB

LABELS: Final = {
    Method.HEAD: "a HEAD request",
    Method.SYNC: "the sync download API",
    Method.RANGE: "a one-byte range request",
    Method.ABORT: "a download closed after the headers",
    Method.STREAM: "a full download",
}


def settle_seconds(method: Method, size: int, ceiling: float) -> float:
    """Return how long a file may take to show up in the cache after a request.

    Args:
        method: How Artifactory was asked.
        size: The file's size, or 0 if unknown.
        ceiling: The longest wait that makes sense.
    """
    if method in {Method.SYNC, Method.STREAM}:
        # Artifactory had the whole file before it finished answering.
        return SETTLE_SECONDS
    return min(ceiling, SETTLE_SECONDS + size / ASSUMED_BYTES_PER_SECOND)


class Methods:
    """Which fetch methods work on this Artifactory, learned from checked outcomes.

    A method counts as working once a file it was used on is found in the
    cache. It counts as not working when that fails while a costlier method
    then succeeds on the same file, so a file that nothing can fetch says
    nothing about the methods.
    """

    def __init__(
        self, verdicts: Mapping[Method, bool], forced: Method | None = None
    ) -> None:
        """Start from what earlier runs learned.

        Args:
            verdicts: Methods already known to work or not to work.
            forced: The only method to use, if the configuration names one.
        """
        self._verdicts = dict(verdicts)
        self._forced = forced
        self._strikes: dict[Method, int] = {}

    def candidates(self, size: int) -> tuple[Method, ...]:
        """Return the methods to try on a file of this size, cheapest first."""
        if self._forced is not None:
            return (self._forced,)
        trial = TRIAL_MIN_BYTES <= size <= TRIAL_MAX_BYTES
        chosen: list[Method] = []
        for method in Method:
            verdict = self._verdicts.get(method)
            if method is Method.STREAM or verdict or (verdict is None and trial):
                chosen.append(method)
        return tuple(chosen)

    def record(self, method: Method, *, worked: bool) -> bool | None:
        """Take in a checked outcome.

        Returns:
            The method's verdict if this outcome changed it, otherwise None.
        """
        if method is Method.STREAM or self._forced is not None:
            return None
        before = self._verdicts.get(method)
        if worked:
            self._strikes[method] = 0
            self._verdicts[method] = True
            return None if before else True
        strikes = self._strikes[method] = self._strikes.get(method, 0) + 1
        if strikes < (TRIAL_FAILURES if before is None else DEMOTE_AFTER):
            return None
        self._verdicts[method] = False
        return False


@dataclass(slots=True)
class Totals:
    """What a run has done so far."""

    planned: int = 0
    known_cached: int = 0
    found_cached: int = 0
    warmed: int = 0
    warmed_bytes: int = 0
    transferred: int = 0
    failed: int = 0
    not_due: int = 0
    too_large: int = 0
    deferred: int = 0
    metadata_missing: int = 0
    stop_reason: str = ""
    gave_up: bool = False

    @property
    def already_cached(self) -> int:
        """Files that needed no fetching."""
        return self.known_cached + self.found_cached


@dataclass(slots=True)
class Warmer:
    """Works through planned files until they are cached or a limit is hit."""

    cfg: Config
    art: Artifactory
    state: State
    methods: Methods
    on_progress: Callable[[Totals], None] | None = None
    clock: Callable[[], float] = time.monotonic
    totals: Totals = field(default_factory=Totals)
    _claimed: int = 0
    _attempted: int = 0
    _streak: int = 0
    _unverified: int = 0
    _fatal: ArtifactoryError | httpx.HTTPError | None = None

    async def run(self, items: AsyncGenerator[Item]) -> Totals:
        """Cache the files in the order given, several at a time.

        Raises:
            ArtifactoryError: Artifactory will not work with us at all.
            httpx.HTTPError: Planning lost its connection for good.
        """
        limits = self.cfg.limits
        deadline = self.clock() + limits.minutes_per_run * 60
        slots = asyncio.Semaphore(limits.downloads)
        async with aclosing(items), asyncio.TaskGroup() as tasks:
            try:
                async for item in items:
                    if limits.minutes_per_run and self.clock() > deadline:
                        self._stop(
                            f"the time limit of {limits.minutes_per_run:g} min per run"
                        )
                    if self.totals.stop_reason:
                        break
                    if await self._wanted(item):
                        # Waiting for a free slot here keeps planning, which
                        # costs requests too, only just ahead of the fetching.
                        await slots.acquire()
                        task = tasks.create_task(self._guarded(item))
                        task.add_done_callback(lambda _: slots.release())
            except (ArtifactoryError, httpx.HTTPError) as error:
                # The planner cannot go on. What is being fetched may finish.
                # Raised from here, the error would also come out wrapped in
                # a group, which no caller is prepared for.
                self._fatal = self._fatal or error
        if self._fatal is not None:
            raise self._fatal
        return self.totals

    async def _wanted(self, item: Item) -> bool:
        """Count a planned file, and say whether Artifactory is to be asked."""
        self.totals.planned += 1
        days = self.cfg.limits.recheck_days
        skip = await self.state.skip_reason(item.key, recheck_days=days)
        if skip is Skip.CACHED:
            self.totals.known_cached += 1
        elif skip is Skip.WAITING:
            self.totals.not_due += 1
        return skip is None

    def _stop(self, reason: str) -> None:
        self.totals.stop_reason = self.totals.stop_reason or reason

    async def _guarded(self, item: Item) -> None:
        try:
            await self._one(item)
        except ArtifactoryError as error:
            self._fatal = self._fatal or error
            self._stop(str(error))
        except httpx.HTTPError as error:
            await self._fail(item, f"{type(error).__name__} talking to Artifactory")
        if self.on_progress is not None:
            self.on_progress(self.totals)

    async def _one(self, item: Item) -> None:
        if self.totals.stop_reason:
            self.totals.deferred += 1
            return
        cached = await self.art.lookup(item.key)
        if cached is not None:
            await self._accept(item, cached, by_tool=False)
            return
        size = item.size
        if not size:
            # The index gave no size. A HEAD costs nothing and tells us.
            size = (await self.art.fetch(Method.HEAD, item.key, item.url)).size
        if not self._claim(size):
            return
        cached = None
        try:
            cached, attempt = await self._fetch(item, size)
        finally:
            # A file that did not make it gives its room back. One that did
            # keeps it, at the size it turned out to have.
            self._claimed += (cached.size if cached is not None else 0) - size
        if cached is not None:
            await self._accept(item, cached, by_tool=True)
        else:
            await self._fail(item, self._explain(attempt))

    def _claim(self, size: int) -> bool:
        """Take room in this run's allowance, or say that the file must wait.

        What is claimed covers the files being fetched and the files that this
        run has cached, so files that are fetched side by side cannot each
        count on the room that the other one is about to use.
        """
        limits = self.cfg.limits
        if limits.max_file_gib and size > limits.max_file_gib * GIB:
            self.totals.too_large += 1
            return False
        # A file bigger than the whole allowance is still taken when the run
        # has used nothing yet; otherwise it would hold up every later run.
        if self._claimed and self._claimed + size > limits.gib_per_run * GIB:
            self._stop(f"the size limit of {limits.gib_per_run:g} GiB per run")
        elif self._attempted >= limits.files_per_run:
            self._stop(f"the limit of {counted(limits.files_per_run, 'file')} per run")
        if self.totals.stop_reason:
            self.totals.deferred += 1
            return False
        self._claimed += size
        self._attempted += 1
        return True

    async def _fetch(self, item: Item, size: int) -> tuple[Cached | None, Attempt]:
        """Try the methods in turn until the file is in the cache."""
        failed: list[Method] = []
        attempt = Attempt(error="no way to fetch it was tried")
        for method in self.methods.candidates(size):
            attempt = await self.art.fetch(method, item.key, item.url)
            self.totals.transferred += attempt.received
            patience = 0.0
            if attempt.ok:
                ceiling = self.cfg.artifactory.warm_timeout_seconds
                patience = settle_seconds(method, size, ceiling)
            # Look even after an error: a proxy that cuts a long request off
            # does not stop Artifactory from finishing the download.
            cached = await self.art.wait_cached(item.key, patience)
            if cached is not None:
                await self._learn(method, worked=True)
                for earlier in failed:
                    await self._learn(earlier, worked=False)
                return cached, attempt
            failed.append(method)
        if attempt.ok:
            self._unverified += 1
            seen_any = self.totals.warmed + self.totals.already_cached
            if self._unverified >= UNVERIFIED_LIMIT and not seen_any:
                msg = (
                    "downloads succeed, but no file shows up in "
                    f"{self.cfg.artifactory.cache_repo}; artifactory.cache_repo "
                    "must name the cache of the remote repository that fetches "
                    "from PyPI"
                )
                raise ArtifactoryError(msg)
        return None, attempt

    async def _learn(self, method: Method, *, worked: bool) -> None:
        verdict = self.methods.record(method, worked=worked)
        if verdict is None:
            return
        await self.state.set_method_verdict(method, works=verdict)
        if verdict:
            log.info("Artifactory caches a file after %s.", LABELS[method])
        else:
            log.info("Artifactory does not cache a file after %s.", LABELS[method])

    def _explain(self, attempt: Attempt) -> str:
        if attempt.status == httpx.codes.FORBIDDEN:
            return (
                "refused by Artifactory (HTTP 403): a security or curation "
                "policy, or a missing permission"
            )
        if attempt.ok:
            cache = self.cfg.artifactory.cache_repo
            return f"request accepted, but the file never appeared in {cache}"
        return str(attempt)

    async def _accept(self, item: Item, cached: Cached, *, by_tool: bool) -> None:
        if item.sha256 and cached.sha256 and item.sha256 != cached.sha256:
            error = (
                f"checksum mismatch: the index says sha256 {item.sha256[:16]}…, "
                f"Artifactory holds {cached.sha256[:16]}…"
            )
            await self._fail(item, error)
            return
        await self.state.record_cached(
            item,
            path=cached.path,
            size=cached.size,
            sha256=cached.sha256,
            by_tool=by_tool,
        )
        self._streak = 0
        if by_tool:
            self.totals.warmed += 1
            self.totals.warmed_bytes += cached.size
            log.debug("Cached %s (%s).", item.filename, human(cached.size))
        else:
            self.totals.found_cached += 1
        if item.metadata_url:
            await self._fetch_metadata(item)

    async def _fetch_metadata(self, item: Item) -> None:
        """Ask for the metadata file that the index offers beside a file.

        An installer that sees the offer reads that file first, and pip stops
        when it cannot be had. Artifactory fetches it like any other file,
        only when somebody asks, so a cache that is to serve the file while
        PyPI is out of reach needs both. The file itself is in the cache
        either way, so a problem here is reported and nothing more.
        """
        attempt = await self.art.fetch_metadata(item.metadata_url)
        if attempt.ok:
            return
        self.totals.metadata_missing += 1
        few = self.totals.metadata_missing <= LOGGED_FAILURES
        log.log(
            logging.WARNING if few else logging.DEBUG,
            "Artifactory offers metadata for %s but does not serve it: %s",
            item.filename,
            attempt,
        )

    async def _fail(self, item: Item, error: str) -> None:
        await self.state.record_failed(item, error)
        self.totals.failed += 1
        self._streak += 1
        level = (
            logging.WARNING if self.totals.failed <= LOGGED_FAILURES else logging.DEBUG
        )
        log.log(level, "Failed %s: %s", item.filename, error)
        if self._streak >= ABORT_AFTER:
            self.totals.gave_up = True
            self._stop(f"{ABORT_AFTER} failures in a row, the last one: {error}")


@dataclass(frozen=True, slots=True)
class Trial:
    """The outcome of testing one fetch method on one file."""

    method: Method
    filename: str
    size: int
    works: bool | None
    detail: str


async def probe(
    art: Artifactory, items: AsyncGenerator[Item], *, every: bool = False
) -> list[Trial]:
    """Test the fetch methods, cheapest first, each on its own uncached file.

    Args:
        art: The repository to test.
        items: Planned files to pick test files from.
        every: Go on after the first method that works.

    Returns:
        One trial per method that was reached, in order. A trial whose
        ``works`` is None found no suitable file.
    """
    trials: list[Trial] = []
    pending = list(Method)
    lookups = 0
    async with aclosing(items):
        async for item in items:
            lookups += 1
            if await art.lookup(item.key) is None:
                head_is_free = any(
                    trial.method is Method.HEAD and trial.works is False
                    for trial in trials
                )
                trial = await _trial(art, pending[0], item, head_is_free=head_is_free)
                if trial is not None:
                    trials.append(trial)
                    del pending[0]
                    if trial.works and not every:
                        pending.clear()
            if not pending or lookups >= PROBE_LOOKUPS:
                break
    trials += [
        Trial(method, "", 0, None, "not tested: no suitable uncached file found")
        for method in pending
    ]
    return trials


async def _trial(
    art: Artifactory, method: Method, item: Item, *, head_is_free: bool
) -> Trial | None:
    """Test a method on a file, or return None if the file cannot settle it.

    Args:
        art: The repository to test.
        method: The method under test.
        item: An uncached file.
        head_is_free: A HEAD request is known not to cache anything here, so it
            may be used to learn the size of a file the index gives no size for.
    """
    if method is Method.HEAD:
        return await _trial_head(art, item)
    size = item.size
    if not size and head_is_free:
        size = (await art.fetch(Method.HEAD, item.key, item.url)).size
    if not TRIAL_MIN_BYTES <= size <= TRIAL_MAX_BYTES:
        return None
    attempt = await art.fetch(method, item.key, item.url)
    if not attempt.ok:
        return await _refused(art, method, item, size, attempt)
    patience = settle_seconds(method, size, art.cfg.warm_timeout_seconds)
    works = False
    if await art.wait_cached(item.key, patience) is None:
        detail = (
            f"answered {attempt}, but the file was not cached {patience:.0f} s later"
        )
    elif method is Method.SYNC and attempt.received > size // 2:
        detail = f"file cached, but all {human(attempt.received)} of it were sent back"
    else:
        works = True
        detail = f"file cached, {human(attempt.received)} of it sent to this machine"
    return Trial(method, item.filename, size, works, detail)


async def _trial_head(art: Artifactory, item: Item) -> Trial | None:
    """Test whether a HEAD request is enough; a file of any size can prove it."""
    attempt = await art.fetch(Method.HEAD, item.key, item.url)
    size = item.size or attempt.size
    if not attempt.ok:
        return await _refused(art, Method.HEAD, item, size, attempt)
    waited = min(size, TRIAL_MAX_BYTES)
    patience = settle_seconds(Method.HEAD, waited, art.cfg.warm_timeout_seconds)
    if await art.wait_cached(item.key, patience) is not None:
        return Trial(Method.HEAD, item.filename, size, works=True, detail="file cached")
    if not size or size > TRIAL_MAX_BYTES:
        return None  # it may be so big that Artifactory is still fetching it
    detail = f"answered {attempt}, but the file was not cached {patience:.0f} s later"
    return Trial(Method.HEAD, item.filename, size, works=False, detail=detail)


async def _refused(
    art: Artifactory, method: Method, item: Item, size: int, attempt: Attempt
) -> Trial | None:
    """Tell a method that does not work from a file that cannot be had.

    A policy may refuse one file, which says nothing about the method. A full
    download of the same file tells the two apart.
    """
    if method is not Method.STREAM:
        control = await art.fetch(Method.STREAM, item.key, item.url)
        if control.ok:
            detail = f"answered {attempt}"
            return Trial(method, item.filename, size, works=False, detail=detail)
    return None
