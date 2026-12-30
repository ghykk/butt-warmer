# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Make Artifactory fetch the planned files, within the limits of one run."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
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

# What a file can tell about a method depends on its size. A file under the
# first bound can be complete in the socket buffers before a closed connection
# is noticed, so finding it cached proves nothing for a method that stops
# early. A file over the second may still be on its way when the wait for it
# ends, so missing it proves nothing either, and makes a failed try a long one.
TRIAL_MIN_BYTES: Final = MIB
TRIAL_MAX_BYTES: Final = 8 * MIB
RULED_OUT_AFTER: Final = 3
# A method that has worked on this server and then fails is left out for this
# long and no longer: the server was most likely slow or busy for a while, and
# dropping the method for good would mean downloading every file from then on.
BENCH_SECONDS: Final = 600.0
ABORT_AFTER: Final = 25
UNVERIFIED_LIMIT: Final = 3
PROBE_LOOKUPS: Final = 300
LOGGED_FAILURES: Final = 20
SETTLE_SECONDS: Final = 15.0
ASSUMED_BYTES_PER_SECOND: Final = 2 * MIB

NO_FILE: Final = "not tested: no suitable uncached file found"
NO_SIZES: Final = (
    "not tested: the index gives no file sizes, and a HEAD request for one "
    "makes this Artifactory fetch the file"
)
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
    """Which fetch methods to use on this Artifactory.

    A HEAD request comes first for every file: a real Artifactory was seen to
    fetch and keep wheels and source distributions after one. The methods
    between that and a full download are used once they have been seen to
    work, and are tried out for it where a HEAD request was not enough.

    A method counts as working once a file it was used on is found in the
    cache. It counts as failing when a few files in a row do not show up
    after it and a costlier method then gets them cached, so a file that
    nothing can fetch says nothing about the methods. A method that fails
    without ever having worked here is ruled out. One that has worked here
    is only left out for a while.
    """

    def __init__(
        self,
        verdicts: Mapping[Method, bool],
        forced: Method | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start from what earlier runs learned.

        Args:
            verdicts: Methods already seen to work or not to work.
            forced: The only method to use, if the configuration names one.
            clock: Tells the time in seconds; tests replace it.
        """
        self._verdicts = dict(verdicts)
        self._forced = forced
        self._clock = clock
        self._strikes: dict[Method, int] = {}
        self._benched_until: dict[Method, float] = {}

    def relies_on(self, method: Method) -> bool:
        """Say whether a method is used on files of every size right now."""
        if self._forced is not None:
            return method is self._forced
        if method is Method.STREAM:
            return True
        if self._benched(method):
            return False
        # A HEAD request is taken to work until it is seen not to.
        return self._verdicts.get(method, method is Method.HEAD)

    def _benched(self, method: Method) -> bool:
        return self._clock() < self._benched_until.get(method, 0.0)

    def proven(self, method: Method) -> bool:
        """Say whether a method has been seen to work on this server."""
        return self._verdicts.get(method) is True

    @property
    def head_is_free(self) -> bool:
        """Whether a HEAD request was seen to fetch nothing on this server.

        Then one may ask for the size of a file that the index gives none for.
        """
        return self._verdicts.get(Method.HEAD) is False

    def candidates(self, size: int) -> tuple[Method, ...]:
        """Return the methods to try on a file, cheapest first.

        Args:
            size: The file's size, or 0 as long as nobody has told it.
        """
        trial = self._forced is None and TRIAL_MIN_BYTES <= size <= TRIAL_MAX_BYTES
        return tuple(
            method
            for method in Method
            if self.relies_on(method) or (trial and method not in self._verdicts)
        )

    def record(self, method: Method, size: int, *, worked: bool) -> bool | None:
        """Take in what a look into the cache showed after a request.

        Args:
            method: How the file was asked for.
            size: The file's size.
            worked: Whether that put the file into the cache. If not, a
                costlier method did.

        Returns:
            True if the method is now known to work and was not before, False
            if it is left out from now on and was not before, otherwise None.
            Whether leaving it out is for good is what ``proven`` tells.
        """
        if method is Method.STREAM or self._forced is not None:
            return None
        known = self._verdicts.get(method)
        if worked:
            self._strikes[method] = 0
            self._benched_until.pop(method, None)
            self._verdicts[method] = True
            return None if known else True
        left_out = known is False or self._benched(method)
        if left_out or size > TRIAL_MAX_BYTES:
            # Either this is a file that was on its way before the method was
            # left out, or one so big that it may only have been slow.
            return None
        self._strikes[method] = self._strikes.get(method, 0) + 1
        if self._strikes[method] < RULED_OUT_AFTER:
            return None
        self._strikes[method] = 0
        if known:
            self._benched_until[method] = self._clock() + BENCH_SECONDS
        else:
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
    oversized: int = 0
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
        except httpx.InvalidURL as error:
            # A file's key comes from an index page, which may hold anything.
            await self._fail(item, f"its place in the cache has no valid URL: {error}")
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
        if not size and self.methods.head_is_free:
            # The index gave no size, and asking for it fetches nothing here.
            size = (await self.art.fetch(Method.HEAD, item.key, item.url)).size
        if not self._claim(size):
            return
        cached, attempt = await self._fetch(item, size)
        if cached is not None:
            await self._accept(item, cached, by_tool=True)
        else:
            await self._fail(item, self._explain(attempt))

    def _too_large(self, size: int) -> bool:
        cap = self.cfg.limits.max_file_gib
        return bool(cap) and size > cap * GIB

    def _claim(self, size: int) -> bool:
        """Take room in this run's allowance, or say that the file must wait.

        What is claimed covers the files being fetched and the files that this
        run has cached, so files that are fetched side by side cannot each
        count on the room that the other one is about to use.

        Args:
            size: The file's size, or 0 if only the request for it will tell.
        """
        limits = self.cfg.limits
        if self._too_large(size):
            self.totals.too_large += 1
            return False
        # Either limit is none at 0. A file bigger than the whole allowance is
        # still taken when the run has used nothing yet; otherwise it would
        # hold up every later run.
        room = limits.gib_per_run * GIB
        if room and self._claimed and self._claimed + size > room:
            self._stop(f"the size limit of {limits.gib_per_run:g} GiB per run")
        elif limits.files_per_run and self._attempted >= limits.files_per_run:
            self._stop(f"the limit of {counted(limits.files_per_run, 'file')} per run")
        if self.totals.stop_reason:
            self.totals.deferred += 1
            return False
        self._claimed += size
        self._attempted += 1
        return True

    async def _fetch(self, item: Item, size: int) -> tuple[Cached | None, Attempt]:
        """Ask for a file in one way after another until it is in the cache.

        Args:
            item: The file.
            size: Its size, for which room is claimed, or 0 if the index gave
                none. Then the first answer that states it tells it, or else
                the cache does, and room is claimed late.

        Returns:
            The file as the cache holds it, or None, and the last answer.
        """
        attempt = Attempt(error="no way to fetch it was tried")
        tried: list[Method] = []
        missed: list[Method] = []
        cached = None
        try:
            while (method := self._untried(size, tried)) is not None:
                tried.append(method)
                attempt = await self.art.fetch(method, item.key, item.url)
                self.totals.transferred += attempt.received
                if not size and attempt.size:
                    size = self._claim_late(attempt.size)
                patience = self._patience(method, size, attempt)
                cached = await self.art.wait_cached(item.key, patience)
                if cached is not None:
                    if not size:
                        # Not even the answer told the size. The cache does.
                        size = self._claim_late(cached.size)
                    await self._learn(method, cached.size, worked=True)
                    for earlier in missed:
                        await self._learn(earlier, cached.size, worked=False)
                    return cached, attempt
                if attempt.definite:
                    # A request that a busy server turned away for now says
                    # nothing about what the method does when it is served.
                    missed.append(method)
                if self._too_large(size):
                    # Only the answer told the size. Artifactory may be at the
                    # file anyway, but nothing more is asked for it.
                    return None, Attempt(error=self._over_the_cap(size))
        finally:
            # A file that did not make it gives its room back. One that did
            # keeps it, at the size it turned out to have.
            self._claimed += (cached.size if cached is not None else 0) - size
        if attempt.ok:
            self._count_unseen(tried[-1])
        return None, attempt

    def _claim_late(self, size: int) -> int:
        """Take room for a file whose size came out only after it was asked for.

        By then it is too late to leave a file out, so one over the cap is
        counted instead.

        Returns:
            The size.
        """
        self._claimed += size
        if self._too_large(size):
            self.totals.oversized += 1
        return size

    def _untried(self, size: int, tried: Sequence[Method]) -> Method | None:
        """Return the next method for a file, or None when none is left.

        The size may have come with the last answer, and it is the size that
        decides which methods may be tried out on a file.
        """
        candidates = self.methods.candidates(size)
        return next((method for method in candidates if method not in tried), None)

    def _patience(self, method: Method, size: int, attempt: Attempt) -> float:
        """Return how long to look for a file in the cache after a request."""
        if not attempt.ok:
            # One look all the same: a proxy that cuts a long request off does
            # not stop Artifactory from finishing the download.
            return 0.0
        ceiling = self.cfg.artifactory.warm_timeout_seconds
        return settle_seconds(method, size, ceiling)

    def _over_the_cap(self, size: int) -> str:
        return (
            f"{human(size)} is more than max_file_gib allows; only the request "
            "for it told its size, and it was not asked for again"
        )

    def _count_unseen(self, method: Method) -> None:
        """Count a file that Artifactory was asked for with success, in vain.

        Raises:
            ArtifactoryError: This run has seen nothing else, so it looks for
                the cache in the wrong place, or asks in a way that is not
                enough here.
        """
        self._unverified += 1
        seen_any = self.totals.warmed + self.totals.already_cached
        if self._unverified < UNVERIFIED_LIMIT or seen_any:
            return
        cache = self.cfg.artifactory.cache_repo
        names_cache = (
            "artifactory.cache_repo must name the cache of the remote repository "
            "that fetches from PyPI"
        )
        if method is Method.STREAM:
            msg = f"downloads succeed, but no file shows up in {cache}; {names_cache}"
        else:
            msg = (
                f"Artifactory answers {LABELS[method]} with success, but no file "
                f"shows up in {cache}; either artifactory.method = {method} is "
                f"not enough to make this server fetch a file, or {names_cache}"
            )
        raise ArtifactoryError(msg)

    async def _learn(self, method: Method, size: int, *, worked: bool) -> None:
        proven = self.methods.proven(method)
        relied_on = self.methods.relies_on(method)
        verdict = self.methods.record(method, size, worked=worked)
        if verdict is None:
            return
        label = LABELS[method]
        if verdict:
            await self.state.set_method_verdict(method, works=True)
            log.info("Artifactory caches a file after %s.", label)
        elif proven:
            log.warning(
                "Artifactory did not cache %d files in a row after %s, which it "
                "has done before. It is left out for the next %g minutes.",
                RULED_OUT_AFTER,
                label,
                BENCH_SECONDS / 60,
            )
        else:
            await self.state.set_method_verdict(method, works=False)
            # Every file went through a method that was relied on, so losing
            # it costs something. One that was being tried out is no loss.
            log.log(
                logging.WARNING if relied_on else logging.INFO,
                "Artifactory does not cache a file after %s. It is left out from "
                "now on; artiwarm probe tests it afresh.",
                label,
            )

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
    # Files passed over since the last trial, by whether the index gave a size.
    sized = unsized = 0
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
                    sized = unsized = 0
                    if trial.works and not every:
                        pending.clear()
                elif item.size:
                    sized += 1
                else:
                    unsized += 1
            if not pending or lookups >= PROBE_LOOKUPS:
                break
    # Where a HEAD request fetches a file, nobody may ask for a size: the
    # method under test would get the credit for what the question did.
    head_fetches = any(trial.method is Method.HEAD and trial.works for trial in trials)
    detail = NO_SIZES if head_fetches and unsized and not sized else NO_FILE
    trials += [Trial(method, "", 0, None, detail) for method in pending]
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
