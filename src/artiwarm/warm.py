"""Make Artifactory fetch the planned files, within the run's limits."""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from typing import Iterator

import requests

from .artifactory import Artifactory, Attempt, Cached, Fatal
from .config import GIB, Config
from .plan import Item
from .state import State

log = logging.getLogger("artiwarm")

METHODS = ("sync", "head", "stream")  # least traffic first
LABELS = {"sync": "Sync download API", "head": "HEAD request", "stream": "Plain download"}
HEAD_PROBE_WAIT = 20  # seconds to wait for a HEAD to show an effect, when testing
ABORT_AFTER = 25  # failures in a row, with no success in between


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError


@dataclass
class Trial:
    method: str
    works_as: str | None  # the method to use from now on, if the trial succeeded
    cached: Cached | None
    attempt: Attempt
    verdict: str


def try_method(art: Artifactory, method: str, item: Item) -> Trial:
    """Use one method on a file that is not cached yet, and check what it did."""
    a = art.trigger(method, item.key, item.url)
    if not a.ok:
        return Trial(method, None, None, a, f"failed (HTTP {a.status})" if a.status else f"failed ({a.error})")
    cached = art.wait_cached(item.key, {"sync": 10, "head": HEAD_PROBE_WAIT, "stream": 30}[method])
    repo = art.cfg.cache_repo
    if method == "sync":
        if not cached:
            return Trial(method, None, None, a, f"answered HTTP {a.status}, but the file did not appear in {repo}")
        if a.received >= max(cached.size // 2, 16384):
            return Trial(method, "stream", cached, a,
                         f"cached the file, but sent all {human(a.received)} of it back as well, "
                         "so it saves nothing over a plain download")
        return Trial(method, "sync", cached, a,
                     f"works. Artifactory cached {human(cached.size)} and sent back {human(a.received)}")
    if method == "head":
        if not cached:
            return Trial(method, None, None, a, f"answered HTTP {a.status}, but the file was still not in {repo} "
                         f"{HEAD_PROBE_WAIT} s later. HEAD does not make this instance cache files")
        return Trial(method, "head", cached, a, f"works. Artifactory cached {human(cached.size)} and sent no content")
    if not cached:
        return Trial(method, None, None, a, f"the download succeeded, but the file is not visible in {repo}. "
                     "Check artifactory.cache_repo, and that the repository stores artifacts locally")
    return Trial(method, "stream", cached, a, f"works, with {human(a.received)} transferred to this machine and discarded")


def find_method(art: Artifactory, item: Item) -> list[Trial]:
    """Try the methods in order on one file until one works."""
    trials = []
    for method in METHODS:
        trials.append(try_method(art, method, item))
        if trials[-1].works_as:
            break
    return trials


class Warmer:
    def __init__(self, cfg: Config, art: Artifactory, state: State) -> None:
        self.cfg, self.art, self.state = cfg, art, state
        self.stats: Counter = Counter()
        self.warmed_bytes = 0
        self.transferred = 0
        self.stop_reason = ""
        self.fatal: Exception | None = None
        self._lock = threading.Lock()
        self._method_lock = threading.Lock()
        self._method = cfg.artifactory.method if cfg.artifactory.method != "auto" else state.fact("method")
        self._reserved = 0
        self._attempted = 0
        self._streak = 0

    def run(self, items: Iterator[Item]) -> None:
        limits = self.cfg.limits
        slots = threading.BoundedSemaphore(limits.downloads * 4)  # keeps planning just ahead of the work
        started = last_note = time.monotonic()
        with closing(items), ThreadPoolExecutor(limits.downloads, thread_name_prefix="warm") as pool:
            for item in items:
                if self.stop_reason:
                    break
                if limits.minutes_per_run and time.monotonic() - started > limits.minutes_per_run * 60:
                    self._stop(f"the time limit of {limits.minutes_per_run:g} minutes was reached")
                    break
                self.stats["planned"] += 1
                if reason := self.state.skip_reason(item.key, limits.recheck_days):
                    self.stats["known cached" if reason == "cached" else "failed earlier, not yet due for another try"] += 1
                    continue
                slots.acquire()
                pool.submit(self._guarded, item).add_done_callback(lambda _: slots.release())
                if time.monotonic() - last_note > 30:
                    last_note = time.monotonic()
                    log.info("progress: %d files warmed (%s), %d already cached, %d failed",
                             self.stats["warmed"], human(self.warmed_bytes),
                             self.stats["known cached"] + self.stats["found cached"], self.stats["failed"])
        if self.fatal:
            raise self.fatal

    def _stop(self, reason: str) -> None:
        with self._lock:
            self.stop_reason = self.stop_reason or reason

    def _bump(self, what: str) -> None:
        with self._lock:
            self.stats[what] += 1

    def _guarded(self, item: Item) -> None:
        try:
            self._one(item)
        except Fatal as e:
            self.fatal = self.fatal or e
            self._stop(str(e))
        except requests.RequestException as e:
            self._failed(item, f"{type(e).__name__} while talking to Artifactory")
        except Exception as e:  # one odd file must not end the run
            log.exception("unexpected error on %s", item.filename)
            self._failed(item, f"internal error: {e!r}")

    def _one(self, item: Item) -> None:
        if self.stop_reason:
            return self._bump("left for a later run")
        if cached := self.art.lookup(item.key):
            return self._succeeded(item, cached, by_tool=False)
        if not self._reserve(item):
            return
        cached, attempt = None, Attempt(0, error="not attempted")
        try:
            cached, attempt = self._warm(item)
        finally:
            with self._lock:
                self._reserved -= item.size
                if cached:
                    self.warmed_bytes += cached.size
                    self.transferred += attempt.received
        if cached:
            self._succeeded(item, cached, by_tool=True)
        elif attempt.status == 403:
            self._failed(item, "refused by Artifactory (HTTP 403): a security or curation policy, or a missing permission")
        elif attempt.ok:
            self._failed(item, "request accepted, but the file never appeared in the cache")
        else:
            self._failed(item, f"HTTP {attempt.status}" if attempt.status else attempt.error)

    def _reserve(self, item: Item) -> bool:
        """Claim room in this run's allowance; False means the file is not attempted."""
        limits = self.cfg.limits
        with self._lock:
            if limits.max_file_gib and item.size > limits.max_file_gib * GIB:
                self.stats["skipped, larger than max_file_gib"] += 1
                return False
            used = self.warmed_bytes + self._reserved
            # A file bigger than the whole allowance is still taken when the run
            # has used nothing yet; otherwise it would hold up every later run.
            if not self.stop_reason and used and used + item.size > limits.gib_per_run * GIB:
                self.stop_reason = f"the size limit of {limits.gib_per_run:g} GiB per run was reached"
            elif not self.stop_reason and self._attempted >= limits.files_per_run:
                self.stop_reason = f"the limit of {limits.files_per_run} files per run was reached"
            if self.stop_reason:
                self.stats["left for a later run"] += 1
                return False
            self._reserved += item.size
            self._attempted += 1
            return True

    def _warm(self, item: Item) -> tuple[Cached | None, Attempt]:
        if not self._method:
            with self._method_lock:  # the first uncached file decides; the others wait for it
                if not self._method:
                    trials = find_method(self.art, item)
                    for t in trials:
                        log.info("testing on %s: %s %s", item.filename, LABELS[t.method], t.verdict)
                    if trials[-1].works_as:
                        self._method = trials[-1].works_as
                        self.state.set_fact("method", self._method)
                        log.info("using method %r from now on (remembered in the state file)", self._method)
                    return trials[-1].cached, trials[-1].attempt
        attempt = self.art.trigger(self._method, item.key, item.url)
        if attempt.ok:
            wait = self.cfg.artifactory.warm_timeout_seconds if self._method == "head" else 30
        else:
            wait = 0  # one look: a connection cut by a proxy does not mean Artifactory gave up
        return self.art.wait_cached(item.key, wait), attempt

    def _succeeded(self, item: Item, cached: Cached, by_tool: bool) -> None:
        if item.sha256 and cached.sha256 and item.sha256 != cached.sha256:
            return self._failed(item, f"checksum mismatch: the index says sha256 {item.sha256[:16]}…, "
                                      f"Artifactory holds {cached.sha256[:16]}…")
        self.state.record_cached(item, cached.path, cached.size, cached.sha256, by_tool)
        with self._lock:
            self._streak = 0
            self.stats["warmed" if by_tool else "found cached"] += 1
        if by_tool:
            log.debug("cached %s (%s)", item.filename, human(cached.size))

    def _failed(self, item: Item, error: str) -> None:
        self.state.record_failed(item, error)
        with self._lock:
            self.stats["failed"] += 1
            self._streak += 1
            shown = self.stats["failed"] <= 20
            if self._streak >= ABORT_AFTER and not self.stop_reason:
                self.stop_reason = f"{ABORT_AFTER} files in a row failed, the last one with: {error}"
        log.log(logging.WARNING if shown else logging.DEBUG, "failed %s: %s", item.filename, error)
