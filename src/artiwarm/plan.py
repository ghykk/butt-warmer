"""Decide which files a tier needs, most important first."""

from __future__ import annotations

import logging
import threading
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.parser import BytesParser
from itertools import islice
from typing import Iterator
from urllib.parse import quote

import requests
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from .artifactory import Artifactory, Http
from .config import Config, Tier
from .index import ACCEPT, DistFile, Releases, parse
from .state import State
from .targets import Target

log = logging.getLogger("artiwarm")


@dataclass(frozen=True, slots=True)
class Item:
    key: str
    url: str
    project: str
    version: str
    filename: str
    size: int
    sha256: str
    tier: str


@dataclass(frozen=True, slots=True)
class Pick:
    version: Version
    files: tuple[DistFile, ...]


class _IndexCache:
    """Recently used indexes, limited by how many files they list in total."""

    def __init__(self, max_files: int) -> None:
        self._d: OrderedDict[str, Releases] = OrderedDict()
        self._max, self._held, self._lock = max_files, 0, threading.Lock()

    def get(self, project: str) -> Releases | None:
        with self._lock:
            if project in self._d:
                self._d.move_to_end(project)
                return self._d[project]
        return None

    def put(self, project: str, releases: Releases) -> None:
        with self._lock:
            if project in self._d:
                self._held -= self._d.pop(project).count + 1
            self._d[project] = releases
            self._held += releases.count + 1
            while self._held > self._max and len(self._d) > 1:
                self._held -= self._d.popitem(last=False)[1].count + 1


def select(releases: Releases, req: Requirement, target: Target, latest: int, sdist: str) -> list[Pick]:
    """The newest `latest` releases allowed by `req` that install on `target`.

    Follows pip: pre-releases only when the requirement names one or nothing
    else is installable, and yanked files only when pinned with ==.
    """
    spec = req.specifier
    pinned = any(s.operator in ("==", "===") and "*" not in s.version for s in spec)
    if spec.prereleases:
        passes = [lambda v: True]
    else:
        passes = [lambda v: not v.is_prerelease, lambda v: v.is_prerelease]
    picks: list[Pick] = []
    for wanted in passes:
        for version in releases.versions:  # newest first, so this usually ends early
            if not wanted(version) or not spec.contains(version, prereleases=True):
                continue
            files = [f for f in releases.files[version]
                     if (pinned or not f.yanked) and target.python_ok(f.requires_python)]
            ranked = [(rank, f.filename, f) for f in files
                      if f.is_wheel and (rank := target.wheel_rank(f.tags)) is not None]
            sdists = [f for f in files if not f.is_wheel]
            chosen = [min(ranked)[2]] if ranked else []
            if sdists and (sdist == "always" or (sdist == "fallback" and not ranked)):
                chosen.append(max(sdists, key=lambda f: f.filename.endswith(".tar.gz")))
            if chosen:
                picks.append(Pick(version, tuple(chosen)))
                if len(picks) >= latest:
                    return picks
        if picks:
            break
    return picks


class Planner:
    def __init__(self, cfg: Config, art: Artifactory, state: State) -> None:
        self.cfg, self.art, self.state = cfg, art, state
        self.pypi = Http() if cfg.pypi.fallback else None
        self.stats: Counter = Counter()
        self._indexes = _IndexCache(100_000)
        self._lock = threading.Lock()
        self._pypi_failures = 0

    # -- index ----------------------------------------------------------------
    def releases(self, project: str) -> Releases | None:
        """Parsed index of a project; None when it cannot be had or lists nothing."""
        if (hit := self._indexes.get(project)) is None:
            hit = self._fetch_index(project) or Releases({}, [])  # failures are remembered too
            self._indexes.put(project, hit)
        return hit or None

    def _fetch_index(self, project: str):
        try:
            r = self.art.get_index(project)
            if r.status_code == 200:
                return parse(r.content, r.headers.get("Content-Type", ""), r.url)
            problem = f"Artifactory answered {r.status_code}"
            if r.status_code == 404 or not self.pypi:
                self._count("index unavailable", f"{project}: {problem}")
                return None
        except requests.RequestException as e:
            problem = type(e).__name__
            if not self.pypi:
                self._count("index unavailable", f"{project}: {problem}")
                return None
        # Artifactory is having trouble with this index; PyPI lists the same files.
        try:
            r = self.pypi.request("GET", f"{self.cfg.pypi.url}/{project}/", headers={"Accept": ACCEPT}, retries=1)
            if r.status_code == 200:
                self._count("index read from PyPI instead of Artifactory", f"{project}: {problem}")
                return parse(r.content, r.headers.get("Content-Type", ""), r.url)
        except requests.RequestException:
            pass
        self._count("index unavailable", f"{project}: {problem}, and PyPI did not help")
        return None

    # -- dependency metadata ----------------------------------------------------
    def requires(self, project: str, pick: Pick) -> list[Requirement]:
        version = str(pick.version)
        raw = self.state.requires(project, version)
        if raw is None:
            wheel = next((f for f in pick.files if f.is_wheel), None)
            raw = self._fetch_requires(wheel) if wheel else None
            if raw is None:
                self._count("releases whose dependencies could not be read", f"{project} {version}", logging.DEBUG)
                return []
            self.state.set_requires(project, version, raw)
        out = []
        for line in raw:
            try:
                out.append(Requirement(line))
            except InvalidRequirement:
                pass
        return out

    def _fetch_requires(self, wheel: DistFile) -> list[str] | None:
        """Read Requires-Dist from the wheel's separate metadata file (PEP 658)."""
        sources = []
        if wheel.has_metadata:
            sources.append((self.art.http, wheel.url + ".metadata"))
        if self.pypi and self._pypi_failures < 3:
            sources.append((self.pypi, f"{self.cfg.pypi.files_url}/{quote(wheel.key)}.metadata"))
        for http, url in sources:
            try:
                r = http.request("GET", url, retries=1)
            except requests.RequestException:
                if http is self.pypi:
                    with self._lock:
                        self._pypi_failures += 1
                        gave_up = self._pypi_failures == 3
                    if gave_up:
                        log.warning("PyPI is not reachable from here, so for the rest of this run dependencies "
                                    "are only followed where Artifactory serves wheel metadata.")
                continue
            if http is self.pypi:
                self._pypi_failures = 0
            if r.status_code == 200:
                return BytesParser().parsebytes(r.content, headersonly=True).get_all("Requires-Dist") or []
        return None

    # -- planning -----------------------------------------------------------------
    def plan(self, tier: Tier) -> Iterator[Item]:
        """Yield the tier's files: each seed in order, followed by its dependencies."""
        seen_files: set[str] = set()
        seen_reqs: set[tuple] = set()
        seeds = iter(tier.seeds)
        with ThreadPoolExecutor(self.cfg.limits.lookups, thread_name_prefix="plan") as pool:
            while chunk := list(islice(seeds, 2 * self.cfg.limits.lookups)):
                # Network reads for a chunk happen in parallel; the ordering work
                # below then finds almost everything already in memory.
                list(pool.map(lambda r: self._prefetch(tier, r), chunk))
                for seed in chunk:
                    yield from self._expand(tier, seed, seen_files, seen_reqs)

    def _prefetch(self, tier: Tier, req: Requirement) -> None:
        project = canonicalize_name(req.name)
        if project in self.cfg.exclude or not (releases := self.releases(project)):
            return
        if not tier.dependencies:
            return
        extras, wanted = frozenset(req.extras), set()
        for target in tier.targets:
            for pick in select(releases, req, target, tier.latest, tier.sdist):
                for dep in self.requires(project, pick):
                    if target.marker_ok(dep.marker, extras):
                        wanted.add(canonicalize_name(dep.name))
        for dep_project in wanted - self.cfg.exclude:
            self.releases(dep_project)  # direct dependencies are needed next; have them ready

    def _expand(self, tier: Tier, seed: Requirement, seen_files: set, seen_reqs: set) -> Iterator[Item]:
        queue = deque((seed, target, tier.latest) for target in tier.targets if target.marker_ok(seed.marker, frozenset()))
        while queue:
            req, target, latest = queue.popleft()
            project = canonicalize_name(req.name)
            extras = frozenset(req.extras)
            mark = (project, str(req.specifier), extras, target, latest)
            if mark in seen_reqs or project in self.cfg.exclude:
                continue
            seen_reqs.add(mark)
            if not (releases := self.releases(project)):
                continue
            picks = select(releases, req, target, latest, tier.sdist)
            if not picks:
                self._count("requirements with no installable file", f"{req} on {target}", level=logging.DEBUG)
            for pick in picks:
                for f in pick.files:
                    if f.key not in seen_files:
                        seen_files.add(f.key)
                        yield Item(f.key, self._download_url(f), project, str(pick.version),
                                   f.filename, f.size, f.sha256, tier.name)
                if tier.dependencies:
                    for dep in self.requires(project, pick):
                        if target.marker_ok(dep.marker, extras):
                            queue.append((dep, target, 1))

    def _download_url(self, f: DistFile) -> str:
        return f.url if f.url.startswith(self.art.cfg.url) else self.art.file_url(f.key)

    def _count(self, what: str, detail: str, level: int = logging.WARNING) -> None:
        with self._lock:
            self.stats[what] += 1
            first = self.stats[what] <= 5
        log.log(level if first else logging.DEBUG, "%s: %s", what, detail)
