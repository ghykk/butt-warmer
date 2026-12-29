"""HTTP access to Artifactory and, optionally, to PyPI."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from urllib.parse import quote

import requests

from . import __version__
from .config import ArtifactoryConfig
from .index import ACCEPT

log = logging.getLogger("artiwarm")

RETRY_STATUS = {429, 500, 502, 503, 504}
# Where a PyPI file can sit inside the repository, most likely first. JFrog does
# not document this, so the tool finds out which one applies and remembers it.
LAYOUTS = ("packages/", "", "packages/packages/")


class Fatal(Exception):
    """Continuing the run would only repeat the same failure."""


@dataclass
class Cached:
    path: str
    size: int
    sha256: str


@dataclass
class Attempt:
    status: int  # 0: no response
    received: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


class Http:
    """One requests session per thread, with retries for transient failures."""

    def __init__(self, token=None, basic=None, ca_bundle="", retries=4) -> None:
        self._local = threading.local()
        self._token, self._basic, self._ca, self._retries = token, basic, ca_bundle, retries

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = requests.Session()
            s.headers["User-Agent"] = f"artiwarm/{__version__}"
            if self._token:
                s.headers["Authorization"] = f"Bearer {self._token}"
            elif self._basic:
                s.auth = self._basic
        return s

    def request(self, method: str, url: str, *, retries: int | None = None, **kw) -> requests.Response:
        kw.setdefault("timeout", (10, 60))
        if self._ca:
            kw.setdefault("verify", self._ca)  # the config wins over REQUESTS_CA_BUNDLE
        retries = self._retries if retries is None else retries
        for attempt in range(retries + 1):
            wait = min(60.0, 2.0**attempt)
            try:
                r = self._session().request(method, url, **kw)
                if r.status_code not in RETRY_STATUS or attempt == retries:
                    return r
                if (after := r.headers.get("Retry-After", "")).isdigit():
                    wait = min(300.0, float(after))
                r.close()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == retries:
                    raise
            time.sleep(wait)
        raise AssertionError("unreachable")


class Artifactory:
    def __init__(self, cfg: ArtifactoryConfig, http: Http | None = None) -> None:
        self.cfg = cfg
        if http is None:
            token, basic = cfg.credentials()
            http = Http(token, basic, cfg.ca_bundle)
        self.http = http
        self.layout: str | None = None

    # -- index ------------------------------------------------------------
    def index_url(self, project: str) -> str:
        return f"{self.cfg.url}/api/pypi/{self.cfg.repo}/simple/{project}/"

    def file_url(self, key: str) -> str:
        return f"{self.cfg.url}/api/pypi/{self.cfg.repo}/packages/packages/{quote(key)}"

    def get_index(self, project: str) -> requests.Response:
        r = self.http.request("GET", self.index_url(project), headers={"Accept": ACCEPT})
        self._check_auth(r, f"the index of {self.cfg.repo}")
        return r

    # -- cache inspection --------------------------------------------------
    def lookup(self, key: str) -> Cached | None:
        """Return what the cache holds for a file, or None when it is not cached."""
        for layout in (self.layout,) if self.layout is not None else LAYOUTS:
            path = layout + key
            url = f"{self.cfg.url}/api/storage/{self.cfg.cache_repo}/{quote(path)}"
            r = self.http.request("GET", url)
            self._check_auth(r, f"the storage API for {self.cfg.cache_repo}")
            if r.status_code == 200:
                self.layout = layout
                info = r.json()
                return Cached(path, int(info.get("size", 0)), info.get("checksums", {}).get("sha256", ""))
            if r.status_code != 404:
                raise requests.HTTPError(f"storage API answered {r.status_code}", response=r)
        return None

    def wait_cached(self, key: str, seconds: float) -> Cached | None:
        deadline, delay = time.monotonic() + seconds, 0.25
        while True:
            if found := self.lookup(key):
                return found
            if time.monotonic() + delay > deadline:
                return None
            time.sleep(delay)
            delay = min(delay * 2, 15)

    # -- the three ways to make Artifactory fetch a file -------------------
    def trigger(self, method: str, key: str, url: str) -> Attempt:
        """Ask for one file. Says what the server answered, not whether it is cached."""
        timeout = (10, self.cfg.warm_timeout_seconds)
        try:
            if method == "sync":
                return self._sync(key, timeout)
            verb = "HEAD" if method == "head" else "GET"
            with self.http.request(verb, url, stream=True, allow_redirects=True, timeout=timeout,
                                   retries=1, headers={"Accept-Encoding": "identity"}) as r:
                return self._drain(r)
        except requests.RequestException as e:
            return Attempt(0, 0, type(e).__name__)

    def _sync(self, key: str, timeout) -> Attempt:
        # "Artifact Sync Download": Artifactory fetches the file and sends back
        # progress marks instead of the content. One mark per MiB keeps the
        # connection busy, so a reverse proxy does not cut a long download off
        # as idle, which content=none would risk.
        params = {"content": "progress", "mark": str(1 << 20)}
        attempt = Attempt(0)
        for layout in (self.layout,) if self.layout is not None else LAYOUTS:
            url = f"{self.cfg.url}/api/download/{self.cfg.repo}/{quote(layout + key)}"
            with self.http.request("GET", url, params=params, stream=True, timeout=timeout, retries=1) as r:
                attempt = self._drain(r)
            if attempt.status not in (400, 404):
                break
        return attempt

    @staticmethod
    def _drain(r: requests.Response) -> Attempt:
        received = sum(len(chunk) for chunk in r.iter_content(1 << 20)) if r.ok else 0
        return Attempt(r.status_code, received, "" if r.ok else r.reason or "")

    def _check_auth(self, r: requests.Response, what: str) -> None:
        if r.status_code == 401:
            raise Fatal(f"Artifactory rejected the credentials for {what} (401)")
        if r.status_code == 403 and "/api/storage/" in r.url:
            raise Fatal(f"the account may not read {what} (403); it needs Read and Deploy/Cache on {self.cfg.repo}")
