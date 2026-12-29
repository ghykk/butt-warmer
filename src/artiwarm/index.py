"""Simple Repository API parsing (PEP 503 HTML and PEP 691 JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from html.parser import HTMLParser
from urllib.parse import unquote, urldefrag, urljoin, urlsplit

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import InvalidWheelFilename, parse_wheel_filename
from packaging.version import InvalidVersion, Version

ACCEPT = "application/vnd.pypi.simple.v1+json, application/vnd.pypi.simple.v1+html;q=0.5, text/html;q=0.1"


@dataclass(slots=True)
class DistFile:
    """One wheel or sdist. Kept small: popular projects list thousands of them."""

    filename: str
    url: str
    version: Version
    requires_python: SpecifierSet | None = None
    sha256: str = ""
    size: int = 0  # 0: the index does not say
    yanked: bool = False
    has_metadata: bool = False

    @property
    def is_wheel(self) -> bool:
        return self.filename.endswith(".whl")

    @property
    def tags(self) -> frozenset:
        return wheel_tags(self.filename)

    @property
    def key(self) -> str:
        return file_key(self.url)


@dataclass(slots=True)
class Releases:
    files: dict[Version, list[DistFile]]
    versions: list[Version]  # newest first
    count: int = 0

    def __bool__(self) -> bool:
        return bool(self.files)


@lru_cache(maxsize=50_000)
def wheel_tags(filename: str) -> frozenset:
    """The tags a wheel declares; empty for a name that is not a valid wheel name."""
    try:
        return parse_wheel_filename(filename)[3]
    except (InvalidWheelFilename, InvalidVersion):
        return frozenset()


@lru_cache(maxsize=4096)
def _requires_python(text: str) -> SpecifierSet | None:
    try:
        return SpecifierSet(text)
    except InvalidSpecifier:
        return None  # pip ignores these as well


def file_key(url: str) -> str:
    """Identify a file the same way whichever index or URL layout it came from.

    files.pythonhosted.org uses /packages/ab/cd/<hash>/<file>; Artifactory puts
    one more packages/ in front. The part after those is the same everywhere.
    """
    path = unquote(urlsplit(url).path)
    head, sep, tail = path.rpartition("/packages/")
    return tail if sep else path.lstrip("/")


def _version_text(filename: str) -> str | None:
    if filename.endswith(".whl"):
        parts = filename.split("-")
        return parts[1] if len(parts) in (5, 6) else None
    for ext in (".tar.gz", ".zip"):
        if filename.endswith(ext):
            return filename[: -len(ext)].rpartition("-")[2] or None
    return None  # eggs, installers and other retired formats


def parse(body: bytes, content_type: str, base_url: str) -> Releases:
    if "json" in content_type.lower():
        rows = _json_rows(json.loads(body), base_url)
    else:
        rows = _html_rows(body.decode("utf-8", "replace"), base_url)
    versions: dict[str, Version | None] = {}
    files: dict[Version, list[DistFile]] = {}
    count = 0
    for filename, url, requires_python, rest in rows:
        text = _version_text(filename)
        if text is None:
            continue
        if text not in versions:
            try:
                versions[text] = Version(text)
            except InvalidVersion:
                versions[text] = None
        if (version := versions[text]) is None:
            continue
        spec = _requires_python(requires_python) if requires_python else None
        files.setdefault(version, []).append(DistFile(filename, url, version, spec, **rest))
        count += 1
    return Releases(files, sorted(files, reverse=True), count)


class _Resolver:
    """urljoin for thousands of links that differ only in their last part."""

    def __init__(self, base_url: str) -> None:
        self._base, self._prefixes = base_url, {}

    def __call__(self, href: str) -> str:
        if href.startswith(("https://", "http://")):
            return href
        # "../../packages/ab/cd/file.whl" -> resolve "../../" once, then append.
        cut = 0
        while href.startswith(("../", "./"), cut):
            cut = href.index("/", cut) + 1
        rest = href[cut:]
        if not rest or rest.startswith((".", "/", "?", "#")) or "/." in rest or ":" in rest.split("/", 1)[0]:
            return urljoin(self._base, href)  # anything unusual takes the general route
        prefix = href[:cut]
        if prefix not in self._prefixes:
            self._prefixes[prefix] = urljoin(self._base, prefix or "./")
        return self._prefixes[prefix] + rest


def _json_rows(data: dict, base_url: str):
    resolve = _Resolver(base_url)
    for f in data.get("files", []):
        yield f["filename"], resolve(f["url"]), f.get("requires-python"), {
            "sha256": f.get("hashes", {}).get("sha256", ""),
            "size": f.get("size") or 0,
            "yanked": bool(f.get("yanked")),
            "has_metadata": bool(f.get("core-metadata") or f.get("data-dist-info-metadata")),
        }


class _Anchors(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict] = []
        self.base: str | None = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "base" and a.get("href"):
            self.base = a["href"]
        elif tag == "a" and a.get("href"):
            self.rows.append(a)


def _html_rows(text: str, base_url: str):
    parser = _Anchors()
    parser.feed(text)
    resolve = _Resolver(urljoin(base_url, parser.base) if parser.base else base_url)
    for a in parser.rows:
        url, fragment = urldefrag(resolve(a["href"]))
        metadata = a.get("data-core-metadata") or a.get("data-dist-info-metadata") or ""
        yield unquote(urlsplit(url).path.rsplit("/", 1)[-1]), url, a.get("data-requires-python"), {
            "sha256": fragment[7:] if fragment.startswith("sha256=") else "",
            "yanked": "data-yanked" in a,
            "has_metadata": metadata not in ("", "false"),
        }
