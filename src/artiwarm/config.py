"""Configuration file loading and validation."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from .targets import Target, TargetError

GIB = 1024**3
METHODS = ("auto", "sync", "head", "stream")


class ConfigError(Exception):
    pass


@dataclass
class ArtifactoryConfig:
    url: str
    repo: str
    cache_repo: str = ""
    method: str = "auto"
    token_env: str = "ARTIFACTORY_TOKEN"
    username_env: str = "ARTIFACTORY_USER"
    password_env: str = "ARTIFACTORY_PASSWORD"
    ca_bundle: str = ""
    warm_timeout_seconds: int = 1800

    def __post_init__(self) -> None:
        self.url = self.url.rstrip("/")
        self.cache_repo = self.cache_repo or f"{self.repo}-cache"
        if self.method not in METHODS:
            raise ConfigError(f"artifactory.method must be one of {', '.join(METHODS)}")
        if not self.url.startswith(("https://", "http://")):
            raise ConfigError("artifactory.url must start with https:// or http://")

    def credentials(self) -> tuple[str | None, tuple[str, str] | None]:
        """(bearer token, basic auth); both None means anonymous."""
        if token := os.environ.get(self.token_env):
            return token, None
        user, password = os.environ.get(self.username_env), os.environ.get(self.password_env)
        return None, ((user, password) if user and password else None)


@dataclass
class PypiConfig:
    fallback: bool = True
    url: str = "https://pypi.org/simple"
    files_url: str = "https://files.pythonhosted.org/packages"


@dataclass
class LimitsConfig:
    gib_per_run: float = 50.0
    files_per_run: int = 5000
    minutes_per_run: float = 0  # 0: no limit
    max_file_gib: float = 0  # 0: no limit
    downloads: int = 4
    lookups: int = 12
    recheck_days: float = 14


@dataclass
class Tier:
    name: str
    targets: list[Target]
    seeds: list[Requirement]
    latest: int = 2
    sdist: str = "fallback"
    dependencies: bool = True


@dataclass
class Config:
    artifactory: ArtifactoryConfig
    tiers: list[Tier]
    pypi: PypiConfig = field(default_factory=PypiConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    exclude: frozenset[str] = frozenset()
    state: Path = Path("artiwarm.sqlite3")
    warnings: list[str] = field(default_factory=list)


_KINDS = {"str": (str, "text"), "int": (int, "a whole number"), "float": ((int, float), "a number"),
          "bool": (bool, "true or false")}


def _section(cls, data: dict, name: str):
    raw = data.pop(name, {})
    if not isinstance(raw, dict):
        raise ConfigError(f"[{name}] must be a table")
    fields = cls.__dataclass_fields__
    if unknown := set(raw) - set(fields):
        raise ConfigError(f"unknown setting in [{name}]: {', '.join(sorted(unknown))}")
    for key, value in raw.items():
        kind, words = _KINDS[fields[key].type]
        if isinstance(value, bool) != (kind is bool) or not isinstance(value, kind):
            raise ConfigError(f"[{name}] {key} must be {words}")
    try:
        return cls(**raw)
    except TypeError:
        raise ConfigError(f"[{name}] needs both url and repo") from None


def _take(raw: dict, key: str, kind, default, where: str):
    """Pop a tier setting and check its type."""
    value = raw.pop(key, default)
    if kind is list:
        ok = isinstance(value, list) and all(isinstance(x, str) for x in value)
        words = "a list of strings"
    else:
        ok = isinstance(value, kind) and isinstance(value, bool) == (kind is bool)
        words = _KINDS[kind.__name__][1]
    if not ok:
        raise ConfigError(f"{where}: {key} must be {words}")
    return value


def read_requirements(path: Path, warnings: list[str]) -> list[Requirement]:
    """Read requirements.txt style files, including pip-compile and uv output."""
    out = []
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    for line in text.splitlines():
        line = line.split(" #")[0].split(" --hash")[0].strip()
        if not line or line.startswith("#"):
            continue
        try:
            req = Requirement(line)
        except InvalidRequirement:
            warnings.append(f"{path.name}: skipped line that is not a plain requirement: {line[:80]}")
            continue
        if req.url:
            warnings.append(f"{path.name}: skipped direct URL requirement: {req.name}")
            continue
        out.append(req)
    return out


def _load_top(source: str, base: Path) -> list[str]:
    path = Path(__file__).parent / "data" / "top-pypi.txt" if source == "bundled" else base / source
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("{"):  # the JSON that top-pypi-packages publishes
        import json

        return [row["project"] for row in json.loads(text)["rows"]]
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def load(path: Path) -> Config:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    base = path.resolve().parent
    warnings: list[str] = []

    if "artifactory" not in data:
        raise ConfigError("the [artifactory] section is missing")
    artifactory = _section(ArtifactoryConfig, data, "artifactory")
    pypi = _section(PypiConfig, data, "pypi")
    pypi.url, pypi.files_url = pypi.url.rstrip("/"), pypi.files_url.rstrip("/")
    limits = _section(LimitsConfig, data, "limits")
    if limits.downloads < 1 or limits.lookups < 1:
        raise ConfigError("limits.downloads and limits.lookups must be at least 1")

    exclude = frozenset(canonicalize_name(n) for n in _take(data, "exclude", list, [], "top level"))
    state = base / _take(data, "state", str, "artiwarm.sqlite3", "top level")
    top_source = _take(data, "top_packages", str, "bundled", "top level")
    raw_tiers = data.pop("tier", [])
    if data:
        raise ConfigError(f"unknown top-level setting: {', '.join(sorted(data))}")
    if not raw_tiers:
        raise ConfigError("add at least one [[tier]]")

    if not isinstance(raw_tiers, list) or not all(isinstance(t, dict) for t in raw_tiers):
        raise ConfigError("tiers are written as [[tier]] tables")
    top: list[str] | None = None
    tiers = []
    for i, raw in enumerate(raw_tiers, 1):
        name = _take(raw, "name", str, f"tier{i}", f"tier {i}")
        where = f"tier {name!r}"
        pythons = _take(raw, "pythons", list, [], where)
        platforms = _take(raw, "platforms", list, [], where)
        if not pythons or not platforms:
            raise ConfigError(f"{where} needs pythons and platforms")
        try:
            targets = [Target(python, platform) for platform in platforms for python in pythons]
            seeds = [Requirement(p) for p in _take(raw, "projects", list, [], where)]
        except (TargetError, InvalidRequirement) as e:
            raise ConfigError(f"{where}: {e}") from None
        for req_file in _take(raw, "requirements", list, [], where):
            try:
                seeds += read_requirements(base / req_file, warnings)
            except OSError as e:
                raise ConfigError(f"{where}: cannot read {req_file}: {e.strerror}") from None
        if n := _take(raw, "top", int, 0, where):
            if top is None:
                try:
                    top = _load_top(top_source, base)
                except (OSError, ValueError, KeyError, TypeError) as e:
                    raise ConfigError(f"cannot read top_packages {top_source!r}: {e}") from None
            if n > len(top):
                warnings.append(f"{where}: top = {n}, but the popularity list has only {len(top)} names")
            seeds += [Requirement(p) for p in top[:n]]
        tier = Tier(
            name=name, targets=targets, seeds=seeds,
            latest=_take(raw, "latest", int, 2, where),
            sdist=_take(raw, "sdist", str, "fallback", where),
            dependencies=_take(raw, "dependencies", bool, True, where),
        )
        if raw:
            raise ConfigError(f"{where}: unknown setting {', '.join(sorted(raw))}")
        if tier.sdist not in ("never", "fallback", "always"):
            raise ConfigError(f"{where}: sdist must be never, fallback or always")
        if not seeds:
            raise ConfigError(f"{where} selects nothing; set top, projects or requirements")
        if tier.latest < 1:
            raise ConfigError(f"{where}: latest must be at least 1")
        tiers.append(tier)
    if len({t.name for t in tiers}) != len(tiers):
        raise ConfigError("two tiers have the same name")
    return Config(artifactory, tiers, pypi, limits, exclude, state, warnings)
