# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""The configuration file: what to cache, where, and how fast."""

import codecs
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import httpx
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import NormalizedName, canonicalize_name
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from artiwarm.targets import Target, TargetError

MIB: Final = 1024**2
GIB: Final = 1024**3
TOP_PACKAGES_URL: Final = (
    "https://hugovk.dev/top-pypi-packages/top-pypi-packages.min.json"
)
_SCHEMES: Final = ("https://", "http://")
_PORTS: Final = range(1, 2**16)
_DOTS: Final = frozenset({".", ".."})
_LOGIN_IN_THE_FILE: Final = (
    "must not hold a login; give that in the environment, as ARTIFACTORY_TOKEN "
    "or as ARTIFACTORY_USER with ARTIFACTORY_PASSWORD"
)


class ConfigError(Exception):
    """The configuration file is missing, unreadable or wrong."""


class Method(StrEnum):
    """Ways to make Artifactory fetch a file, cheapest for the client first."""

    HEAD = "head"
    SYNC = "sync"
    RANGE = "range"
    ABORT = "abort"
    STREAM = "stream"


class SdistPolicy(StrEnum):
    """When a source distribution is cached next to, or instead of, a wheel."""

    NEVER = "never"
    FALLBACK = "fallback"
    ALWAYS = "always"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArtifactoryConfig(_Section):
    """The ``[artifactory]`` table."""

    url: str
    repo: str = Field(min_length=1)
    cache_repo: str = Field(min_length=1)
    method: Method | None = None
    ca_bundle: Path | None = None
    warm_timeout_seconds: PositiveFloat = 1800

    @model_validator(mode="before")
    @classmethod
    def _default_cache_repo(cls, data: object) -> object:
        if isinstance(data, dict) and isinstance(repo := data.get("repo"), str):
            return {"cache_repo": f"{repo}-cache", **data}
        return data

    @field_validator("method", mode="before")
    @classmethod
    def _method_or_auto(cls, value: object) -> object:
        if value == "auto":
            return None
        if value not in list(Method):
            msg = f"must be auto, {', '.join(Method)}"
            raise ValueError(msg)
        return value

    @field_validator("repo", "cache_repo")
    @classmethod
    def _one_part_of_a_path(cls, value: str) -> str:
        if value in _DOTS or set(value) & set("/?#") or not value.isprintable():
            msg = "must be the name of a repository and nothing else"
            raise ValueError(msg)
        return value

    @field_validator("url")
    @classmethod
    def _address_without_login(cls, value: str) -> str:
        # Messages print this address, and a login in it would be printed too.
        if _url(value).userinfo:
            raise ValueError(_LOGIN_IN_THE_FILE)
        return _base_url(value)


class PypiConfig(_Section):
    """The ``[pypi]`` table: direct access to PyPI for package metadata."""

    fallback: bool = True
    url: str = "https://pypi.org/simple"
    files_url: str = "https://files.pythonhosted.org/packages"

    @field_validator("url", "files_url")
    @classmethod
    def _address(cls, value: str) -> str:
        return _base_url(value)


class LimitsConfig(_Section):
    """The ``[limits]`` table: how much one run may do.

    For the first four, 0 is no limit.
    """

    gib_per_run: NonNegativeFloat = 50
    files_per_run: NonNegativeInt = 5000
    minutes_per_run: NonNegativeFloat = 0
    max_file_gib: NonNegativeFloat = 0
    downloads: PositiveInt = 4
    lookups: PositiveInt = 12
    recheck_days: NonNegativeFloat = 14


class TierTable(_Section):
    """One ``[[tier]]`` table, as written."""

    name: str = Field(min_length=1)
    pythons: list[str] = Field(min_length=1)
    platforms: list[str] = Field(min_length=1)
    top: NonNegativeInt = 0
    projects: list[str] = []
    requirements: list[Path] = []
    latest: PositiveInt = 1
    sdist: SdistPolicy = SdistPolicy.FALLBACK


class Document(_Section):
    """The configuration file, as written."""

    artifactory: ArtifactoryConfig
    pypi: PypiConfig = PypiConfig()
    limits: LimitsConfig = LimitsConfig()
    exclude: list[str] = []
    state: Path = Path("artiwarm.sqlite3")
    top_packages: str = TOP_PACKAGES_URL
    tier: list[TierTable] = Field(min_length=1)

    @field_validator("top_packages")
    @classmethod
    def _address_or_file(cls, value: str) -> str:
        if _is_url(value):
            _url(value)
        return value

    @property
    def wants_top_packages(self) -> bool:
        """Whether any tier selects projects by popularity."""
        return any(table.top for table in self.tier)


class _TopPackages(BaseModel):
    """The JSON that the top-pypi-packages project publishes."""

    class Row(BaseModel):
        project: str

    rows: list[Row]


@dataclass(frozen=True, slots=True)
class RequirementSet:
    """The requirements of one file, to be installed together."""

    name: str
    requirements: tuple[Requirement, ...]


@dataclass(frozen=True, slots=True)
class Tier:
    """One step of the expansion: what to cache for which targets."""

    name: str
    targets: tuple[Target, ...]
    seeds: tuple[Requirement, ...]
    requirement_sets: tuple[RequirementSet, ...]
    latest: int
    sdist: SdistPolicy


@dataclass(frozen=True, slots=True)
class Config:
    """The configuration, checked and with every file it refers to read."""

    artifactory: ArtifactoryConfig
    pypi: PypiConfig
    limits: LimitsConfig
    exclude: frozenset[NormalizedName]
    state: Path
    tiers: tuple[Tier, ...]
    warnings: tuple[str, ...]

    def select(self, names: list[str] | None) -> tuple[Tier, ...]:
        """Return the named tiers in configuration order, or all of them.

        Raises:
            ConfigError: A name matches no tier.
        """
        if not names:
            return self.tiers
        known = [tier.name for tier in self.tiers]
        if unknown := sorted(set(names) - set(known)):
            msg = f"no such tier: {', '.join(unknown)} (have: {', '.join(known)})"
            raise ConfigError(msg)
        return tuple(tier for tier in self.tiers if tier.name in names)


@dataclass(frozen=True, slots=True)
class Draft:
    """The configuration file and the files it names, read and checked.

    What may still be missing is the list of most-downloaded projects, which
    has to be downloaded unless ``top_packages`` names a local file.
    """

    document: Document
    base: Path
    requirement_sets: tuple[tuple[RequirementSet, ...], ...]
    top: tuple[str, ...] | None
    warnings: tuple[str, ...]

    @property
    def state(self) -> Path:
        """Where the state file is kept."""
        return self.base / self.document.state

    def complete(self, top: Sequence[str]) -> Config:
        """Turn the draft into the configuration the tool works with.

        Args:
            top: Project names, most downloaded first.

        Raises:
            ConfigError: A tier is wrong.
        """
        warnings = list(self.warnings)
        tiers = tuple(
            _tier(table, sets, top, warnings)
            for table, sets in zip(
                self.document.tier, self.requirement_sets, strict=True
            )
        )
        if len({tier.name for tier in tiers}) != len(tiers):
            msg = "two tiers have the same name"
            raise ConfigError(msg)
        document = self.document
        return Config(
            artifactory=document.artifactory,
            pypi=document.pypi,
            limits=document.limits,
            exclude=frozenset(canonicalize_name(name) for name in document.exclude),
            state=self.state,
            tiers=tiers,
            warnings=tuple(warnings),
        )


def read(path: Path) -> Draft:
    """Read the configuration file and every file it names.

    Raises:
        ConfigError: A file is missing or something in one is wrong.
    """
    try:
        with path.open("rb") as file:
            document = Document.model_validate(tomllib.load(file))
    except FileNotFoundError:
        msg = f"config file not found: {path}"
        raise ConfigError(msg) from None
    except OSError as error:
        msg = f"cannot read {path}: {error.strerror}"
        raise ConfigError(msg) from None
    except UnicodeDecodeError as error:
        msg = f"{path}: not UTF-8 text, which a TOML file has to be ({error})"
        raise ConfigError(msg) from None
    except tomllib.TOMLDecodeError as error:
        msg = f"{path}: {error}"
        raise ConfigError(msg) from None
    except ValidationError as error:
        msg = f"{path}: {_explain(error)}"
        raise ConfigError(msg) from None
    base = path.resolve().parent
    warnings: list[str] = []
    requirement_sets = tuple(
        tuple(
            _requirement_set(base / file, table.name, warnings)
            for file in table.requirements
        )
        for table in document.tier
    )
    top = None
    if document.wants_top_packages and not _is_url(document.top_packages):
        top = _local_top_packages(base / document.top_packages)
    return Draft(document, base, requirement_sets, top, tuple(warnings))


def parse_top_packages(text: str) -> tuple[str, ...]:
    """Read project names, most downloaded first.

    Accepts the JSON that the top-pypi-packages project publishes, or plain
    text with one name per line.

    Raises:
        ValueError: The text is JSON of another shape, or something in it is
            not a project name, as in an error page.
    """
    if text.lstrip().startswith("{"):
        rows = _TopPackages.model_validate_json(text).rows
        names = tuple(row.project for row in rows)
    else:
        lines = (line.strip() for line in text.splitlines())
        names = tuple(line for line in lines if line and not line.startswith("#"))
    for name in names:
        canonicalize_name(name, validate=True)
    return names


def _is_url(text: str) -> bool:
    return text.startswith(_SCHEMES)


def _url(value: str) -> httpx.URL:
    """Read an address as the HTTP client will read it.

    What the client cannot send a request to is refused here: a port that is
    no number or that does not exist, a character that an address cannot
    hold, a name that cannot be a host's, and no name at all. To most of
    these the client answers with an error that is not an ``httpx.HTTPError``.

    Raises:
        ValueError: No request can be sent to it, with what is wrong.
    """
    if not _is_url(value):
        msg = "must start with https:// or http://"
        raise ValueError(msg)
    try:
        url = httpx.URL(value)
        host = url.host  # decodes the name, which a request does as well
    except (httpx.InvalidURL, UnicodeError) as error:
        msg = f"must be a URL ({error})"
        raise ValueError(msg) from None
    if not host:
        msg = "must name a server"
        raise ValueError(msg)
    if url.port is not None and url.port not in _PORTS:
        msg = f"must have a port from 1 to 65535, not {url.port}"
        raise ValueError(msg)
    return url


def _base_url(value: str) -> str:
    """Check an address that paths are added to, and drop its last slash.

    Raises:
        ValueError: No request can be sent to it, or a path cannot follow it.
    """
    _url(value)
    if "?" in value or "#" in value:
        msg = "must end with its path, without a ? or # part"
        raise ValueError(msg)
    # The client resolves these, so it would ask for another path than the one
    # that links on an index page are compared with.
    if not _DOTS.isdisjoint(urlsplit(value).path.split("/")):
        msg = "must not have a . or .. part in its path"
        raise ValueError(msg)
    return value.rstrip("/")


def _read_text(path: Path) -> str:
    """Read a text file that somebody wrote by hand or with a shell.

    That is UTF-8 with or without a mark at the start, or UTF-16 with one,
    which is what Windows PowerShell writes when output is sent to a file.

    Raises:
        OSError: The file cannot be read.
        UnicodeDecodeError: It is not text in one of these encodings.
    """
    with path.open("rb") as file:
        start = file.read(2)
    utf16 = start in {codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE}
    return path.read_text(encoding="utf-16" if utf16 else "utf-8-sig")


def _local_top_packages(path: Path) -> tuple[str, ...]:
    try:
        return parse_top_packages(_read_text(path))
    except (OSError, ValueError) as error:
        msg = f"cannot read top_packages {path}: {error}"
        raise ConfigError(msg) from None


def _explain(error: ValidationError) -> str:
    problems = (
        f"{'.'.join(str(part) for part in problem['loc'])}: {problem['msg']}"
        for problem in error.errors()
    )
    return "; ".join(problems)


def _tier(
    table: TierTable,
    requirement_sets: tuple[RequirementSet, ...],
    top: Sequence[str],
    warnings: list[str],
) -> Tier:
    where = f"tier {table.name!r}"
    try:
        targets = tuple(
            Target(python, platform)
            for platform in table.platforms
            for python in table.pythons
        )
        seeds = [Requirement(project) for project in table.projects]
    except (TargetError, InvalidRequirement) as error:
        msg = f"{where}: {error}"
        raise ConfigError(msg) from None
    if table.top > len(top):
        warnings.append(
            f"{where}: top = {table.top}, but the list has only {len(top)} names"
        )
    seeds += [Requirement(project) for project in top[: table.top]]
    if not seeds and not requirement_sets:
        msg = f"{where} selects nothing; set top, projects or requirements"
        raise ConfigError(msg)
    return Tier(
        name=table.name,
        targets=targets,
        seeds=tuple(seeds),
        requirement_sets=requirement_sets,
        latest=table.latest,
        sdist=table.sdist,
    )


def _requirement_set(path: Path, tier: str, warnings: list[str]) -> RequirementSet:
    """Read a requirements file, including pip-compile and uv output."""
    try:
        text = _read_text(path)
    except OSError as error:
        msg = f"tier {tier!r}: cannot read {path}: {error.strerror}"
        raise ConfigError(msg) from None
    except UnicodeDecodeError as error:
        msg = f"tier {tier!r}: {path} is not text: {error}"
        raise ConfigError(msg) from None
    requirements: list[Requirement] = []
    for raw in text.replace("\\\n", " ").splitlines():
        line = raw.split(" #")[0].split(" --hash")[0].strip()
        if not line or line.startswith("#"):
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            warnings.append(f"{path.name}: skipped, not a plain requirement: {line}")
            continue
        if requirement.url:
            warnings.append(f"{path.name}: skipped direct URL: {requirement.name}")
            continue
        requirements.append(requirement)
    if not requirements:
        msg = f"tier {tier!r}: {path} contains no requirements"
        raise ConfigError(msg)
    return RequirementSet(name=path.name, requirements=tuple(requirements))
