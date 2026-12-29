# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""The configuration file: what to cache, where, and how fast."""

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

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
    repo: str
    cache_repo: str
    method: Method | Literal["auto"] = "auto"
    ca_bundle: Path | None = None
    warm_timeout_seconds: PositiveFloat = 1800

    @model_validator(mode="before")
    @classmethod
    def _default_cache_repo(cls, data: object) -> object:
        if isinstance(data, dict) and isinstance(repo := data.get("repo"), str):
            return {"cache_repo": f"{repo}-cache", **data}
        return data

    @field_validator("url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        if not value.startswith(("https://", "http://")):
            msg = "must start with https:// or http://"
            raise ValueError(msg)
        return value.rstrip("/")


class PypiConfig(_Section):
    """The ``[pypi]`` table: direct access to PyPI for package metadata."""

    fallback: bool = True
    url: str = "https://pypi.org/simple"
    files_url: str = "https://files.pythonhosted.org/packages"

    @field_validator("url", "files_url")
    @classmethod
    def _no_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")


class LimitsConfig(_Section):
    """The ``[limits]`` table: how much one run may do."""

    gib_per_run: PositiveFloat = 50
    files_per_run: PositiveInt = 5000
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

    @property
    def wants_top_packages(self) -> bool:
        """Whether any tier selects projects by popularity."""
        return any(table.top for table in self.tier)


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
        known = {tier.name for tier in self.tiers}
        if unknown := sorted(set(names) - known):
            msg = f"no such tier: {', '.join(unknown)} (have: {', '.join(known)})"
            raise ConfigError(msg)
        return tuple(tier for tier in self.tiers if tier.name in names)


def read(path: Path) -> Document:
    """Read the configuration file and check what is written in it.

    Raises:
        ConfigError: The file is missing or something in it is wrong.
    """
    try:
        with path.open("rb") as file:
            return Document.model_validate(tomllib.load(file))
    except FileNotFoundError:
        msg = f"config file not found: {path}"
        raise ConfigError(msg) from None
    except tomllib.TOMLDecodeError as error:
        msg = f"{path}: {error}"
        raise ConfigError(msg) from None
    except ValidationError as error:
        msg = f"{path}: {_explain(error)}"
        raise ConfigError(msg) from None


def build(document: Document, base: Path, top: Sequence[str]) -> Config:
    """Turn the written configuration into what the tool works with.

    Args:
        document: The checked content of the configuration file.
        base: The folder that relative paths in the file start from.
        top: Project names, most downloaded first, for tiers that use ``top``.

    Raises:
        ConfigError: A tier is wrong or a requirements file cannot be used.
    """
    warnings: list[str] = []
    tiers = tuple(_tier(table, base, top, warnings) for table in document.tier)
    if len({tier.name for tier in tiers}) != len(tiers):
        msg = "two tiers have the same name"
        raise ConfigError(msg)
    return Config(
        artifactory=document.artifactory,
        pypi=document.pypi,
        limits=document.limits,
        exclude=frozenset(canonicalize_name(name) for name in document.exclude),
        state=base / document.state,
        tiers=tiers,
        warnings=tuple(warnings),
    )


def _explain(error: ValidationError) -> str:
    problems = (
        f"{'.'.join(str(part) for part in problem['loc'])}: {problem['msg']}"
        for problem in error.errors()
    )
    return "; ".join(problems)


def _tier(
    table: TierTable, base: Path, top: Sequence[str], warnings: list[str]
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
    requirement_sets = tuple(
        _requirement_set(base / file, where, warnings) for file in table.requirements
    )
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


def _requirement_set(path: Path, where: str, warnings: list[str]) -> RequirementSet:
    """Read a requirements file, including pip-compile and uv output."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        msg = f"{where}: cannot read {path}: {error.strerror}"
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
        msg = f"{where}: {path} contains no requirements"
        raise ConfigError(msg)
    return RequirementSet(name=path.name, requirements=tuple(requirements))
