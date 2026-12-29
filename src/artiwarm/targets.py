"""Install targets: a Python version on a platform, and what is installable there."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from packaging import tags
from packaging.markers import Marker
from packaging.specifiers import SpecifierSet

_LEGACY_MANYLINUX = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}


class TargetError(ValueError):
    pass


def _parse_platform(name: str) -> tuple[list[str], dict[str, str]]:
    """Return (platform tags in preference order, marker environment)."""
    if m := re.fullmatch(r"linux-(\w+)-glibc2\.(\d+)", name):
        arch, minor = m[1], int(m[2])
        oldest = 5 if arch in ("x86_64", "i686") else 17
        plats = []
        for n in range(minor, oldest - 1, -1):
            plats.append(f"manylinux_2_{n}_{arch}")
            if n in _LEGACY_MANYLINUX:
                plats.append(f"{_LEGACY_MANYLINUX[n]}_{arch}")
        plats.append(f"linux_{arch}")
        return plats, _env("posix", "linux", "Linux", arch)
    if m := re.fullmatch(r"linux-(\w+)-musl1\.(\d+)", name):
        arch = m[1]
        plats = [f"musllinux_1_{n}_{arch}" for n in range(int(m[2]), -1, -1)]
        return [*plats, f"linux_{arch}"], _env("posix", "linux", "Linux", arch)
    if m := re.fullmatch(r"macos-(\d+)(?:\.(\d+))?-(arm64|x86_64)", name):
        version = (int(m[1]), int(m[2] or 0))
        return list(tags.mac_platforms(version, m[3])), _env("posix", "darwin", "Darwin", m[3])
    if m := re.fullmatch(r"windows-(amd64|arm64|x86)", name):
        plat = {"amd64": "win_amd64", "arm64": "win_arm64", "x86": "win32"}[m[1]]
        return [plat], _env("nt", "win32", "Windows", {"x86": "x86"}.get(m[1], m[1].upper()))
    raise TargetError(
        f"unknown platform {name!r}; use for example linux-x86_64-glibc2.34, "
        "linux-aarch64-musl1.2, windows-amd64 or macos-14-arm64"
    )


def _env(os_name: str, sys_platform: str, system: str, machine: str) -> dict[str, str]:
    return {
        "os_name": os_name,
        "sys_platform": sys_platform,
        "platform_system": system,
        "platform_machine": machine,
        "platform_release": "",
        "platform_version": "",
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
    }


@dataclass(frozen=True)
class Target:
    python: str  # "3.12", or "3.13t" for free-threaded
    platform: str
    _rank: dict = field(init=False, repr=False, compare=False)
    _envs: tuple = field(init=False, repr=False, compare=False)
    _py_ok: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        m = re.fullmatch(r"3\.(\d+)(t?)", self.python)
        if not m:
            raise TargetError(f"unknown Python version {self.python!r}; use for example 3.12 or 3.13t")
        version = (3, int(m[1]))
        platforms, env = _parse_platform(self.platform)
        interpreter = f"cp3{m[1]}"
        abi = interpreter + (m[2] or ("m" if version < (3, 8) else ""))
        ordered = [
            *tags.cpython_tags(version, abis=[abi], platforms=platforms),
            *tags.compatible_tags(version, interpreter, platforms),
        ]
        rank: dict = {}
        for i, tag in enumerate(ordered):
            rank.setdefault(tag, i)
        object.__setattr__(self, "_rank", rank)
        # The exact patch release is unknown, so evaluate markers for an early
        # and a late one and accept a dependency that either of them needs.
        envs = tuple(
            {**env, "python_version": f"3.{m[1]}", "python_full_version": f"3.{m[1]}.{patch}",
             "implementation_version": f"3.{m[1]}.{patch}"}
            for patch in (0, 99)
        )
        object.__setattr__(self, "_envs", envs)
        object.__setattr__(self, "_py_ok", {})

    def __str__(self) -> str:
        return f"py{self.python}/{self.platform}"

    def wheel_rank(self, wheel_tags) -> int | None:
        """Lower is better; None means the wheel does not install here."""
        ranks = [self._rank[t] for t in wheel_tags if t in self._rank]
        return min(ranks) if ranks else None

    def python_ok(self, requires_python: SpecifierSet | None) -> bool:
        if requires_python is None:
            return True
        key = str(requires_python)
        if (ok := self._py_ok.get(key)) is None:
            ok = self._py_ok[key] = any(
                requires_python.contains(e["python_full_version"]) for e in self._envs)
        return ok

    def marker_ok(self, marker: Marker | None, extras: frozenset[str]) -> bool:
        """Does a requirement with this marker apply here, given the extras asked for?"""
        if marker is None:
            return True
        try:
            return any(marker.evaluate({**env, "extra": extra})
                       for env in self._envs for extra in ("", *sorted(extras)))
        except Exception:
            # A marker that cannot be evaluated for a machine we only describe
            # is kept: caching one file too many is the cheaper mistake.
            return True
