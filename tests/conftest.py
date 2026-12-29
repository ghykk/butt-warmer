# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Fixtures shared by the tests."""

from collections.abc import AsyncGenerator
from pathlib import Path

import pytest

from artiwarm.artifactory import Artifactory
from artiwarm.config import ArtifactoryConfig
from artiwarm.http import Http, new_client
from artiwarm.state import State, open_state
from tests.fake_artifactory import REPO, URL, FakeArtifactory
from tests.helpers import Clock


@pytest.fixture
def fake() -> FakeArtifactory:
    """Return an Artifactory that caches a file after a HEAD request for it."""
    return FakeArtifactory()


@pytest.fixture
def clock() -> Clock:
    """Return the only clock there is: no test reads or waits on a real one."""
    return Clock()


@pytest.fixture
async def http(fake: FakeArtifactory, clock: Clock) -> AsyncGenerator[Http]:
    """Return a client for the fake Artifactory that does not try again."""
    http = Http(new_client(transport=fake.transport()), retries=0, sleep=clock.sleep)
    yield http
    await http.aclose()


@pytest.fixture
def art(http: Http, clock: Clock) -> Artifactory:
    """Return the tool's view of the fake Artifactory."""
    cfg = ArtifactoryConfig.model_validate({"url": URL, "repo": REPO})
    return Artifactory(cfg, http, clock=clock, sleep=clock.sleep)


@pytest.fixture
async def state(tmp_path: Path, clock: Clock) -> AsyncGenerator[State]:
    """Return an empty state file, open."""
    async with open_state(tmp_path / "state.sqlite3", clock=clock) as state:
        yield state


@pytest.fixture
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not give Artifactory time to finish a download before looking."""
    monkeypatch.setattr("artiwarm.warm.SETTLE_SECONDS", 0.0)
    monkeypatch.setattr("artiwarm.warm.ASSUMED_BYTES_PER_SECOND", 1e12)
