# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Stand-ins that more than one test module uses."""

import logging
from typing import Final

import pytest

DAY: Final = 86400.0
_OURS: Final = logging.Filter("artiwarm")


def logged(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Return what the tool has logged, without what anything else has.

    The tests run asyncio in debug mode, where it logs a warning of its own
    about every step that holds the loop for more than 100 ms. On a slow
    machine that can be any step of any test.
    """
    return [record for record in caplog.records if _OURS.filter(record)]


class Clock:
    """Time that passes only when a test says so or the tool waits."""

    def __init__(self) -> None:
        """Start on some day in 2027."""
        self.now = 1_800_000_000.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        """Tell the time."""
        return self.now

    def pass_days(self, days: float) -> None:
        """Let time pass."""
        self.now += days * DAY

    async def sleep(self, seconds: float) -> None:
        """Wait without waiting: the time is simply later."""
        self.waits.append(seconds)
        self.now += seconds
