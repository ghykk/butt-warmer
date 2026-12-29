# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Stand-ins that more than one test module uses."""

from typing import Final

DAY: Final = 86400.0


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
