# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Terminal output: rich consoles, logging and number formatting."""

import logging
from dataclasses import dataclass
from typing import Final

from rich.console import Console
from rich.logging import RichHandler

KIB: Final = 1024
UNITS: Final = ("KiB", "MiB", "GiB", "TiB")


@dataclass(frozen=True, slots=True)
class Terminal:
    """Where a command writes: its results to ``out``, the rest to ``err``."""

    out: Console
    err: Console


def open_terminal() -> Terminal:
    """Return consoles for standard output and standard error.

    They are made when a command starts, not when this module is imported, so
    that they go by the streams and the environment of that moment.
    """
    # Markup is off because much of what is printed comes from elsewhere: a
    # requirement such as "requests[socks]" would lose its extra to it.
    return Terminal(
        out=Console(markup=False, highlight=False),
        err=Console(stderr=True, markup=False, highlight=False),
    )


def setup_logging(console: Console, *, verbose: bool) -> None:
    """Send log records to the terminal through rich.

    Args:
        console: Where the records go.
        verbose: Show debug records too, which means every file.
    """
    handler = RichHandler(console=console, show_path=False, rich_tracebacks=True)
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[handler],
        force=True,
    )
    # These log every request at INFO and every connection step at DEBUG.
    for noisy in ("httpx", "httpcore", "aiosqlite", "filelock", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def counted(number: int, noun: str) -> str:
    """Name a number of things, such as ``1 file`` or ``3 files``."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def human(size: float) -> str:
    """Format a number of bytes with a binary unit, such as ``1.5 GiB``."""
    if size < KIB:
        return f"{size:.0f} B"
    for unit in UNITS[:-1]:
        size /= KIB
        if size < KIB:
            return f"{size:.1f} {unit}"
    return f"{size / KIB:.1f} {UNITS[-1]}"
