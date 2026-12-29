# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

import logging
from collections.abc import Iterator

import pytest

from artiwarm.console import counted, human, open_terminal, setup_logging


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1.0 KiB"),
        (1536, "1.5 KiB"),
        (1024**2, "1.0 MiB"),
        (50 * 1024**3, "50.0 GiB"),
        (1024**4, "1.0 TiB"),
        (5000 * 1024**4, "5000.0 TiB"),
    ],
)
def test_sizes_are_shown_with_binary_units(size: int, text: str) -> None:
    assert human(size) == text


@pytest.mark.parametrize(
    ("number", "text"), [(0, "0 files"), (1, "1 file"), (2, "2 files")]
)
def test_one_thing_is_not_named_as_many(number: int, text: str) -> None:
    assert counted(number, "file") == text


@pytest.fixture
def root() -> Iterator[logging.Logger]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield root
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.mark.parametrize(
    ("verbose", "level"), [(False, logging.INFO), (True, logging.DEBUG)]
)
def test_logging_is_as_detailed_as_asked_for(
    root: logging.Logger, *, verbose: bool, level: int
) -> None:
    setup_logging(open_terminal().err, verbose=verbose)
    assert root.level == level
    assert len(root.handlers) == 1
    # Libraries that log every request stay quiet either way.
    assert logging.getLogger("httpx").level == logging.WARNING
