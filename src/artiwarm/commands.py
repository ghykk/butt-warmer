# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""What each command does, once the configuration and clients are open."""

import logging
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from artiwarm.config import GIB, LimitsConfig, Tier
from artiwarm.console import Terminal, counted, human
from artiwarm.plan import Item, Planner
from artiwarm.session import Session
from artiwarm.state import Skip, open_state
from artiwarm.warm import LABELS, Methods, Totals, Warmer, probe

log = logging.getLogger(__name__)

PROGRESS_LOG_SECONDS: Final = 60.0


async def _items(planner: Planner, tiers: Sequence[Tier]) -> AsyncGenerator[Item]:
    """Yield the tiers' files in order, each file once."""
    seen: set[str] = set()
    for tier in tiers:
        items = planner.plan(tier)
        try:
            async for item in items:
                if item.key not in seen:
                    seen.add(item.key)
                    yield item
        finally:
            await items.aclose()


def _print_notes(planner: Planner, console: Console) -> None:
    notes = {note: count for note, count in planner.stats.items() if count}
    if notes:
        console.print("\nNotes from planning:")
        for note, count in notes.items():
            console.print(f"  {note}: {count}")


def _progress_text(totals: Totals) -> str:
    return (
        f"{counted(totals.warmed, 'file')} warmed ({human(totals.warmed_bytes)}), "
        f"{totals.already_cached} already cached, {totals.failed} failed"
    )


@dataclass(slots=True)
class _TierPlan:
    to_cache: int = 0
    size: int = 0
    unsized: int = 0
    cached: int = 0
    waiting: int = 0

    @property
    def size_text(self) -> str:
        """The size of what is to be cached, as far as the index tells it."""
        if self.unsized and self.unsized == self.to_cache:
            return "unknown"
        return human(self.size) + (" +" if self.unsized else "")


def _runs_text(limits: LimitsConfig, files: int, size: int, *, sized: bool) -> str:
    """Say how many runs the limits per run make of the files to cache.

    Args:
        limits: The limits, each of which is none at 0.
        files: How many files are to be cached.
        size: Their size, as far as the index gives it.
        sized: Whether the index gives the size of every one of them.
    """
    minutes = limits.minutes_per_run
    if not (limits.gib_per_run or limits.files_per_run):
        text = "A run has no limit on files or their size, so one run takes all of it"
        if minutes:
            text += f" unless its time limit of {minutes:g} min ends it first"
        return f"{text}."
    by_size, by_count = 1, 1
    if limits.gib_per_run:
        by_size = -(-size // max(1, int(limits.gib_per_run * GIB)))
    if limits.files_per_run:
        by_count = -(-files // limits.files_per_run)
    # A size that the index does not give can only add runs, and so can a
    # time limit.
    about = "about" if sized and not minutes else "at least"
    runs = counted(max(by_size, by_count), "run")
    return f"Within the limits that takes {about} {runs}."


async def plan(
    session: Session, tiers: Sequence[Tier], terminal: Terminal, *, list_files: bool
) -> int:
    """Show what the next runs would cache, without fetching any of it.

    Args:
        session: The open configuration, clients and state.
        tiers: The tiers to plan.
        terminal: Where to write.
        list_files: Print every file that is still to be cached.

    Returns:
        The exit status.
    """
    cfg = session.cfg
    days = cfg.limits.recheck_days
    planner = Planner(cfg, session.art, session.state, session.pypi, read_files=False)
    plans = {tier.name: _TierPlan() for tier in tiers}
    try:
        async with aclosing(_items(planner, tiers)) as items:
            async for item in items:
                tier = plans[item.tier]
                skip = await session.state.skip_reason(item.key, recheck_days=days)
                if skip is Skip.CACHED:
                    tier.cached += 1
                elif skip is Skip.WAITING:
                    tier.waiting += 1
                else:
                    tier.to_cache += 1
                    tier.size += item.size
                    tier.unsized += not item.size
                    if list_files:
                        # Not through rich, which would turn the tabs into spaces.
                        typer.echo(f"{item.tier}\t{item.size}\t{item.filename}")
    finally:
        await planner.aclose()

    # With --list, standard output carries the files and nothing else.
    report = terminal.err if list_files else terminal.out
    table = Table("Tier", "To cache", "Size", "Cached", "Failed, waiting")
    for column in table.columns[1:]:
        column.justify = "right"
    for name, tier in plans.items():
        table.add_row(
            name,
            str(tier.to_cache),
            tier.size_text,
            str(tier.cached),
            str(tier.waiting),
        )
    report.print(table)
    files = sum(tier.to_cache for tier in plans.values())
    unsized = sum(tier.unsized for tier in plans.values())
    if files:
        size = sum(tier.size for tier in plans.values())
        report.print(_runs_text(cfg.limits, files, size, sized=not unsized))
    if unsized:
        report.print(
            f"The index gives no size for {counted(unsized, 'file')}. "
            "A run learns each size only when it asks for the file."
        )
    report.print("Cached counts what the state file knows. A run asks Artifactory.")
    _print_notes(planner, report)
    return 0


async def run(
    session: Session, tiers: Sequence[Tier], terminal: Terminal, *, strict: bool
) -> int:
    """Cache what is missing, within the limits.

    Args:
        session: The open configuration, clients and state.
        tiers: The tiers to work on.
        terminal: Where to write.
        strict: Report failure when a file could not be cached.

    Returns:
        The exit status.
    """
    cfg = session.cfg
    methods = Methods(await session.state.method_verdicts(), cfg.artifactory.method)
    planner = Planner(cfg, session.art, session.state, session.pypi, read_files=True)
    columns = (
        SpinnerColumn(),
        TextColumn("{task.description}", markup=False),
        TimeElapsedColumn(),
    )
    out, err = terminal.out, terminal.err
    with Progress(*columns, console=err, transient=True) as progress:
        task = progress.add_task("Planning")
        logged = time.monotonic()

        def show(totals: Totals) -> None:
            nonlocal logged
            text = _progress_text(totals)
            progress.update(task, description=text)
            # Without a terminal there is no live line, so the log gets one.
            quiet_for = time.monotonic() - logged
            if not err.is_terminal and quiet_for >= PROGRESS_LOG_SECONDS:
                logged = time.monotonic()
                log.info("So far: %s.", text)

        warmer = Warmer(cfg, session.art, session.state, methods, on_progress=show)
        try:
            totals = await warmer.run(_items(planner, tiers))
        finally:
            await planner.aclose()

    out.print(
        f"Warmed {counted(totals.warmed, 'file')} ({human(totals.warmed_bytes)}); "
        f"{human(totals.transferred)} of file content came down to this machine "
        "for it."
    )
    out.print(f"Already cached: {totals.already_cached}. Failed: {totals.failed}.")
    if totals.not_due:
        out.print(f"Failed earlier and not yet due for another try: {totals.not_due}.")
    if totals.too_large:
        out.print(f"Skipped as larger than max_file_gib: {totals.too_large}.")
    if totals.oversized:
        out.print(
            "Larger than max_file_gib but asked for all the same, as the index "
            f"gave no size: {totals.oversized}."
        )
    if totals.stop_reason:
        out.print(f"Stopped early: {totals.stop_reason}. The next run carries on.")
    else:
        out.print("The whole plan was covered.")
    if totals.failed:
        out.print("Failed files are tried again by later runs; see artiwarm status.")
    if totals.metadata_missing:
        out.print(
            f"Artifactory's index offers a metadata file for {totals.metadata_missing} "
            "of the cached files that it did not serve. pip asks for that file "
            "first and stops without it."
        )
    _print_notes(planner, out)
    return 1 if totals.gave_up or (strict and totals.failed) else 0


async def test_methods(session: Session, terminal: Terminal, *, every: bool) -> int:
    """Test which fetch methods this Artifactory supports, and remember it.

    Args:
        session: The open configuration, clients and state.
        terminal: Where to write.
        every: Go on after the first method that works.

    Returns:
        The exit status: 0 if some method works.
    """
    cfg = session.cfg
    out = terminal.out
    # The planner must not read files here: that can make Artifactory cache
    # one, and the method under test would get the credit.
    planner = Planner(cfg, session.art, session.state, session.pypi, read_files=False)
    try:
        trials = await probe(session.art, _items(planner, cfg.tiers), every=every)
    finally:
        await planner.aclose()

    table = Table("Method", "Tested on", "Works", "What happened")
    verdicts = {
        True: Text("yes", style="green"),
        False: Text("no", style="red"),
        None: Text("?", style="dim"),
    }
    for trial in trials:
        if trial.works is not None:
            await session.state.set_method_verdict(trial.method, works=trial.works)
        file = f"{trial.filename} ({human(trial.size)})" if trial.filename else ""
        table.add_row(LABELS[trial.method], file, verdicts[trial.works], trial.detail)
    out.print(table)
    best = next((trial.method for trial in trials if trial.works), None)
    if best is None:
        if trials[-1].works is None:
            out.print(
                "No method was seen to work, and nothing was left to test the "
                "others with: the planned files are cached already, or too few "
                "of the rest are between 1 and 8 MiB."
            )
        else:
            out.print(
                "Not even a full download put a file into "
                f"{cfg.artifactory.cache_repo}. Check that artifactory.cache_repo "
                "names the cache of the remote repository that fetches from PyPI."
            )
        return 1
    out.print(f"Runs will use {LABELS[best]}. This is kept in {cfg.state.name}.")
    if cfg.artifactory.method is not None:
        out.print(f"But artifactory.method = {cfg.artifactory.method} overrides it.")
    return 0


async def status(path: Path, terminal: Terminal) -> int:
    """Summarise the state file.

    Returns:
        The exit status.
    """
    out = terminal.out
    async with open_state(path) as state:
        verdicts = await state.method_verdicts()
        tiers = await state.summary()
        failures = await state.failures()
    if verdicts:
        for method, works in verdicts.items():
            label = LABELS[method]
            verdict = "works" if works else "does not work"
            out.print(f"{label[0].upper()}{label[1:]}: {verdict}")
    else:
        out.print("No fetch method has been tested yet.")

    table = Table("Tier", "Projects", "Cached", "Size", "By this tool", "Failed")
    for column in table.columns[1:]:
        column.justify = "right"
    for row in tiers:
        table.add_row(
            row.tier,
            str(row.projects),
            str(row.cached),
            human(row.cached_bytes),
            str(row.by_tool),
            str(row.failed),
        )
    out.print(table)

    if failures:
        out.print("Most recent failures:")
    for failure in failures:
        retry = datetime.fromtimestamp(failure.retry_at).astimezone()
        out.print(
            f"  {failure.filename}: {failure.error} (attempt {failure.attempts}, "
            f"next try after {retry:%Y-%m-%d %H:%M})"
        )
    return 0
