# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""The command line."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Final, NoReturn

import httpx
import typer
from rich.text import Text

from artiwarm import __version__, commands
from artiwarm.artifactory import ArtifactoryError
from artiwarm.config import ConfigError, Draft, read
from artiwarm.console import Terminal, open_terminal, setup_logging
from artiwarm.session import Session, open_session
from artiwarm.state import StateError

log = logging.getLogger(__name__)

EPILOG: Final = "Powered by warm butts."
DEFAULT_CONFIG: Final = Path("artiwarm.toml")
EXIT_USAGE: Final = 2
EXIT_INTERRUPTED: Final = 130

app = typer.Typer(
    help="Warm an Artifactory PyPI pull-through cache with a chosen subset of PyPI.",
    epilog=EPILOG,
    no_args_is_help=True,
    invoke_without_command=True,
    add_completion=False,
)


@dataclass(frozen=True, slots=True)
class _Options:
    config: Path = DEFAULT_CONFIG
    terminal: Terminal = field(default_factory=open_terminal)


@app.callback()
def main(
    ctx: typer.Context,
    *,
    config: Annotated[
        Path, typer.Option("--config", "-c", help="The configuration file.")
    ] = DEFAULT_CONFIG,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Log every file.")
    ] = False,
    version: Annotated[
        bool, typer.Option("--version", help="Show the version and exit.")
    ] = False,
) -> None:
    """Set up what every command needs."""
    if version:
        typer.echo(f"artiwarm {__version__}")
        raise typer.Exit
    if ctx.invoked_subcommand is None:
        ctx.fail("Missing command.")
    options = _Options(config)
    setup_logging(options.terminal.err, verbose=verbose)
    ctx.obj = options


def _fail(terminal: Terminal, problem: str) -> NoReturn:
    terminal.err.print(Text.assemble(("Error: ", "bold red"), problem))
    raise typer.Exit(EXIT_USAGE)


def _launch(
    ctx: typer.Context,
    command: Callable[[Session, Terminal], Awaitable[int]],
    *,
    exclusive: bool,
) -> None:
    """Read the configuration, open a session and run a command in it."""
    options = ctx.ensure_object(_Options)
    terminal = options.terminal

    async def launch(draft: Draft) -> int:
        async with open_session(draft, exclusive=exclusive) as session:
            for warning in session.cfg.warnings:
                log.warning("%s", warning)
            return await command(session, terminal)

    try:
        status = asyncio.run(launch(read(options.config)))
    except (ConfigError, ArtifactoryError, StateError) as error:
        _fail(terminal, str(error))
    except httpx.HTTPError as error:
        _fail(terminal, f"cannot talk to Artifactory: {error!r}")
    except KeyboardInterrupt:
        terminal.err.print("Interrupted. Everything cached so far is recorded.")
        raise typer.Exit(EXIT_INTERRUPTED) from None
    raise typer.Exit(status)


@app.command(epilog=EPILOG)
def probe(
    ctx: typer.Context,
    *,
    every: Annotated[
        bool,
        typer.Option("--all", help="Test every method, not just up to the first hit."),
    ] = False,
) -> None:
    """Test how this Artifactory can be made to cache a file.

    Tries the cheap ways first, each on its own small uncached file, and
    checks in the cache what it did. Caches a handful of files. A run needs
    no probe first: it starts with a HEAD request and learns the same.
    """

    async def command(session: Session, terminal: Terminal) -> int:
        return await commands.test_methods(session, terminal, every=every)

    _launch(ctx, command, exclusive=True)


@app.command(epilog=EPILOG)
def plan(
    ctx: typer.Context,
    *,
    tier: Annotated[
        list[str] | None,
        typer.Option(metavar="<name>", help="Only this tier; may be repeated."),
    ] = None,
    list_files: Annotated[
        bool, typer.Option("--list", help="Print every file still to be cached.")
    ] = False,
) -> None:
    """Show what the next runs would cache, without fetching any of it."""

    async def command(session: Session, terminal: Terminal) -> int:
        tiers = session.cfg.select(tier)
        return await commands.plan(session, tiers, terminal, list_files=list_files)

    _launch(ctx, command, exclusive=False)


@app.command(epilog=EPILOG)
def run(
    ctx: typer.Context,
    *,
    tier: Annotated[
        list[str] | None,
        typer.Option(metavar="<name>", help="Only this tier; may be repeated."),
    ] = None,
    strict: Annotated[
        bool, typer.Option("--strict", help="Exit with status 1 if a file failed.")
    ] = False,
) -> None:
    """Cache what is missing, within the limits."""

    async def command(session: Session, terminal: Terminal) -> int:
        tiers = session.cfg.select(tier)
        return await commands.run(session, tiers, terminal, strict=strict)

    _launch(ctx, command, exclusive=True)


@app.command(epilog=EPILOG)
def status(ctx: typer.Context) -> None:
    """Summarise what has been cached and what failed."""
    options = ctx.ensure_object(_Options)
    terminal = options.terminal
    try:
        draft = read(options.config)
    except ConfigError as error:
        _fail(terminal, str(error))
    if not draft.state.exists():
        terminal.out.print(f"No state file at {draft.state} yet: nothing has been run.")
        raise typer.Exit
    try:
        code = asyncio.run(commands.status(draft.state, terminal))
    except StateError as error:
        _fail(terminal, str(error))
    raise typer.Exit(code)
