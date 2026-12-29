# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""Everything a command works with: configuration, clients and state."""

import logging
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Final

import httpx

from artiwarm.artifactory import Artifactory
from artiwarm.config import Config, ConfigError, Draft, parse_top_packages
from artiwarm.http import Http, credentials, new_client
from artiwarm.state import State, open_state

log = logging.getLogger(__name__)

SPARE_CONNECTIONS: Final = 4


@dataclass(frozen=True, slots=True)
class Session:
    """What is open while a command runs."""

    cfg: Config
    art: Artifactory
    pypi: Http | None
    state: State


@asynccontextmanager
async def open_session(draft: Draft, *, exclusive: bool) -> AsyncGenerator[Session]:
    """Open the state file and the clients, and complete the configuration.

    Args:
        draft: The configuration as read from disk.
        exclusive: Refuse to start while another run uses the state file.

    Raises:
        ConfigError: The configuration cannot be completed.
        StateLockedError: Another run has the state file.
    """
    document = draft.document
    limits = document.limits
    ca_bundle = document.artifactory.ca_bundle
    if ca_bundle is not None:
        ca_bundle = draft.base / ca_bundle
    # Fetching a file takes a second connection for looking in the cache.
    connections = 2 * limits.downloads + limits.lookups + SPARE_CONNECTIONS
    async with AsyncExitStack() as stack:
        state = await stack.enter_async_context(
            open_state(draft.state, exclusive=exclusive)
        )
        try:
            auth = credentials(document.artifactory.url)
            server = Http(
                new_client(auth=auth, ca_bundle=ca_bundle, connections=connections)
            )
            stack.push_async_callback(server.aclose)
            direct = Http(new_client(ca_bundle=ca_bundle, connections=limits.lookups))
            stack.push_async_callback(direct.aclose)
        except OSError as error:  # ssl.SSLError is one too
            msg = f"cannot use artifactory.ca_bundle {ca_bundle}: {error}"
            raise ConfigError(msg) from None

        top = draft.top
        if top is None and document.wants_top_packages:
            url = document.top_packages
            inside = url.startswith(document.artifactory.url)
            top = await _top_packages(url, server if inside else direct, state)
        cfg = draft.complete(top or ())
        layout = await state.layout()
        art = Artifactory(cfg.artifactory, server, layout=layout)
        try:
            yield Session(cfg, art, direct if cfg.pypi.fallback else None, state)
        finally:
            if art.layout is not None and art.layout != layout:
                await state.set_layout(art.layout)


async def _top_packages(url: str, http: Http, state: State) -> tuple[str, ...]:
    """Download the list of most-downloaded projects, at most once a month."""
    names = await state.top_packages()
    if names is not None:
        return names
    try:
        response = await http.request("GET", url)
        problem = f"HTTP {response.status_code}"
        if response.is_success:
            names = parse_top_packages(response.text)
            await state.set_top_packages(names)
            return names
    except (httpx.HTTPError, ValueError) as error:
        problem = f"{type(error).__name__}: {error}"
    names = await state.top_packages(even_if_old=True)
    if names is not None:
        log.warning("Could not refresh the list of top packages (%s).", problem)
        return names
    msg = (
        f"cannot download the list of top packages from {url} ({problem}); "
        "download it elsewhere and set top_packages to the file"
    )
    raise ConfigError(msg)
