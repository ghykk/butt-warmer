# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

"""The commands from the command line down to the fake Artifactory."""

import asyncio
import logging
import re
import runpy
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from filelock import FileLock
from typer.testing import CliRunner, Result

from artiwarm import __version__
from artiwarm.cli import app
from artiwarm.config import MIB, Method
from artiwarm.http import Credentials, Http, new_client
from artiwarm.state import open_state
from artiwarm.warm import LABELS
from tests.fake_artifactory import (
    CACHE,
    REPO,
    TOP_PACKAGES_INSIDE,
    TOP_PACKAGES_URL,
    URL,
    FakeArtifactory,
    Upstream,
)
from tests.helpers import Clock

pytestmark = pytest.mark.usefixtures("connected", "no_waiting")

TIER = """
[[tier]]
name = "base"
pythons = ["3.12"]
platforms = ["manylinux_2_28_x86_64", "win_amd64"]
"""
# What tells rich and typer how to draw. The tests give it one fixed value,
# whatever the terminal or the CI system they run in says. typer decides when
# it is imported whether its help is for a terminal, and takes GitHub Actions
# for one. A terminal that is "dumb" still gets no colours and no bold.
ENVIRONMENT = {
    "COLUMNS": "200",
    "FORCE_COLOR": None,
    "NO_COLOR": None,
    "TERM": "dumb",
    "TTY_COMPATIBLE": None,
    "TTY_INTERACTIVE": None,
}
SECOND_TIER = """
[[tier]]
name = "wide"
pythons = ["3.13"]
platforms = ["macos-14-arm64"]
projects = ["other", "lib"]
"""


async def _no_sleep(_: float) -> None:
    """Return at once."""


@pytest.fixture
def connected(monkeypatch: pytest.MonkeyPatch, fake: FakeArtifactory) -> None:
    """Make every client that a command opens talk to the fake Artifactory."""

    def client(
        *,
        auth: Credentials | None = None,
        ca_bundle: Path | None = None,
        connections: int = 1,
    ) -> httpx.AsyncClient:
        return new_client(
            auth=auth,
            ca_bundle=ca_bundle,
            connections=connections,
            transport=fake.transport(),
        )

    def impatient(client: httpx.AsyncClient) -> Http:
        return Http(client, sleep=_no_sleep)

    monkeypatch.setattr("artiwarm.session.new_client", client)
    monkeypatch.setattr("artiwarm.session.Http", impatient)
    for name in ("ARTIFACTORY_TOKEN", "ARTIFACTORY_USER", "ARTIFACTORY_PASSWORD"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def logging_as_it_was() -> Iterator[None]:
    """Undo what a command did to the logging setup."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def invoke(*arguments: str) -> Result:
    """Run the command in this process and return what it wrote."""
    return CliRunner(env=ENVIRONMENT).invoke(app, list(arguments))


class Cli:
    """The command with a configuration file in a folder of its own."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.state = folder / "artiwarm.sqlite3"
        self.configure('projects = ["app"]')

    def configure(
        self,
        tier: str,
        *,
        top_packages: str = TOP_PACKAGES_URL,
        artifactory: str = "",
        limits: str = "",
        pypi: str = "",
    ) -> None:
        """Write the configuration file.

        Args:
            tier: Lines for the tier named base, and any tiers after it.
            top_packages: Where the list of most-downloaded projects is.
            artifactory: More lines for the table of that name.
            limits: More lines for the table of that name.
            pypi: Lines for the table of that name.
        """
        lines = [
            f'top_packages = "{top_packages}"',
            "[artifactory]",
            f'url = "{URL}"',
            f'repo = "{REPO}"',
            artifactory,
            "[limits]",
            "downloads = 1",
            limits,
            "[pypi]",
            pypi,
            TIER,
            tier,
        ]
        text = "\n".join(lines)
        (self.folder / "artiwarm.toml").write_text(text, encoding="utf-8")

    def __call__(self, *arguments: str) -> Result:
        return invoke("--config", str(self.folder / "artiwarm.toml"), *arguments)


@pytest.fixture
def cli(tmp_path: Path) -> Cli:
    return Cli(tmp_path)


def cells(result: Result, row: str) -> list[str]:
    """Return the cells of the table row that starts with a text."""
    for line in result.stdout.splitlines():
        found = [cell.strip() for cell in re.split(r"[│|]", line)[1:-1]]
        if found and found[0] == row:
            return found
    pytest.fail(f"no row {row!r} in:\n{result.stdout}")


@pytest.fixture
def files(fake: FakeArtifactory) -> list[Upstream]:
    """Put an application and what it depends on, and more, on PyPI.

    Returns:
        The three files that installing the application downloads.
    """
    fake.add("lib-1.0-py3-none-any.whl")
    fake.add("other-3.0-py3-none-any.whl")
    return [
        fake.add("app-1.0-py3-none-any.whl", bytes(10), ("lib>=1",)),
        fake.add("lib-2.0-py3-none-any.whl", bytes(20), ("base",)),
        fake.add("base-0.5-py3-none-any.whl", bytes(40)),
    ]


def big_files(fake: FakeArtifactory, count: int) -> list[str]:
    """Put files of a size to test methods with on PyPI; return their projects."""
    names = [f"big{number}" for number in range(count)]
    for name in names:
        fake.add(f"{name}-1.0-py3-none-any.whl", bytes(MIB))
    return names


@pytest.mark.parametrize("command", [(), ("probe",), ("plan",), ("run",), ("status",)])
def test_help_says_who_powers_it(command: tuple[str, ...]) -> None:
    result = invoke(*command, "--help")
    assert result.exit_code == 0
    assert "Powered by warm butts." in result.stdout


def test_help_lists_the_commands_and_nothing_about_exporting() -> None:
    result = invoke("--help")
    for command in ("probe", "plan", "run", "status"):
        assert command in result.stdout
    assert "manifest" not in result.stdout


@pytest.mark.parametrize("command", ["plan", "run"])
def test_help_names_what_a_tier_option_takes(command: str) -> None:
    result = invoke(command, "--help")
    assert "<name>" in result.stdout
    assert "list[str]" not in result.stdout


def test_the_version_is_the_installed_one() -> None:
    result = invoke("--version")
    assert result.exit_code == 0
    assert result.stdout == f"artiwarm {__version__}\n"


def test_the_package_can_be_run_as_a_module(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["artiwarm", "--version"])
    with pytest.raises(SystemExit) as exit_:
        runpy.run_module("artiwarm", run_name="__main__")
    assert exit_.value.code == 0
    assert capsys.readouterr().out == f"artiwarm {__version__}\n"


def test_no_arguments_shows_the_help() -> None:
    result = invoke()
    assert "Powered by warm butts." in result.output


def test_options_without_a_command_are_an_error() -> None:
    result = invoke("--verbose")
    assert result.exit_code == 2
    assert "Missing command" in result.stderr


@pytest.mark.parametrize("command", ["probe", "plan", "run", "status"])
def test_a_missing_configuration_file_is_an_error(tmp_path: Path, command: str) -> None:
    result = invoke("--config", str(tmp_path / "nowhere.toml"), command)
    assert result.exit_code == 2
    assert "Error: config file not found" in result.stderr
    assert not list(tmp_path.iterdir())


def test_status_before_any_run_creates_nothing(cli: Cli) -> None:
    result = cli("status")
    assert result.exit_code == 0
    assert "nothing has been run" in result.stdout
    assert not cli.state.exists()


@pytest.mark.usefixtures("connected", "files")
@pytest.mark.parametrize("command", ["status", "plan", "run", "probe"])
def test_a_state_file_that_is_no_database_is_an_error_in_words(
    cli: Cli, command: str
) -> None:
    text = "Not a database, whatever the name says. " * 30
    cli.state.write_text(text, encoding="utf-8")
    result = cli(command)
    assert result.exit_code == 2
    assert "Error: cannot use the state file" in result.stderr
    assert "file is not a database" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.usefixtures("files")
def test_a_plan_counts_what_a_run_would_fetch_and_fetches_nothing(
    cli: Cli, fake: FakeArtifactory
) -> None:
    result = cli("plan")
    assert result.exit_code == 0
    assert cells(result, "base") == ["base", "3", "unknown", "0", "0"]
    assert "takes at least 1 run." in result.stdout
    assert (
        "The index gives no size for 3 files. A run learns each size only when it "
        "asks for the file."
    ) in result.stdout
    assert not fake.cached
    assert not fake.sent("HEAD", URL)
    downloads = [
        request
        for request in fake.sent("GET", "/packages/packages/")
        if not request.url.path.endswith(".metadata")
    ]
    assert not downloads


def test_a_plan_adds_up_the_sizes_an_index_gives(
    cli: Cli, fake: FakeArtifactory, files: list[Upstream]
) -> None:
    fake.json_index = True
    cli.configure('projects = ["app"]', limits="files_per_run = 2")
    result = cli("plan")
    assert cells(result, "base") == ["base", "3", "70 B", "0", "0"]
    assert "takes about 2 runs." in result.stdout
    assert "no size" not in result.stdout
    result = cli("plan", "--list")
    assert result.stdout.splitlines() == [
        f"base\t{file.size}\t{file.filename}" for file in files
    ]
    assert "To cache" in result.stderr


NO_LIMIT = "A run has no limit on files or their size, so one run takes all of it"


@pytest.mark.usefixtures("files")
@pytest.mark.parametrize(
    ("limits", "estimate"),
    [
        ("gib_per_run = 0\nfiles_per_run = 0", f"{NO_LIMIT}."),
        (
            "gib_per_run = 0\nfiles_per_run = 0\nminutes_per_run = 30",
            f"{NO_LIMIT} unless its time limit of 30 min ends it first.",
        ),
        # With one of the two switched off, the other one still counts.
        ("gib_per_run = 0\nfiles_per_run = 2", "takes about 2 runs."),
        (f"gib_per_run = {40 / 1024**3}\nfiles_per_run = 0", "takes about 2 runs."),
        # A time limit can only add runs.
        ("files_per_run = 2\nminutes_per_run = 30", "takes at least 2 runs."),
    ],
)
def test_a_plan_says_how_many_runs_the_limits_make_of_it(
    cli: Cli, fake: FakeArtifactory, limits: str, estimate: str
) -> None:
    fake.json_index = True
    cli.configure('projects = ["app"]', limits=limits)
    assert estimate in cli("plan").stdout


def test_a_run_caches_an_application_and_what_it_depends_on(
    cli: Cli, fake: FakeArtifactory, files: list[Upstream]
) -> None:
    result = cli("run")
    assert result.exit_code == 0
    assert "Warmed 3 files (70 B); 0 B of file content came down" in result.stdout
    assert "Already cached: 0. Failed: 0." in result.stdout
    assert "The whole plan was covered." in result.stdout
    assert sorted(fake.cached) == sorted(f"packages/{file.key}" for file in files)
    # One HEAD request for each file, and no download of any.
    for file in files:
        asked = [request.method for request in fake.requests if request.url == file.url]
        assert asked == ["HEAD"]

    result = cli("run")
    assert "Warmed 0 files" in result.stdout
    assert "Already cached: 3. Failed: 0." in result.stdout

    result = cli("status")
    assert "A HEAD request: works" in result.stdout
    assert cells(result, "base") == ["base", "3", "3", "70 B", "3", "0"]
    assert cells(cli("plan"), "base") == ["base", "0", "0 B", "3", "0"]


def test_a_run_on_a_server_that_needs_downloads_says_what_came_down(
    cli: Cli, fake: FakeArtifactory, files: list[Upstream]
) -> None:
    fake.caching = {Method.STREAM}
    result = cli("run")
    assert result.exit_code == 0
    assert "Warmed 3 files (70 B); 70 B of file content came down" in result.stdout
    assert sorted(fake.cached) == sorted(f"packages/{file.key}" for file in files)
    assert (
        "Artifactory does not cache a file after a HEAD request. It is left out "
        "from now on; artiwarm probe tests it afresh."
    ) in " ".join(result.stderr.split())
    assert "A HEAD request: does not work" in cli("status").stdout


def test_a_run_asks_for_metadata_as_an_installer_would(
    cli: Cli, fake: FakeArtifactory, files: list[Upstream]
) -> None:
    result = cli("run")
    assert "metadata" not in result.stdout
    for file in files:
        asked = [
            (request.method, str(request.url))
            for request in fake.requests
            if file.key in str(request.url)
        ]
        # Planning read it already. With the file in the cache it is asked for
        # once more, which is the last that Artifactory hears of the file.
        assert asked[-1] == ("GET", file.url + ".metadata")
        assert asked.index(("HEAD", file.url)) < len(asked) - 1


@pytest.mark.usefixtures("files")
def test_metadata_that_artifactory_offers_and_does_not_serve_is_reported(
    cli: Cli, fake: FakeArtifactory
) -> None:
    # Planning keeps what the files depend on, so the run can still plan.
    cli("plan")
    fake.metadata_status = 404
    result = cli("run")
    assert result.exit_code == 0
    assert "Warmed 3 files" in result.stdout
    assert "Already cached: 0. Failed: 0." in result.stdout
    assert (
        "Artifactory's index offers a metadata file for 3 of the cached files that "
        "it did not serve. pip asks for that file first and stops without it."
    ) in result.stdout
    assert "but does not serve it: HTTP 404" in result.stderr


@pytest.mark.usefixtures("files")
def test_a_file_belongs_to_the_first_tier_that_asks_for_it(cli: Cli) -> None:
    cli.configure('projects = ["app"]' + SECOND_TIER)
    result = cli("plan")
    assert cells(result, "base")[1] == "3"
    assert cells(result, "wide")[1] == "1"
    result = cli("run")
    assert "Warmed 4 files" in result.stdout
    assert cells(cli("status"), "wide") == ["wide", "1", "1", "5 B", "1", "0"]


@pytest.mark.usefixtures("files")
def test_a_run_can_be_limited_to_some_tiers(cli: Cli) -> None:
    cli.configure('projects = ["app"]' + SECOND_TIER)
    result = cli("run", "--tier", "wide")
    assert "Warmed 3 files" in result.stdout
    result = cli("run", "--tier", "narrow", "--tier", "base")
    assert result.exit_code == 2
    assert "Error: no such tier: narrow (have: base, wide)" in result.stderr


def test_every_file_is_logged_when_asked(cli: Cli, files: list[Upstream]) -> None:
    result = cli("--verbose", "run")
    for file in files:
        assert f"Cached {file.filename}" in result.stderr
    assert "Cached" not in cli("run").stderr


def test_a_failed_file_is_reported_and_only_fails_a_strict_run(
    cli: Cli, fake: FakeArtifactory, files: list[Upstream]
) -> None:
    fake.blocked.add(files[1].key)
    result = cli("run", "--strict")
    assert result.exit_code == 1
    assert "Failed: 1." in result.stdout
    assert "Failed files are tried again by later runs" in result.stdout
    assert f"Failed {files[1].filename}: refused by Artifactory" in result.stderr

    result = cli("run")
    assert result.exit_code == 0
    assert "Failed earlier and not yet due for another try: 1." in result.stdout
    assert cells(cli("plan"), "base") == ["base", "0", "0 B", "2", "1"]

    result = cli("status")
    assert "Most recent failures:" in result.stdout
    assert f"{files[1].filename}: refused by Artifactory (HTTP 403)" in result.stdout
    assert "(attempt 1, next try after 20" in result.stdout


@pytest.mark.usefixtures("files")
def test_a_run_says_why_it_stopped_early(cli: Cli) -> None:
    cli.configure('projects = ["app"]', limits="files_per_run = 2")
    result = cli("run")
    assert result.exit_code == 0
    assert "Warmed 2 files" in result.stdout
    assert "Stopped early: the limit of 2 files per run." in result.stdout
    assert "The next run carries on." in result.stdout
    result = cli("run")
    assert "Warmed 1 file (" in result.stdout
    assert "The whole plan was covered." in result.stdout


@pytest.mark.usefixtures("files")
def test_a_run_without_limits_goes_through_the_whole_plan(cli: Cli) -> None:
    cli.configure('projects = ["app"]', limits="gib_per_run = 0\nfiles_per_run = 0")
    result = cli("run")
    assert result.exit_code == 0
    assert "Warmed 3 files" in result.stdout
    assert "Stopped early" not in result.stdout
    assert "The whole plan was covered." in result.stdout


def test_a_run_that_gives_up_fails(cli: Cli, fake: FakeArtifactory) -> None:
    names = [f"p{number}" for number in range(30)]
    for name in names:
        fake.blocked.add(fake.add(f"{name}-1.0-py3-none-any.whl").key)
    cli.configure(f"projects = {names}")
    result = cli("run")
    assert result.exit_code == 1
    assert "Stopped early: 25 failures in a row" in result.stdout


@pytest.mark.usefixtures("files")
def test_files_over_the_size_cap_are_counted(cli: Cli, fake: FakeArtifactory) -> None:
    fake.json_index = True
    cli.configure('projects = ["app"]', limits=f"max_file_gib = {30 / 1024**3}")
    result = cli("run")
    assert "Warmed 2 files" in result.stdout
    assert "Skipped as larger than max_file_gib: 1." in result.stdout
    assert "asked for all the same" not in result.stdout


@pytest.mark.usefixtures("files")
def test_a_size_cap_that_could_not_hold_is_reported(cli: Cli) -> None:
    # This index gives no sizes, and the request that tells a size is the one
    # that makes Artifactory fetch the file.
    cli.configure('projects = ["app"]', limits=f"max_file_gib = {30 / 1024**3}")
    result = cli("run")
    assert "Warmed 3 files" in result.stdout
    assert "Skipped as larger" not in result.stdout
    assert (
        "Larger than max_file_gib but asked for all the same, as the index gave no "
        "size: 1."
    ) in result.stdout


@pytest.mark.usefixtures("files")
def test_progress_goes_to_the_log_when_there_is_no_terminal(
    cli: Cli, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("artiwarm.commands.PROGRESS_LOG_SECONDS", 0.0)
    result = cli("run")
    assert "So far: 1 file warmed (10 B), 0 already cached, 0 failed." in result.stderr
    assert "So far: 3 files warmed" in result.stderr


@pytest.mark.usefixtures("files")
def test_notes_from_planning_end_the_report(cli: Cli) -> None:
    cli.configure('projects = ["app", "missing"]', pypi="fallback = false")
    result = cli("run")
    assert result.exit_code == 0
    assert "Notes from planning:" in result.stdout
    assert "projects whose index page could not be read: 1" in result.stdout
    assert "Notes from planning:" in cli("plan").stdout


@pytest.mark.usefixtures("files")
def test_warnings_about_the_configuration_are_logged(
    cli: Cli, fake: FakeArtifactory
) -> None:
    fake.top_packages = ["app"]
    cli.configure("top = 5")
    result = cli("run")
    assert "tier 'base': top = 5, but the list has only 1 names" in result.stderr
    assert "Warmed 3 files" in result.stdout


@pytest.mark.usefixtures("files")
def test_the_top_packages_are_downloaded_once_and_kept(
    cli: Cli, fake: FakeArtifactory
) -> None:
    fake.top_packages = ["app", "other"]
    cli.configure("top = 1")
    assert "Warmed 3 files" in cli("run").stdout
    fake.top_packages = None
    result = cli("plan")
    assert result.exit_code == 0
    assert len(fake.sent("GET", TOP_PACKAGES_URL)) == 1


@pytest.mark.usefixtures("files")
def test_an_old_list_is_better_than_none(cli: Cli) -> None:
    async def long_ago() -> None:
        clock = Clock()
        clock.now = 0.0
        async with open_state(cli.state, clock=clock) as state:
            await state.set_top_packages(("app",))

    asyncio.run(long_ago())
    cli.configure("top = 1")
    result = cli("run")
    assert "Could not refresh the list of top packages (HTTP 404)." in result.stderr
    assert "Warmed 3 files" in result.stdout


def test_without_any_list_of_top_packages_nothing_runs(cli: Cli) -> None:
    cli.configure("top = 1")
    result = cli("run")
    assert result.exit_code == 2
    assert "Error: cannot download the list of top packages" in result.stderr
    assert "(HTTP 404)" in result.stderr


def test_a_list_that_cannot_be_reached_or_read_is_an_error(
    cli: Cli, fake: FakeArtifactory
) -> None:
    cli.configure("top = 1", top_packages="https://elsewhere.test/top")
    assert "(ConnectError: no route to elsewhere.test)" in cli("run").stderr
    # An address that answers with a web page instead of a list.
    cli.configure("top = 1", top_packages=f"{URL}/api/pypi/{REPO}/simple/app/")
    file = fake.add("app-1.0-py3-none-any.whl")
    result = cli("run")
    assert result.exit_code == 2
    assert "(InvalidName: name is invalid: '<!DOCTYPE html>')" in result.stderr
    assert not fake.holds(file)


@pytest.mark.usefixtures("files")
def test_a_list_inside_artifactory_is_fetched_with_the_credentials(
    cli: Cli, fake: FakeArtifactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.top_packages = ["app"]
    fake.token = "secret"  # noqa: S105
    cli.configure("top = 1", top_packages=TOP_PACKAGES_INSIDE)
    result = cli("run")
    assert result.exit_code == 2
    assert "(HTTP 401)" in result.stderr
    monkeypatch.setenv("ARTIFACTORY_TOKEN", "secret")
    assert "Warmed 3 files" in cli("run").stdout


@pytest.mark.usefixtures("files")
def test_rejected_credentials_are_an_error(cli: Cli, fake: FakeArtifactory) -> None:
    fake.token = "secret"  # noqa: S105
    for command in ("plan", "run", "probe"):
        result = cli(command)
        assert result.exit_code == 2
        assert "Error: Artifactory rejected the credentials" in result.stderr


def test_an_artifactory_that_cannot_be_reached_is_an_error(
    cli: Cli, fake: FakeArtifactory
) -> None:
    fake.down = True
    names = [f"p{number}" for number in range(8)]
    cli.configure(f"projects = {names}")
    for command in ("plan", "run", "probe"):
        result = cli(command)
        assert result.exit_code == 2
        assert "Error: Artifactory does not serve its index" in result.stderr
        assert "ConnectError" in result.stderr


@pytest.mark.usefixtures("files")
def test_a_connection_lost_outside_a_download_is_an_error(
    cli: Cli, fake: FakeArtifactory
) -> None:
    fake.unreachable = "/api/storage/"
    result = cli("probe")
    assert result.exit_code == 2
    assert "Error: cannot talk to Artifactory: ConnectError" in result.stderr


def test_a_missing_certificate_bundle_is_an_error(cli: Cli) -> None:
    cli.configure('projects = ["app"]', artifactory='ca_bundle = "ca.pem"')
    result = cli("run")
    assert result.exit_code == 2
    assert "Error: cannot use artifactory.ca_bundle" in result.stderr
    assert "ca.pem" in result.stderr


def test_an_interrupted_run_says_that_nothing_is_lost(
    cli: Cli, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def interrupted(*_: object, **__: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr("artiwarm.commands.run", interrupted)
    result = cli("run")
    assert result.exit_code == 130
    assert "Interrupted. Everything cached so far is recorded." in result.stderr


@pytest.mark.usefixtures("files")
def test_a_second_run_at_the_same_time_is_refused(cli: Cli) -> None:
    lock = FileLock(cli.state.with_name("artiwarm.sqlite3.lock"))
    with lock:
        result = cli("run")
        assert result.exit_code == 2
        assert "Error: another artiwarm run is using" in result.stderr
        # Looking is allowed meanwhile.
        assert cli("plan").exit_code == 0
        assert cli("status").exit_code == 0
    assert cli("run").exit_code == 0


def test_probe_confirms_that_a_head_request_is_enough(
    cli: Cli, fake: FakeArtifactory, files: list[Upstream]
) -> None:
    result = cli("probe")
    assert result.exit_code == 0
    assert cells(result, "a HEAD request")[2:] == ["yes", "file cached"]
    assert "Runs will use a HEAD request." in result.stdout
    assert len(fake.cached) == 1
    assert "A HEAD request: works" in cli("status").stdout
    assert "Warmed 2 files" in cli("run").stdout
    assert len(fake.cached) == len(files)


def test_probe_finds_the_cheapest_method_and_runs_use_it(
    cli: Cli, fake: FakeArtifactory
) -> None:
    fake.caching = {Method.RANGE, Method.STREAM}
    cli.configure(f"projects = {big_files(fake, 6)}")
    result = cli("probe")
    assert result.exit_code == 0
    assert "Runs will use a one-byte range request." in result.stdout
    assert "This is kept in artiwarm.sqlite3." in result.stdout
    assert "overrides" not in result.stdout

    result = cli("status")
    assert "A HEAD request: does not work" in result.stdout
    assert "The sync download API: does not work" in result.stdout
    assert "A one-byte range request: works" in result.stdout

    result = cli("run")
    assert "Warmed 4 files (4.0 MiB); 4 B of file content came" in result.stdout
    assert "Already cached: 2." in result.stdout


def test_probe_can_test_every_method(cli: Cli, fake: FakeArtifactory) -> None:
    fake.caching = set(Method)
    # Where a HEAD request caches the file, only the index can tell the sizes.
    fake.json_index = True
    cli.configure(f"projects = {big_files(fake, 6)}", artifactory='method = "stream"')
    result = cli("probe", "--all")
    assert result.exit_code == 0
    assert [cells(result, label)[2] for label in LABELS.values()] == ["yes"] * 5
    assert "Runs will use a HEAD request." in result.stdout
    assert "But artifactory.method = stream overrides it." in result.stdout


def test_probe_says_when_there_is_nothing_to_test_with(
    cli: Cli, fake: FakeArtifactory, files: list[Upstream]
) -> None:
    for file in files:
        fake.store(file)
    result = cli("probe")
    assert result.exit_code == 1
    assert "nothing was left to test the others with" in result.stdout


def test_probe_says_when_nothing_ever_reaches_the_cache(
    cli: Cli, fake: FakeArtifactory
) -> None:
    fake.caching = set()
    cli.configure(f"projects = {big_files(fake, 6)}")
    result = cli("probe")
    assert result.exit_code == 1
    assert f"Not even a full download put a file into {CACHE}." in result.stdout
