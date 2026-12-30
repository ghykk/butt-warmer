# SPDX-FileCopyrightText: 2026 warm butts
# SPDX-License-Identifier: MPL-2.0

import json
from pathlib import Path
from typing import Final

import pytest

from artiwarm.config import (
    TOP_PACKAGES_URL,
    Config,
    ConfigError,
    Method,
    SdistPolicy,
    parse_top_packages,
    read,
)

ARTIFACTORY = """
[artifactory]
url = "https://artifactory.test/artifactory/"
repo = "pypi-remote"
"""
TIER = """
[[tier]]
name = "base"
pythons = ["3.12"]
platforms = ["linux-x86_64-glibc2.34"]
"""
MINIMAL = ARTIFACTORY + TIER + 'projects = ["requests"]\n'
# The settings that hold an address. Paths are added to all but the last.
BASES: Final = ("artifactory.url", "pypi.url", "pypi.files_url")
ADDRESSES: Final = (*BASES, "top_packages")


def write(folder: Path, text: str = MINIMAL) -> Path:
    path = folder / "artiwarm.toml"
    path.write_text(text, encoding="utf-8")
    return path


def load(folder: Path, text: str = MINIMAL, top: tuple[str, ...] = ()) -> Config:
    return read(write(folder, text)).complete(top)


def addressed(setting: str, address: str) -> str:
    """Return a configuration in which one setting holds an address."""
    written = json.dumps(address)  # escapes what a TOML string cannot hold as it is
    match setting:
        case "artifactory.url":
            return MINIMAL.replace('"https://artifactory.test/artifactory/"', written)
        case "top_packages":
            return f"top_packages = {written}\n{MINIMAL}"
        case _:
            return f"{MINIMAL}[pypi]\n{setting.removeprefix('pypi.')} = {written}\n"


def problem_with(folder: Path, setting: str, address: str) -> str:
    """Return what the tool says about an address that it refuses."""
    with pytest.raises(ConfigError) as error:
        read(write(folder, addressed(setting, address)))
    said = str(error.value)
    assert f"artiwarm.toml: {setting}: Value error, " in said
    return said.partition("Value error, ")[2]


def test_a_minimal_file_gets_the_defaults(tmp_path: Path) -> None:
    draft = read(write(tmp_path))
    assert draft.top is None
    assert not draft.document.wants_top_packages
    assert draft.document.top_packages == TOP_PACKAGES_URL
    cfg = draft.complete(())
    assert cfg.artifactory.url == "https://artifactory.test/artifactory"
    assert cfg.artifactory.cache_repo == "pypi-remote-cache"
    assert cfg.artifactory.method is None
    assert cfg.artifactory.ca_bundle is None
    assert cfg.pypi.fallback
    assert (cfg.limits.gib_per_run, cfg.limits.files_per_run) == (50, 5000)
    assert (cfg.limits.downloads, cfg.limits.lookups) == (4, 12)
    assert cfg.exclude == frozenset()
    assert cfg.state == tmp_path / "artiwarm.sqlite3"
    assert cfg.warnings == ()
    [tier] = cfg.tiers
    assert tier.name == "base"
    assert len(tier.targets) == 1
    assert [str(seed) for seed in tier.seeds] == ["requests"]
    assert tier.requirement_sets == ()
    assert (tier.latest, tier.sdist) == (1, SdistPolicy.FALLBACK)


def test_the_example_file_is_a_valid_configuration() -> None:
    example = Path(__file__).parent.parent / "artiwarm.example.toml"
    draft = read(example)
    cfg = draft.complete([f"project-{number}" for number in range(5000)])
    assert [tier.name for tier in cfg.tiers] == ["core", "our-services", "wide"]
    assert [len(tier.seeds) for tier in cfg.tiers] == [1000, 3, 5000]
    assert cfg.warnings == ()
    # Every setting that the example shows commented out is at its default.
    assert draft.document.top_packages == TOP_PACKAGES_URL
    assert cfg.artifactory.cache_repo == "pypi-remote-cache"


def test_every_setting_can_be_given(tmp_path: Path) -> None:
    text = """
exclude = ["Big_Package", "tensorflow"]
state = "data/state.sqlite3"

[artifactory]
url = "http://localhost:8081/artifactory"
repo = "pypi"
cache_repo = "pypi-remote-cache"
method = "range"
ca_bundle = "corporate.pem"
warm_timeout_seconds = 60

[pypi]
fallback = false
url = "https://mirror.test/simple/"
files_url = "https://mirror.test/packages/"

[limits]
gib_per_run = 0.5
files_per_run = 10
minutes_per_run = 30
max_file_gib = 2
downloads = 2
lookups = 3
recheck_days = 0

[[tier]]
name = "wide"
pythons = ["3.12", "3.13"]
platforms = ["linux-x86_64-glibc2.34", "windows-amd64"]
projects = ["numpy>=2", "requests[socks]"]
latest = 3
sdist = "never"
"""
    cfg = load(tmp_path, text)
    assert cfg.artifactory.cache_repo == "pypi-remote-cache"
    assert cfg.artifactory.method is Method.RANGE
    assert cfg.artifactory.ca_bundle == Path("corporate.pem")
    assert cfg.artifactory.warm_timeout_seconds == 60
    assert not cfg.pypi.fallback
    assert cfg.pypi.url == "https://mirror.test/simple"
    assert cfg.pypi.files_url == "https://mirror.test/packages"
    assert cfg.limits.gib_per_run == 0.5
    assert cfg.limits.recheck_days == 0
    assert cfg.exclude == {"big-package", "tensorflow"}
    assert cfg.state == tmp_path / "data" / "state.sqlite3"
    [tier] = cfg.tiers
    assert len(tier.targets) == 4
    assert [str(seed) for seed in tier.seeds] == ["numpy>=2", "requests[socks]"]
    assert (tier.latest, tier.sdist) == (3, SdistPolicy.NEVER)


def test_every_limit_on_what_a_run_takes_can_be_switched_off(tmp_path: Path) -> None:
    names = ("gib_per_run", "files_per_run", "minutes_per_run", "max_file_gib")
    text = MINIMAL + "[limits]\n" + "".join(f"{name} = 0\n" for name in names)
    limits = load(tmp_path, text).limits
    assert [getattr(limits, name) for name in names] == [0, 0, 0, 0]


@pytest.mark.parametrize(("written", "method"), [("auto", None), ("abort", "abort")])
def test_the_method_can_be_left_to_the_tool_or_fixed(
    tmp_path: Path, written: str, method: Method | None
) -> None:
    text = MINIMAL.replace("[[tier]]", f'method = "{written}"\n[[tier]]')
    assert load(tmp_path, text).artifactory.method == method


def test_a_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        read(tmp_path / "artiwarm.toml")


def test_a_file_that_cannot_be_read_is_reported(tmp_path: Path) -> None:
    # A folder cannot be opened as a file, whoever asks.
    with pytest.raises(ConfigError, match=r"cannot read .+: \w"):
        read(tmp_path)


def test_broken_toml_is_reported_with_the_file_name(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"artiwarm\.toml: \w"):
        read(write(tmp_path, "[artifactory"))


def test_a_file_in_another_encoding_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "artiwarm.toml"
    path.write_text(MINIMAL, encoding="utf-16")
    with pytest.raises(ConfigError, match=r"artiwarm\.toml: not UTF-8 text"):
        read(path)


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (TIER, "artifactory: Field required"),
        (ARTIFACTORY, "tier: Field required"),
        ("tier = []\n" + ARTIFACTORY, "tier: List should have at least 1 item"),
        (MINIMAL + "colour = 1", "tier.0.colour: Extra inputs are not permitted"),
        (MINIMAL + "[limits]\ndownloads = 0", "limits.downloads: Input should be"),
        (MINIMAL + "[limits]\ngib_per_run = -1", "limits.gib_per_run: Input should"),
        (MINIMAL + "[limits]\nfiles_per_run = -1", "limits.files_per_run: Input"),
        (MINIMAL + "[limits]\nspeed = 1", "limits.speed: Extra inputs are not"),
        (MINIMAL + '[pypi]\nfallback = "maybe"', "pypi.fallback: Input should be"),
        (TIER + '[artifactory]\nurl = "https://x.test"', "artifactory.repo: Field"),
        (MINIMAL.replace("pypi-remote", ""), "artifactory.repo: String should have"),
        (
            MINIMAL.replace("[[tier]]", 'method = "magic"\n[[tier]]'),
            "artifactory.method: Value error, must be auto, head, sync, range, ",
        ),
        (MINIMAL.replace("[[tier]]", "method = 5\n[[tier]]"), "artifactory.method: "),
        (MINIMAL.replace('"3.12"', ""), "tier.0.pythons: List should have at least"),
        (MINIMAL + 'sdist = "sometimes"', "tier.0.sdist: Input should be 'never'"),
    ],
)
def test_a_wrong_setting_is_named(tmp_path: Path, text: str, problem: str) -> None:
    with pytest.raises(ConfigError) as error:
        read(write(tmp_path, text))
    assert problem in str(error.value)


@pytest.mark.parametrize("setting", BASES)
@pytest.mark.parametrize(
    "address",
    [
        "ftp://mirror.test/pypi",
        "HTTPS://mirror.test/pypi",
        "mirror.test/pypi",
        "//mirror.test/pypi",
        "",
    ],
)
def test_an_address_starts_with_http_or_https(
    tmp_path: Path, setting: str, address: str
) -> None:
    said = problem_with(tmp_path, setting, address)
    assert said == "must start with https:// or http://"


@pytest.mark.parametrize("setting", ADDRESSES)
@pytest.mark.parametrize(
    ("address", "problem"),
    [
        ("https://mirror.test:notaport/pypi", "must be a URL ("),
        ("https://mirror.test:80:80/pypi", "must be a URL ("),
        ("https://mirror.test/pypi\t", "must be a URL ("),
        ("https://mirror\n.test/pypi", "must be a URL ("),
        ("https://mirror\x00.test/pypi", "must be a URL ("),
        ("https://[::1/pypi", "must be a URL ("),
        ("https://[zz]/pypi", "must be a URL ("),
        ("https://mirror.test\u200b/pypi", "must be a URL ("),
        ("https://xn--zz/pypi", "must be a URL ("),
        ("https://", "must name a server"),
        ("https:///pypi", "must name a server"),
        ("https://:8443/pypi", "must name a server"),
        ("https://mirror.test:0/pypi", "must have a port from 1 to 65535, not 0"),
        (
            "https://mirror.test:65536/pypi",
            "must have a port from 1 to 65535, not 65536",
        ),
        ("https://mirror.test:-1/pypi", "must have a port from 1 to 65535, not -1"),
    ],
)
def test_an_address_that_no_request_can_be_sent_to_is_refused(
    tmp_path: Path, setting: str, address: str, problem: str
) -> None:
    said = problem_with(tmp_path, setting, address)
    assert said.startswith(problem)
    # One line, whatever the address holds.
    assert said.isprintable()


@pytest.mark.parametrize("setting", BASES)
@pytest.mark.parametrize(
    "address",
    [
        "https://mirror.test/pypi?repo=1",
        "https://mirror.test/pypi?",
        "https://mirror.test/pypi#files",
        "https://mirror.test?repo=1",
    ],
)
def test_an_address_that_a_path_cannot_follow_is_refused(
    tmp_path: Path, setting: str, address: str
) -> None:
    said = problem_with(tmp_path, setting, address)
    assert said == "must end with its path, without a ? or # part"


@pytest.mark.parametrize("setting", BASES)
@pytest.mark.parametrize(
    "address",
    [
        "https://mirror.test/../pypi",
        "https://mirror.test/./pypi",
        "https://mirror.test/a/../pypi/",
        "https://mirror.test/pypi/..",
        "https://mirror.test/pypi/.",
    ],
)
def test_an_address_that_the_client_would_shorten_is_refused(
    tmp_path: Path, setting: str, address: str
) -> None:
    said = problem_with(tmp_path, setting, address)
    assert said == "must not have a . or .. part in its path"


@pytest.mark.parametrize("setting", ["repo", "cache_repo"])
@pytest.mark.parametrize(
    "name",
    [
        "pypi\t",
        "py\npi",
        "py\u200bpi",
        "pypi/",
        "api/pypi/pypi",
        "a?b",
        "a#b",
        ".",
        "..",
    ],
)
def test_a_repository_is_given_by_its_name_alone(
    tmp_path: Path, setting: str, name: str
) -> None:
    names = {"repo": "pypi-remote", "cache_repo": "pypi-kept", setting: name}
    lines = "".join(f"{key} = {json.dumps(value)}\n" for key, value in names.items())
    text = MINIMAL.replace('repo = "pypi-remote"\n', lines)
    with pytest.raises(ConfigError) as error:
        read(write(tmp_path, text))
    [line] = str(error.value).splitlines()
    assert line.endswith(
        f"artiwarm.toml: artifactory.{setting}: Value error, "
        "must be the name of a repository and nothing else"
    )


@pytest.mark.parametrize("name", ["pypi-remote", "PyPI_remote.2", "pypi remote", "..a"])
def test_any_other_name_of_a_repository_is_left_alone(
    tmp_path: Path, name: str
) -> None:
    cfg = load(tmp_path, MINIMAL.replace("pypi-remote", name))
    assert (cfg.artifactory.repo, cfg.artifactory.cache_repo) == (name, f"{name}-cache")


@pytest.mark.parametrize("login", ["r3ader:s3cret", "r3ader", ":s3cret", "r3ader:"])
def test_a_login_in_the_address_of_artifactory_is_refused_and_not_repeated(
    tmp_path: Path, login: str
) -> None:
    address = f"https://{login}@artifactory.test/artifactory"
    said = problem_with(tmp_path, "artifactory.url", address)
    assert said.startswith("must not hold a login; give that in the environment, ")
    for variable in ("ARTIFACTORY_TOKEN", "ARTIFACTORY_USER", "ARTIFACTORY_PASSWORD"):
        assert variable in said
    assert "r3ader" not in said
    assert "s3cret" not in said


@pytest.mark.parametrize("setting", BASES)
@pytest.mark.parametrize(
    "address",
    [
        "http://artifactory/artifactory",
        "https://10.0.0.7:8443/artifactory",
        "https://[fd00::7]:8443/artifactory",
        "https://artifactory.test:443/artifactory",
        "https://artifactory.test:65535",
        "https://Artifactory.Test/Artifactory",
        "https://art_factory.test/artifactory",
        "https://b\u00fccher.test/artifactory",
        "https://artifactory.test/a%20b/artifactory",
        "https://artifactory.test/v1..2/.hidden/...",
    ],
)
def test_an_address_is_kept_as_written_without_its_last_slash(
    tmp_path: Path, setting: str, address: str
) -> None:
    cfg = load(tmp_path, addressed(setting, f"{address}/"))
    kept = {
        "artifactory.url": cfg.artifactory.url,
        "pypi.url": cfg.pypi.url,
        "pypi.files_url": cfg.pypi.files_url,
    }
    assert kept[setting] == address


@pytest.mark.parametrize("setting", ["pypi.url", "pypi.files_url"])
def test_a_mirror_of_pypi_may_take_its_login_in_the_address(
    tmp_path: Path, setting: str
) -> None:
    # There is no other place for it, and pip writes it the same way.
    address = "https://r3ader:s3cret@mirror.test/pypi"
    cfg = load(tmp_path, addressed(setting, address))
    assert address in (cfg.pypi.url, cfg.pypi.files_url)


def test_the_address_of_the_list_may_end_with_more_than_a_path(tmp_path: Path) -> None:
    address = "https://lists.test/top.json?raw=1#rows"
    draft = read(write(tmp_path, addressed("top_packages", address)))
    assert draft.document.top_packages == address


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ('"3.12"', '"banana"', "tier 'base': "),
        ('"linux-x86_64-glibc2.34"', '"amiga"', "tier 'base': "),
        ('"requests"', '"not a requirement"', "tier 'base': "),
        ('projects = ["requests"]', "", "tier 'base' selects nothing"),
    ],
)
def test_a_wrong_tier_is_named(
    tmp_path: Path, old: str, new: str, problem: str
) -> None:
    draft = read(write(tmp_path, MINIMAL.replace(old, new)))
    with pytest.raises(ConfigError) as error:
        draft.complete(())
    assert problem in str(error.value)


def test_two_tiers_cannot_share_a_name(tmp_path: Path) -> None:
    draft = read(write(tmp_path, MINIMAL + TIER + 'projects = ["numpy"]'))
    with pytest.raises(ConfigError, match="two tiers have the same name"):
        draft.complete(())


def test_tiers_are_selected_by_name_in_the_order_of_the_file(tmp_path: Path) -> None:
    second = TIER.replace("base", "wide") + 'projects = ["numpy"]\n'
    third = TIER.replace("base", "all") + 'projects = ["scipy"]\n'
    cfg = load(tmp_path, MINIMAL + second + third)
    names = [tier.name for tier in cfg.tiers]
    assert names == ["base", "wide", "all"]
    assert cfg.select(None) == cfg.tiers
    assert cfg.select([]) == cfg.tiers
    assert [tier.name for tier in cfg.select(["all", "base"])] == ["base", "all"]
    with pytest.raises(ConfigError, match="no such tier: narrow, tiny"):
        cfg.select(["wide", "tiny", "narrow"])


REQUIREMENTS = """\
# This file is autogenerated by pip-compile
--index-url https://index.test
-r base.txt
-e .
certifi==2026.11.20 \\
    --hash=sha256:aaaa \\
    --hash=sha256:bbbb
    # via requests
idna==3.20 ; python_version >= "3.8"  # via requests
requests[socks]==2.40.0

internal @ https://internal.test/internal-1.0.tar.gz
"""


def test_a_requirements_file_is_read_as_one_set(tmp_path: Path) -> None:
    (tmp_path / "locks").mkdir()
    (tmp_path / "locks" / "app.txt").write_text(REQUIREMENTS, encoding="utf-8")
    text = ARTIFACTORY + TIER + 'requirements = ["locks/app.txt"]\n'
    cfg = load(tmp_path, text)
    [tier] = cfg.tiers
    assert tier.seeds == ()
    [requirements] = tier.requirement_sets
    assert requirements.name == "app.txt"
    assert [str(requirement) for requirement in requirements.requirements] == [
        "certifi==2026.11.20",
        'idna==3.20; python_version >= "3.8"',
        "requests[socks]==2.40.0",
    ]
    assert cfg.warnings == (
        "app.txt: skipped, not a plain requirement: --index-url https://index.test",
        "app.txt: skipped, not a plain requirement: -r base.txt",
        "app.txt: skipped, not a plain requirement: -e .",
        "app.txt: skipped direct URL: internal",
    )


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_a_requirements_file_is_read_as_windows_tools_write_it(
    tmp_path: Path, encoding: str
) -> None:
    # PowerShell writes "pip freeze > app.txt" as UTF-16 with a mark in front.
    lines = "certifi==2026.11.20\r\nidna==3.20 \\\r\n    --hash=sha256:abc\r\n"
    (tmp_path / "app.txt").write_bytes(lines.encode(encoding))
    cfg = load(tmp_path, ARTIFACTORY + TIER + 'requirements = ["app.txt"]\n')
    [requirements] = cfg.tiers[0].requirement_sets
    assert [str(requirement) for requirement in requirements.requirements] == [
        "certifi==2026.11.20",
        "idna==3.20",
    ]
    assert cfg.warnings == ()


def test_a_requirements_file_that_is_not_text_is_reported(tmp_path: Path) -> None:
    (tmp_path / "app.txt").write_bytes(b"requests\n\xff\xfe\xfd")
    text = ARTIFACTORY + TIER + 'requirements = ["app.txt"]\n'
    with pytest.raises(ConfigError, match=r"tier 'base': .*app\.txt is not text"):
        read(write(tmp_path, text))


def test_a_missing_requirements_file_is_reported(tmp_path: Path) -> None:
    text = ARTIFACTORY + TIER + 'requirements = ["app.txt"]\n'
    with pytest.raises(ConfigError, match=r"tier 'base': cannot read .*app\.txt"):
        read(write(tmp_path, text))


def test_a_requirements_file_without_requirements_is_reported(tmp_path: Path) -> None:
    (tmp_path / "app.txt").write_text("# nothing yet\n-e .\n", encoding="utf-8")
    text = ARTIFACTORY + TIER + 'requirements = ["app.txt"]\n'
    with pytest.raises(ConfigError, match=r"app\.txt contains no requirements"):
        read(write(tmp_path, text))


def test_the_most_downloaded_projects_come_from_a_list(tmp_path: Path) -> None:
    text = ARTIFACTORY + TIER + 'top = 2\nprojects = ["mine"]\n'
    draft = read(write(tmp_path, text))
    # The list is at a URL, so it is for the caller to download.
    assert draft.top is None
    assert draft.document.wants_top_packages
    cfg = draft.complete(["boto3", "urllib3", "botocore"])
    assert [str(seed) for seed in cfg.tiers[0].seeds] == ["mine", "boto3", "urllib3"]
    assert cfg.warnings == ()


def test_a_list_shorter_than_asked_for_is_pointed_out(tmp_path: Path) -> None:
    cfg = load(tmp_path, ARTIFACTORY + TIER + "top = 5\n", top=("boto3",))
    assert [str(seed) for seed in cfg.tiers[0].seeds] == ["boto3"]
    assert cfg.warnings == ("tier 'base': top = 5, but the list has only 1 names",)


@pytest.mark.parametrize(
    "content",
    [
        "# most downloaded first\nboto3\n\n  urllib3  \n",
        '{"rows": [{"project": "boto3", "n": 9}, {"project": "urllib3", "n": 8}]}',
    ],
)
def test_the_list_can_be_a_local_file(tmp_path: Path, content: str) -> None:
    (tmp_path / "top.txt").write_text(content, encoding="utf-8")
    text = 'top_packages = "top.txt"\n' + ARTIFACTORY + TIER + "top = 1\n"
    draft = read(write(tmp_path, text))
    assert draft.top == ("boto3", "urllib3")


def test_a_local_list_is_only_read_when_a_tier_wants_it(tmp_path: Path) -> None:
    draft = read(write(tmp_path, 'top_packages = "missing.txt"\n' + MINIMAL))
    assert draft.top is None


@pytest.mark.parametrize("content", [None, '{"rows": "none"}'])
def test_an_unusable_local_list_is_reported(
    tmp_path: Path, content: str | None
) -> None:
    if content is not None:
        (tmp_path / "top.json").write_text(content, encoding="utf-8")
    text = 'top_packages = "top.json"\n' + ARTIFACTORY + TIER + "top = 1\n"
    with pytest.raises(ConfigError, match=r"cannot read top_packages .*top\.json"):
        read(write(tmp_path, text))


def test_names_are_read_from_json_or_plain_lines() -> None:
    assert parse_top_packages("") == ()
    assert parse_top_packages("a\n#b\n c \n") == ("a", "c")
    assert parse_top_packages(' {"rows": [{"project": "a"}]}') == ("a",)
    with pytest.raises(ValueError, match="rows"):
        parse_top_packages('{"projects": []}')
    with pytest.raises(ValueError, match="name is invalid"):
        parse_top_packages("<!DOCTYPE html>\n<title>Sign in</title>")
    with pytest.raises(ValueError, match="name is invalid"):
        parse_top_packages('{"rows": [{"project": "a b"}]}')
