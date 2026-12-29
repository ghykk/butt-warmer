import hashlib
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

sys.path.insert(0, str(Path(__file__).parent))
from mock_artifactory import Mock  # noqa: E402

from artiwarm import cli  # noqa: E402
from artiwarm.config import ConfigError, load  # noqa: E402
from artiwarm.index import file_key, parse  # noqa: E402
from artiwarm.plan import select  # noqa: E402
from artiwarm.state import State  # noqa: E402
from artiwarm.targets import Target  # noqa: E402

MIB = 1024**2


def f(filename, size=MIB, rp=None, requires=None, yanked=False):
    digest = hashlib.sha256(filename.encode()).hexdigest()
    d = {"filename": filename, "url": f"https://files.pythonhosted.org/packages/{digest[:2]}/{digest[2:4]}/{digest[4:]}/{filename}",
         "hashes": {"sha256": digest}, "size": size, "yanked": yanked}
    if rp:
        d["requires-python"] = rp
    if requires is not None:
        d["requires"] = requires
    return d


def upstream():
    return {
        "app": [
            f("app-1.0-py3-none-any.whl", requires=["lib>=1"]),
            f("app-2.0-py3-none-any.whl", requires=["lib>=2", "winonly; sys_platform == 'win32'", "extra-dep; extra == 'x'"]),
            f("app-2.0.tar.gz"),
            f("app-3.0rc1-py3-none-any.whl", requires=[]),
        ],
        "lib": [
            f("lib-1.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl", requires=[]),
            f("lib-2.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl", requires=["leaf"]),
            f("lib-2.0-cp312-cp312-manylinux_2_28_x86_64.whl", requires=["leaf"]),
            f("lib-2.0-cp312-cp312-manylinux_2_39_x86_64.whl", requires=["leaf"]),
            f("lib-2.0-cp312-cp312-win_amd64.whl", requires=["leaf"]),
            f("lib-2.0-cp312-cp312-musllinux_1_2_x86_64.whl", requires=["leaf"]),
            f("lib-2.0.tar.gz"),
            f("lib-3.0-cp313-cp313-manylinux_2_28_x86_64.whl", rp=">=3.13", requires=[]),
            f("lib-3.0.tar.gz", rp=">=3.13"),
        ],
        "leaf": [f("leaf-0.9-py2.py3-none-any.whl", requires=[]), f("leaf-1.0.tar.gz"),
                 f("leaf-1.1-py3-none-any.whl", yanked="broken", requires=[])],
        "winonly": [f("winonly-1.0-py3-none-win_amd64.whl", requires=[])],
        "extra-dep": [f("extra_dep-1.0-py3-none-any.whl", requires=[])],
        "big": [f("big-1.0-py3-none-any.whl", size=40 * MIB, requires=[]), f("big-0.9-py3-none-any.whl", size=40 * MIB, requires=[])],
        "small": [f("small-1.0-py3-none-any.whl", size=1000, requires=[])],
    }


@pytest.fixture
def mock(request):
    m = Mock(upstream(), **getattr(request, "param", {})).start()
    yield m
    m.stop()


def write_config(tmp_path, mock, tiers=None, extra="", limits=""):
    tiers = tiers or '[[tier]]\nname = "core"\npythons = ["3.12"]\nplatforms = ["linux-x86_64-glibc2.34"]\nprojects = ["app"]\nlatest = 1\n'
    p = tmp_path / "artiwarm.toml"
    p.write_text(f'[artifactory]\nurl = "{mock.url}"\nrepo = "pypi-remote"\n{extra}\n'
                 f'[pypi]\nfallback = false\n[limits]\n{limits}\n{tiers}')
    return p


def run(cfg, *args):
    return cli.main(["-c", str(cfg), *args])


def names(mock):
    return sorted(v["filename"] for v in mock.cached.values())


# -- pure logic -----------------------------------------------------------------

def test_file_key_is_the_same_for_pypi_and_artifactory():
    a = file_key("https://files.pythonhosted.org/packages/ab/cd/ef01/x-1.0.tar.gz")
    b = file_key("https://art.example/artifactory/api/pypi/pypi-remote/packages/packages/ab/cd/ef01/x-1.0.tar.gz")
    assert a == b == "ab/cd/ef01/x-1.0.tar.gz"


def test_target_rejects_newer_glibc_and_other_platforms():
    rel = parse(__import__("json").dumps({"files": upstream()["lib"]}).encode(), "application/json", "https://x/")
    old = Target("3.12", "linux-x86_64-glibc2.34")
    pick = select(rel, Requirement("lib"), old, 1, "never")[0]
    assert [x.filename for x in pick.files] == ["lib-2.0-cp312-cp312-manylinux_2_28_x86_64.whl"]
    new = Target("3.12", "linux-x86_64-glibc2.39")
    assert select(rel, Requirement("lib"), new, 1, "never")[0].files[0].filename.endswith("2_39_x86_64.whl")
    assert select(rel, Requirement("lib"), Target("3.12", "windows-amd64"), 1, "never")[0].files[0].filename.endswith("win_amd64.whl")
    assert select(rel, Requirement("lib"), Target("3.12", "linux-x86_64-musl1.2"), 1, "never")[0].files[0].filename.endswith("musllinux_1_2_x86_64.whl")
    # 3.13 gets the release that requires it; 3.12 must not.
    assert str(select(rel, Requirement("lib"), Target("3.13", "linux-x86_64-glibc2.34"), 1, "never")[0].version) == "3.0"
    # No wheel for 3.10: sdist as fallback, nothing when sdists are off.
    t310 = Target("3.10", "linux-x86_64-glibc2.34")
    assert select(rel, Requirement("lib"), t310, 1, "fallback")[0].files[0].filename == "lib-2.0.tar.gz"
    assert select(rel, Requirement("lib"), t310, 1, "never") == []


def test_select_skips_prereleases_and_yanked_unless_pinned():
    j = __import__("json")
    t = Target("3.12", "linux-x86_64-glibc2.34")
    app = parse(j.dumps({"files": upstream()["app"]}).encode(), "application/json", "https://x/")
    assert [str(p.version) for p in select(app, Requirement("app"), t, 5, "never")] == ["2.0", "1.0"]
    assert [str(p.version) for p in select(app, Requirement("app==3.0rc1"), t, 5, "never")] == ["3.0rc1"]
    leaf = parse(j.dumps({"files": upstream()["leaf"]}).encode(), "application/json", "https://x/")
    assert str(select(leaf, Requirement("leaf"), t, 1, "fallback")[0].version) == "1.0"
    assert str(select(leaf, Requirement("leaf==1.1"), t, 1, "never")[0].version) == "1.1"


def test_prereleases_are_used_when_nothing_else_installs():
    j = __import__("json")
    t = Target("3.12", "linux-x86_64-glibc2.34")
    files = [f("pre-1.0-cp311-cp311-win_amd64.whl"), f("pre-2.0a1-py3-none-any.whl"), f("pre-2.0.dev1-py3-none-any.whl")]
    rel = parse(j.dumps({"files": files}).encode(), "application/json", "https://x/")
    assert [str(p.version) for p in select(rel, Requirement("pre"), t, 1, "never")] == ["2.0a1"]
    assert select(rel, Requirement("pre<2.0.dev0"), t, 1, "never") == []


def test_free_threaded_and_macos_targets():
    assert Target("3.13t", "macos-14-arm64").wheel_rank(
        __import__("packaging.utils", fromlist=["x"]).parse_wheel_filename("x-1-cp313-cp313t-macosx_11_0_arm64.whl")[3]) is not None
    assert Target("3.13", "macos-14-arm64").wheel_rank(
        __import__("packaging.utils", fromlist=["x"]).parse_wheel_filename("x-1-cp313-cp313t-macosx_11_0_arm64.whl")[3]) is None


def test_config_errors_are_explained(tmp_path, mock):
    bad = write_config(tmp_path, mock, tiers='[[tier]]\npythons = ["3.12"]\nplatforms = ["solaris"]\nprojects = ["app"]\n')
    with pytest.raises(ConfigError, match="unknown platform"):
        load(bad)
    with pytest.raises(ConfigError, match="unknown setting"):
        load(write_config(tmp_path, mock, extra='typo = 1'))
    assert run(bad, "plan") == 2
    for tiers, message in [('[[tier]]\npythons = ["3.12"]\nplatforms = ["windows-amd64"]\ntop = "many"\n', "top must be a whole number"),
                           ('[[tier]]\npythons = "3.12"\nplatforms = ["windows-amd64"]\ntop = 5\n', "pythons must be a list"),
                           ('[[tier]]\npythons = ["3.12"]\nplatforms = ["windows-amd64"]\n', "selects nothing"),
                           ('[[tier]]\npythons = ["3.12"]\nplatforms = ["windows-amd64"]\nprojects = ["a b c"]\n', "tier")]:
        with pytest.raises(ConfigError, match=message):
            load(write_config(tmp_path, mock, tiers=tiers))
    with pytest.raises(ConfigError, match="gib_per_run must be a number"):
        load(write_config(tmp_path, mock, limits='gib_per_run = "lots"'))


def test_bundled_top_list_and_requirements_file(tmp_path, mock):
    (tmp_path / "req.txt").write_text("app==1.0 \\\n  --hash=sha256:abc\n# c\n-e ./local\nlib>=1 ; python_version > '3'\n")
    cfg = load(write_config(tmp_path, mock, tiers='[[tier]]\npythons = ["3.12"]\nplatforms = ["windows-amd64"]\ntop = 3\nrequirements = ["req.txt"]\n'))
    assert [r.name for r in cfg.tiers[0].seeds] == ["app", "lib", "boto3", "packaging", "typing-extensions"]
    assert any("-e ./local" in w for w in cfg.warnings)


# -- end to end against the mock ---------------------------------------------------

def test_run_follows_dependencies_and_markers_without_downloading(tmp_path, mock):
    cfg = write_config(tmp_path, mock)
    assert run(cfg, "run") == 0
    # app 2.0 -> lib>=2 -> leaf. winonly is for another platform, extra-dep needs an extra.
    assert names(mock) == ["app-2.0-py3-none-any.whl", "leaf-1.0.tar.gz", "lib-2.0-cp312-cp312-manylinux_2_28_x86_64.whl"]
    assert mock.sent < 100_000  # the sync API returned no file content
    assert State(tmp_path / "artiwarm.sqlite3").fact("method") == "sync"
    # A second run asks Artifactory for the index only: no storage lookups, no downloads.
    before = len(mock.requests)
    assert run(cfg, "run") == 0
    assert not [r for r in mock.requests[before:] if "/api/storage/" in r[1] or "/api/download/" in r[1]]


def test_extras_and_other_platform(tmp_path, mock):
    cfg = write_config(tmp_path, mock, tiers='[[tier]]\npythons = ["3.12"]\nplatforms = ["windows-amd64"]\nprojects = ["app[x]"]\nlatest = 1\nsdist = "never"\n')
    assert run(cfg, "run") == 0
    # leaf 1.0 has only an sdist, so with sdists off the newest wheel release is taken.
    assert names(mock) == ["app-2.0-py3-none-any.whl", "extra_dep-1.0-py3-none-any.whl", "leaf-0.9-py2.py3-none-any.whl",
                           "lib-2.0-cp312-cp312-win_amd64.whl", "winonly-1.0-py3-none-win_amd64.whl"]


def test_probe_reports_on_every_method(tmp_path, mock, capsys, monkeypatch):
    monkeypatch.setattr("artiwarm.warm.HEAD_PROBE_WAIT", 1)
    cfg = write_config(tmp_path, mock)
    assert run(cfg, "probe") == 0
    out = capsys.readouterr().out
    assert "Sync download API, tested on app-2.0-py3-none-any.whl (1.0 MiB): works" in out
    assert "HEAD does not make this instance cache files" in out
    assert "Plain download, tested on leaf-1.0.tar.gz (1.0 MiB): works" in out
    assert "method 'sync'" in out and "pypi-remote-cache under packages/" in out
    assert len(mock.cached) == 2  # the HEAD test file stayed uncached


@pytest.mark.parametrize("mock", [{"sync_full": True}], indirect=True)
def test_sync_api_that_returns_the_content_counts_as_plain_download(tmp_path, mock, capsys, monkeypatch):
    monkeypatch.setattr("artiwarm.warm.HEAD_PROBE_WAIT", 1)
    assert run(write_config(tmp_path, mock), "probe") == 0
    assert "saves nothing over a plain download" in capsys.readouterr().out
    assert State(tmp_path / "artiwarm.sqlite3").fact("method") == "stream"


@pytest.mark.parametrize("mock", [{"sync_cut": True}], indirect=True)
def test_cut_connection_still_counts_when_the_file_arrived(tmp_path, mock, capsys):
    cfg = write_config(tmp_path, mock, extra='method = "sync"',
                       tiers='[[tier]]\npythons = ["3.12"]\nplatforms = ["linux-x86_64-glibc2.34"]\nprojects = ["small"]\n')
    assert run(cfg, "run", "--strict") == 0
    assert "Warmed 1 files" in capsys.readouterr().out


@pytest.mark.parametrize("mock,expected", [({"sync": False, "head_caches": True}, "head"),
                                           ({"sync": False, "head_caches": False}, "stream")], indirect=["mock"])
def test_method_fallback(tmp_path, mock, expected, monkeypatch):
    monkeypatch.setattr("artiwarm.warm.HEAD_PROBE_WAIT", 1)
    cfg = write_config(tmp_path, mock, tiers='[[tier]]\npythons = ["3.12"]\nplatforms = ["linux-x86_64-glibc2.34"]\nprojects = ["small", "app"]\nlatest = 1\n')
    assert run(cfg, "probe") == 0
    assert State(tmp_path / "artiwarm.sqlite3").fact("method") == expected
    assert run(cfg, "run") == 0
    assert len(mock.cached) == 4
    assert (mock.sent > 2 * MIB) == (expected == "stream")


@pytest.mark.parametrize("mock", [{"json_index": False, "serve_metadata": False}], indirect=True)
def test_html_index_without_sizes_or_metadata(tmp_path, mock):
    cfg = write_config(tmp_path, mock)
    assert run(cfg, "run") == 0
    assert names(mock) == ["app-2.0-py3-none-any.whl"]  # dependencies unknown, and reported
    assert run(cfg, "plan") == 0


def test_size_limit_spreads_work_over_runs(tmp_path, mock, capsys):
    tiers = '[[tier]]\npythons = ["3.12"]\nplatforms = ["linux-x86_64-glibc2.34"]\nprojects = ["big", "app"]\nlatest = 2\n'
    cfg = write_config(tmp_path, mock, tiers=tiers, limits="gib_per_run = 0.05\ndownloads = 1")
    assert run(cfg, "run") == 0
    assert names(mock) == ["big-1.0-py3-none-any.whl"]
    assert "size limit" in capsys.readouterr().out
    assert run(cfg, "run") == 0  # the other 44 MiB fit into the second run
    assert "The whole plan was covered" in capsys.readouterr().out
    assert len(mock.cached) == 6  # big x2, app 2.0 and 1.0, lib 2.0, leaf


@pytest.mark.parametrize("mock", [{"blocked": ["lib-2.0-cp312-cp312-manylinux_2_28_x86_64.whl"]}], indirect=True)
def test_blocked_file_is_recorded_and_not_hammered(tmp_path, mock, capsys):
    cfg = write_config(tmp_path, mock)
    assert run(cfg, "run", "--strict") == 1
    assert "lib-2.0-cp312-cp312-manylinux_2_28_x86_64.whl" not in names(mock)
    assert "leaf-1.0.tar.gz" in names(mock)
    before = len(mock.requests)
    assert run(cfg, "run", "--strict") == 0  # not due for retry
    assert not [r for r in mock.requests[before:] if "lib-2.0" in r[1]]
    run(cfg, "status")
    assert "HTTP 403" in capsys.readouterr().out


def test_files_cached_by_someone_else_are_recognised(tmp_path, mock, capsys):
    cfg = write_config(tmp_path, mock)
    run(cfg, "plan")
    key = next(x["key"] for x in mock.upstream["app"] if x["filename"] == "app-2.0-py3-none-any.whl")
    mock._cache(key)
    capsys.readouterr()
    assert run(cfg, "run") == 0
    out = capsys.readouterr().out
    assert "Warmed 2 files" in out and "Already cached: 1" in out


def test_checksum_mismatch_is_a_failure(tmp_path, mock, capsys):
    cfg = write_config(tmp_path, mock)
    # Artifactory reports a different sha256 than the index promised.
    real = mock._reply
    mock._reply = lambda h, status, body=b"", *a, **k: real(
        h, status, body.replace(b'"sha256": "', b'"sha256": "ff') if b"checksums" in body else body, *a, **k)
    assert run(cfg, "run", "--strict") == 1
    run(cfg, "status")
    assert "checksum mismatch" in capsys.readouterr().out


def test_manifest(tmp_path, mock, capsys):
    cfg = write_config(tmp_path, mock)
    run(cfg, "run")
    capsys.readouterr()
    assert run(cfg, "manifest", "--since", "1d") == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and all(ln.startswith("pypi-remote-cache/packages/") for ln in lines)
    assert run(cfg, "manifest", "--format", "filespec") == 0
    assert len(__import__("json").loads(capsys.readouterr().out)["files"]) == 3


def test_bad_credentials_stop_the_run(tmp_path, mock, monkeypatch):
    orig = mock.handle
    mock.handle = lambda h, m: mock._reply(h, 401)
    assert run(write_config(tmp_path, mock), "run") == 2
    mock.handle = orig
