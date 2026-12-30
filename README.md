<!--
SPDX-FileCopyrightText: 2026 warm butts
SPDX-License-Identifier: MPL-2.0
-->

# butt-warmer

`artiwarm` warms the PyPI pull-through cache of a JFrog Artifactory server.

You name the packages, Python versions and platforms that matter to you. It works
out which files `pip install` would download for them, dependencies included, and
makes Artifactory fetch every one that its cache does not hold yet. It starts with
the most useful files and stops at a limit you set, so the cache grows a bit with
every run. With the limits switched off, one run caches all of it.

It is an ordinary Artifactory client. It needs no admin rights, changes no setting
on the server and depends on no paid feature. If `pip install` through your
Artifactory can fetch a package that nobody has installed before, `artiwarm` can
warm it the same way: without a login where pip needs none, and with the same
login where pip needs one.

## Quick start

It needs Python 3.11 or newer.

```console
$ git clone https://github.com/ghykk/butt-warmer && cd butt-warmer
$ uv tool install .                         # or: pipx install .
$ cp artiwarm.example.toml artiwarm.toml    # set url, repo and tiers

$ artiwarm plan      # what the next runs would cache; fetches no package
$ artiwarm run       # cache what is missing, up to the limits
$ artiwarm status    # totals per tier and the latest failures
$ artiwarm probe     # optional: test which requests make this server cache a file
```

No login is needed where `pip install` works through your Artifactory without
one: `artiwarm` is then anonymous too, and there is nothing to set. Only where pip
has to log in, give `artiwarm` the same login before you run it, in
`ARTIFACTORY_TOKEN`, or in `ARTIFACTORY_USER` and `ARTIFACTORY_PASSWORD`.

Then schedule `artiwarm run`, for example every night. A run only does what is
still missing, and two runs never work on the same state file at once.

## How a file gets into the cache

Artifactory caches a file when a client asks for it, and it is enough to ask with
a `HEAD` request: Artifactory fetches the whole file and keeps it, and only headers
come back to the machine that asked. On the Artifactory this tool was written for,
that holds for wheels and for source distributions alike. So `artiwarm` asks for
every file with a `HEAD` request first.

JFrog does not document that, and another version or a proxy in front may answer
differently. So the tool checks every file, and has costlier requests to fall back
on:

| Method   | Request                                                   | What comes back to this machine |
| -------- | --------------------------------------------------------- | ------------------------------- |
| `head`   | `HEAD` on the file                                        | nothing                         |
| `sync`   | `GET /api/download/<repo>/<path>?content=progress`        | a progress mark per MiB         |
| `range`  | `GET` with `Range: bytes=0-0`                             | one byte                        |
| `abort`  | `GET`, closed as soon as the response headers are in      | the headers                     |
| `stream` | `GET`, read to the end and thrown away                    | the whole file                  |

- After every request it looks for the file in the cache repository, through the
  storage API or, where that is refused, with a `HEAD` on the cache path. Neither
  makes Artifactory fetch anything. A file only counts as cached once it is seen
  there, and its SHA-256 has to match the one in the index.
- A file that does not show up is asked for again with the next method in use,
  down to `stream`, which is what `pip install` does.
- `head` is in use until three files in a row did not show up after it and a
  costlier method then got them cached. Only files of up to 8 MiB count, because a
  bigger one may still be on its way when the tool stops waiting, and only
  definite answers count, not the 503 of a busy server. Where `head` has worked
  before, it is then left out for ten minutes and tried again, because the server
  was most likely slow for a while. Where it has never worked, it is ruled out.
- `sync`, `range` and `abort` come into use once they have been seen to work, and
  lose that standing the same way. They are tried out where `head` did not get a
  file cached, on files of 1 to 8 MiB: a smaller file can arrive whole before a
  closed connection is noticed, and a larger one makes a failed try a long wait.
  `sync` is the Artifact Sync Download API, the one of the five that JFrog
  documents for this, as a Pro feature.

What was learned is kept in the state file. `artiwarm probe` tests the methods on
purpose, each on its own uncached file, prints what happened and replaces what was
learned. Use it to see what your server does before the first run, or to give a
method that was ruled out another chance. It stops at the first method that
works, and `--all` makes it go on. Where `head` works and the index gives no
sizes, there is nothing to go on with: the other methods are tested on files of 1
to 8 MiB, and asking for a file's size would fetch the file. `artifactory.method`
in the configuration overrides all of this.

Where nothing but `stream` works, the files travel to the machine running
`artiwarm` and are thrown away there. That costs bandwidth between the two, so run
the tool close to the server. Every run ends by saying how much came down.

An index can offer a wheel's metadata as a small file of its own beside the wheel
(PEP 658). Artifactory does so only where an administrator has turned it on. pip
reads that file first when it resolves, and stops if it cannot be had. So where
the index offers one, `artiwarm` asks for it in full once the wheel is cached, as
pip would. That is a few kilobytes, and whether a `HEAD` request would do for
these files has not been seen. It takes Artifactory's answer as enough and does
not look for that file in the cache. If Artifactory does not serve it, the run
says for how many files, and the wheels count as cached all the same.

## What gets planned

A tier lists packages and targets. A target is a Python version on a platform.
For every package on every target, the plan is what `pip install <package>` would
download there:

- The package, its dependencies and theirs, in versions that fit together. The
  search is [resolvelib](https://github.com/sarugaku/resolvelib), the library pip
  uses, with pip's rules for environment markers, extras, `Requires-Python`,
  pre-releases, yanked files and the choice of wheel. Where the newest releases
  cannot be combined it goes back to older ones, as pip does.
- A source distribution where no wheel fits the target, and then also what
  building it needs. `sdist` changes that.
- With `latest = 3`, the three newest releases of each package, each planned as an
  install of its own.
- A requirements file is planned as one environment: all its lines are resolved
  together. Pinned lock files come out exactly as pinned.
- Where a marker asks for the release of the operating system, which a target
  does not name (`platform_release` or `platform_version`), the install is
  planned once for every release that such markers tell apart, and the plan
  holds the files of all of them. pyobjc is the usual case: each of its
  frameworks is only needed from a certain release of macOS on.

What a file depends on is read from the small metadata file that an index offers
next to a wheel. Where Artifactory does not serve it, the tool reads it from PyPI
directly if this machine can reach PyPI and `pypi.fallback` is on. As a last
resort a run reads the relevant part of the file through Artifactory, which makes
Artifactory cache that file, as the run wants anyway.

Python versions are written `3.12`, `3.12.4` for one exact patch release, or
`3.13t` for a free-threaded build. Platforms are written
`linux-x86_64-glibc2.28`, `linux-aarch64-musl1.2`, `windows-amd64`,
`windows-arm64`, `macos-14-arm64` or `macos-13-x86_64`. A wheel's platform tag is
accepted too: `manylinux_2_28_x86_64`, `win_amd64`, `macosx_14_0_arm64`.

## Growing the cache

Tiers are worked through in the order of the file. Within a tier the requirements
files come first, then the projects you name, then the most-downloaded ones from
the top of that list down. A run stops at whichever limit it reaches first and the
next run carries on from there, so a limit per run puts files off and never leaves
one out. A limit set to 0 is switched off: with `gib_per_run` and `files_per_run`
at 0, a single run goes through everything the tiers select. To widen the cache,
raise `top`, add Python versions or platforms, or add a tier.

```toml
[[tier]]
name      = "core"
pythons   = ["3.12", "3.13"]
platforms = ["linux-x86_64-glibc2.28"]
top       = 1000

[[tier]]
name         = "our-services"
pythons      = ["3.12"]
platforms    = ["linux-x86_64-glibc2.28", "windows-amd64"]
projects     = ["torch", "pandas[excel]", "django>=5,<6"]
requirements = ["locks/service-a.txt"]
```

`top` counts down the list of the 15,000 most-downloaded PyPI projects that
[top-pypi-packages](https://github.com/hugovk/top-pypi-packages) publishes every
month. The list is downloaded when a tier asks for it and kept for 30 days. On a
machine that cannot reach it, download the file elsewhere and point `top_packages`
at it.

## Configuration

`artiwarm.toml` is read from the current directory, or from the path given with
`--config`. Paths inside it are relative to the file.
[`artiwarm.example.toml`](artiwarm.example.toml) has every setting with a comment.

| Setting | Default | Meaning |
| ------- | ------- | ------- |
| `artifactory.url` | required | Base URL, such as `https://artifactory.example.com/artifactory` |
| `artifactory.repo` | required | The PyPI remote repository |
| `artifactory.cache_repo` | `<repo>-cache` | Where Artifactory keeps what that repository fetched |
| `artifactory.method` | `auto` | `auto`, or one of the five methods to use and nothing else |
| `artifactory.ca_bundle` | none | Certificates to trust on top of the system's trust store |
| `artifactory.warm_timeout_seconds` | 1800 | Longest wait for Artifactory to fetch one file |
| `pypi.fallback` | `true` | Read dependency metadata from PyPI when Artifactory does not serve it |
| `pypi.url`, `pypi.files_url` | PyPI's | Where that metadata is read from |
| `limits.gib_per_run` | 50 | Stop a run after this much newly cached data; 0 is no limit |
| `limits.files_per_run` | 5000 | Stop a run after this many fetched files; 0 is no limit |
| `limits.minutes_per_run` | 0 | Stop a run after this long; 0 is no limit |
| `limits.max_file_gib` | 0 | Leave out larger files, where the index gives sizes; 0 is no limit |
| `limits.downloads` | 4 | Files that Artifactory fetches at the same time |
| `limits.lookups` | 12 | Index and metadata requests at the same time |
| `limits.recheck_days` | 14 | How long a file recorded as cached goes unchecked |
| `exclude` | none | Projects never to cache, not even as dependencies |
| `state` | `artiwarm.sqlite3` | Where the tool keeps what it knows |
| `top_packages` | the published list | URL or file of the most-downloaded projects |

A tier has `name`, `pythons`, `platforms`, and at least one of `top`, `projects`
and `requirements`. `latest` defaults to 1. `sdist` is `fallback` (only where no
wheel fits, the default), `never` or `always`.

A requirements file may be the output of `pip freeze`, `pip-compile` or
`uv pip compile`, hashes included. Lines that are not requirements by name, such
as `-r other.txt`, `-e .`, an index option or a direct URL, are skipped with a
warning.

Credentials are optional. With none the tool is anonymous, and that is all it
takes where `pip install` works through your Artifactory without a login. Where
pip logs in, give the same login through the environment, never in the file:
`ARTIFACTORY_TOKEN`, or `ARTIFACTORY_USER` with `ARTIFACTORY_PASSWORD`. They are
sent to the server in `artifactory.url` and to no other: not to PyPI, not along a
redirect to another host, and not to a server that an index page names. A file
whose address is on another server is not asked for at all.

Proxy settings are taken from the usual `HTTPS_PROXY` and `NO_PROXY` variables.
Certificates are checked against the operating system's trust store, so a company
CA that the system trusts needs no setting.

## What a run leaves behind

The state file is an SQLite database next to the configuration. It holds what is
cached and since when, what failed and when it is due again, which methods work,
and the dependency metadata that was read. A `.lock` file beside it keeps a second
run out while one is going. A failed file is tried again after six hours, then
after twice as long each time, up to 14 days. Deleting the state file loses
nothing that matters: the next run asks Artifactory, finds what is cached and
records it again.

| Exit status | Meaning |
| ----------- | ------- |
| 0 | Done, or stopped at a limit |
| 1 | A file failed and `--strict` was given, or the run gave up after 25 failures in a row, or `probe` found no method that works |
| 2 | Wrong configuration or usage, rejected credentials, an Artifactory or a state file that cannot be used, or another run in progress |
| 130 | Interrupted. Everything cached up to then is recorded |

## Limits worth knowing

- The tests run against an Artifactory that is simulated in memory, and against a
  plain server on the same machine for what each request does on the wire. They
  do not run against a real Artifactory. That a `HEAD` request is enough was seen
  on one real server. What yours does with each method is what `probe` reports.
- The tool needs what `pip install` needs, as the anonymous user or as the account
  it logs in with: to read the repository and to make it cache new files, which
  Artifactory calls the Deploy/Cache permission. It also has to see the cache
  repository, which ordinary read access covers.
- A file that a policy refuses (HTTP 403, as curation or Xray do) is recorded as
  failed and retried later. Nothing gets around it.
- Artifactory's HTML index pages carry no file sizes. `plan` then shows the size
  as unknown, and a run learns each size from the answer to the very request
  that makes Artifactory fetch the file, which is a `HEAD` request unless you
  set another method. So `gib_per_run` stops such a run once the limit is
  passed, not before, and `max_file_gib` cannot keep a file out: the run says
  how many files over the limit it asked for. Both limits hold where the index
  gives sizes. According to JFrog that takes the Simple JSON Format, which an
  administrator can turn on from Artifactory 7.132. They also hold where a
  `HEAD` request was seen to fetch nothing, since the tool then asks for the
  size first.
- The plan holds what installing each package needs today. A project of yours that
  pins an older version of a dependency is only covered through its own
  requirements file.
- `artifactory.repo` is meant to be the remote repository. A virtual repository
  should work as long as `cache_repo` names the cache of the remote repository
  behind it, but that is untested.
- Where the requirements of an install cannot all be met on a target, pip stops
  with an error. The plan then holds, for each requirement, the newest release
  that it allows and that installs on the target, and the same for what those
  releases require, so that at least those are cached. That can be two releases
  of one project, and none of a project where no release will do. The run
  counts the install.
- The same goes for a search that finds no answer within 10,000 rounds. pip
  allows 200,000, so it may still find one there. A search that has to go back
  over about 500 releases of one project can end that way after 1,000 rounds,
  because the resolver that pip uses as well then starts over from a point
  that it cannot go back from.
- A project whose index page could not be read is missing from the plan, and
  the run counts it. What depends on it is planned as if the project were
  there. A project that Artifactory does not have is counted with them, but
  for it the plan is what pip does without the project: an older release that
  does not need it, or the newest of each as above.
- What building a source distribution needs is read from its `pyproject.toml`.
  The tool reads up to 32 MiB of an sdist and up to 8 MiB of one file in it.
  Where the `pyproject.toml` may lie beyond that, setuptools is assumed, the
  run counts the sdist, and the next run reads it again. Where the `PKG-INFO`
  lies beyond that and the release has no wheel, the sdist counts as
  unreadable, and setuptools is assumed whatever its `pyproject.toml` says.
- Of a tar sdist that is compressed in more than one stream, or written without
  its end block, only the first stream counts as seen, with the same
  consequence. An sdist in lzip format cannot be read at all. It counts as
  unreadable, or, where the release has a wheel that says what it needs, as
  one whose build requirements could not be read. PyPI has none of these.
- An sdist made to be costly to unpack, a few kilobytes that claim gigabytes,
  takes about three times the claimed size in memory, and a time that grows
  with the square of it: half a minute for 40 MiB on one machine. Until it is
  read, no file of the packages after it is planned.
- pip compares the versions of a requirement written with `===` letter by
  letter. Here the files of a release count as one version however their names
  write it. So where one page writes a version in two ways, the plan for such
  a requirement can differ from what pip installs.
- An install whose markers ask for the release of the operating system is
  planned on 32 releases at the most, for each patch release of Python that a
  target stands for. The search for one more release is also given up where the
  markers compare with more texts than it may try: from about eighty on, fewer
  where they are long. Either way the install is planned on the releases found
  so far and counted at the end of the run, as "installs whose markers may tell
  more releases of the operating system apart than were planned". The releases
  that are tried come from the texts in the markers: each text, the text with
  `.1` appended, one below them all and one above them all. What only some other
  release would get is not planned. Examples of such a release: one between two
  texts that are closer together than that (above `20.0` and below `20.0.1`),
  one behind a range such as `== "23.*"` or `~= "23.0"` and before a later text,
  one of several that a single text lists (`11` for
  `platform_release in "10 11"`), and one whose name holds two texts that
  markers look for in it (`"el8" in platform_release` and
  `"x86_64" in platform_release`).

## Development

```console
$ uv sync
$ uv run ruff check
$ uv run ruff format --check
$ uv run deptry src
$ uv run pyrefly check
$ uv run coverage run -m pytest
$ uv run reuse lint
```

GitHub Actions runs the same on every pull request, on Linux, Windows and macOS.

## Licence

This Source Code Form is subject to the terms of the Mozilla Public License,
v. 2.0. If a copy of the MPL was not distributed with this file, You can obtain
one at <https://mozilla.org/MPL/2.0/>.
