# artiwarm

Fills an Artifactory PyPI pull-through cache with a chosen subset of PyPI: the
projects you name or the most-downloaded ones, for the Python versions and
platforms you use, plus their dependencies. It works outwards from the most
useful files and stops at a per-run limit, so the cache grows gradually.

## Quick start

    pip install .                       # Python 3.11+, needs requests and packaging
    cp artiwarm.example.toml artiwarm.toml   # set url, repo, tiers
    export ARTIFACTORY_TOKEN=...        # needs Read and Deploy/Cache on the remote repo

    artiwarm probe      # once: tests how your instance can be told to cache a file
    artiwarm plan       # shows what the next runs would cache, changes nothing
    artiwarm run        # caches what is missing, up to the limits
    artiwarm status     # totals and recent failures

Schedule `artiwarm run` nightly. Each run only does what is still missing.

## How a file gets cached without downloading it

There are three methods. `artiwarm probe` tries each of them on its own small
uncached file, looks in the cache through the storage API afterwards, reports
what each one did, and remembers the cheapest that works.

| method | what it sends | notes |
| --- | --- | --- |
| `sync` | `GET /api/download/<repo>/<path>?content=progress` | JFrog's documented "Artifact Sync Download": Artifactory fetches the file and returns progress marks instead of the content (one byte per MiB here). Documented as requiring Artifactory Pro. |
| `head` | `HEAD` on the file URL | JFrog does not document HEAD as populating the cache, and it is used by build tools as a pure existence check, so expect the probe to say it does not work. If it does work on your version, the tool waits for the file to appear before counting it. |
| `stream` | normal `GET`, body discarded | Always works. Costs bandwidth between this machine and Artifactory only, so run the tool on or near the Artifactory host. |

Whatever the method, a file only counts as cached once the storage API shows it
in `<repo>-cache`, and its SHA-256 there must match the one in the index.

Without a probe, the first uncached file of the first run is used to find the
method. Set `artifactory.method` to force one.

## What gets selected

For every seed (from `top`, `projects` or `requirements`) and every target
(Python version on a platform):

1. Take the newest `latest` releases that satisfy the requirement and whose
   `Requires-Python` admits the target. Pre-releases and yanked files are left
   out unless pinned with `==`.
2. Pick the one wheel pip would pick for that target (same tag ranking, via the
   `packaging` library). If no wheel fits, take the sdist (configurable).
3. Read the wheel's `Requires-Dist`, keep the entries whose markers apply to the
   target, and repeat for each dependency with its newest matching release.

Platform names: `linux-x86_64-glibc2.28`, `linux-aarch64-glibc2.34`,
`linux-x86_64-musl1.2`, `windows-amd64`, `windows-arm64`, `macos-14-arm64`,
`macos-13-x86_64`. Python: `3.12`, or `3.13t` for free-threaded builds.

Limits worth knowing:

- This is not a full resolver. It caches the newest release each requirement
  allows. If two projects constrain a shared dependency differently, pip may
  want an older release that was not cached. Pinned requirements files
  (`pip-compile`, `uv pip compile`, `pip freeze` output) are cached exactly.
- Dependencies are read from wheel metadata files. Artifactory serves those
  only when PEP 658 support is switched on; otherwise the tool reads them from
  pypi.org if `pypi.fallback` allows. If neither is possible, dependencies are
  not followed and the run summary says for how many releases.
- Sizes come from Artifactory's JSON index (7.133+, off by default). Without it
  the plan cannot show sizes up front. The size limit still holds, because the
  real size is counted once each file is cached, but `max_file_gib` cannot
  be applied.
- The popularity list is bundled (15,000 names, from hugovk/top-pypi-packages,
  December 2026). Point `top_packages` at a newer copy of that project's JSON
  to refresh it.

## Running it regularly

- State lives in one SQLite file next to the config. It records what is cached,
  what failed, and dependency metadata. Deleting it is safe: the next run
  re-checks every file against Artifactory, which costs time but no downloads.
- Failures are retried on later runs with growing delays, from 6 hours up to
  14 days. `artiwarm status` lists them with the reason. A 403 usually means a
  security or curation policy refused the file.
- A run stops by itself after 25 failures in a row, and at once on a 401.
- Exit status: 0 normally, 1 with `--strict` when a file failed, 2 for
  configuration or authentication problems.
- Only one `run` at a time per state file (lock file on Linux).
- Planning reads the index of every selected project on each run, so new
  releases are picked up. For 1,000 projects on 6 targets that took about
  40 seconds and 400 MB of memory in testing.

Two Artifactory settings to check on the remote repository:

- "Unused Artifacts Cleanup Period". If it is not 0, Artifactory deletes cached
  files that nobody downloaded for that long, which undoes the warming.
- The account needs Read and Deploy/Cache on the remote repository. Deploy/Cache
  is the permission that lets a user pull new files into the cache.

## Getting files to the airgapped instance

The tool only warms the internet-facing instance. To help with the transfer:

    artiwarm manifest --since 7d                    # repo paths, one per line
    artiwarm manifest --since 2026-12-01 --format jsonl      # with size and sha256
    artiwarm manifest --format filespec > spec.json # for: jf rt download --spec spec.json

## Development

    pip install -e '.[test]' && pytest
    python tests/mock_artifactory.py --port 8081   # fake Artifactory backed by real PyPI

The mock accepts `--no-sync`, `--head-caches` and `--html` to imitate instances
with different capabilities.
