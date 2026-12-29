"""Command line interface."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import __version__
from .artifactory import Artifactory, Fatal
from packaging.requirements import InvalidRequirement, Requirement

from .config import GIB, Config, ConfigError, Tier, load
from .plan import Planner
from .state import Locked, State
from .warm import LABELS, METHODS, Warmer, human, try_method

log = logging.getLogger("artiwarm")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="artiwarm", description="Warm an Artifactory PyPI pull-through cache with a chosen subset of PyPI.")
    ap.add_argument("-c", "--config", type=Path, default=Path("artiwarm.toml"))
    ap.add_argument("-v", "--verbose", action="store_true", help="log every file")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("probe", help="test which warming methods your Artifactory supports (caches up to 3 small files)")
    p.add_argument("--project", default="", help="test with files of this project (default: the first small uncached files in the plan)")
    p.add_argument("--max-mib", type=float, default=5, help="largest file to test with")

    p = sub.add_parser("plan", help="show what the next run would cache, without changing anything")
    p.add_argument("--tier", action="append", help="only this tier (repeatable)")
    p.add_argument("--list", action="store_true", help="print every file")

    p = sub.add_parser("run", help="cache what is missing, within the limits")
    p.add_argument("--tier", action="append", help="only this tier (repeatable)")
    p.add_argument("--strict", action="store_true", help="exit with status 1 if any file failed")

    sub.add_parser("status", help="summarise the state file")

    p = sub.add_parser("manifest", help="list cached files, for example to export them to the airgapped side")
    p.add_argument("--since", default="", help="only files first cached since then: a date (2026-12-01) or days (7d)")
    p.add_argument("--format", choices=("paths", "jsonl", "filespec"), default="paths")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    try:
        cfg = load(args.config)
        for w in cfg.warnings:
            log.warning(w)
        state = State(cfg.state, exclusive=args.command in ("run", "probe"))
        try:
            commands = {"probe": cmd_probe, "plan": cmd_plan, "run": cmd_run,
                        "status": cmd_status, "manifest": cmd_manifest}
            return commands[args.command](cfg, state, args)
        finally:
            state.close()
    except InvalidRequirement as e:
        log.error("not a valid requirement: %s", e)
        return 2
    except (ConfigError, Fatal, Locked) as e:
        log.error("%s", e)
        return 2
    except BrokenPipeError:  # output piped into something like `head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        log.error("interrupted; everything cached so far is recorded")
        return 130


def _tiers(cfg: Config, names: list[str] | None):
    if not names:
        return cfg.tiers
    known = {t.name: t for t in cfg.tiers}
    if missing := [n for n in names if n not in known]:
        raise ConfigError(f"no such tier: {', '.join(missing)} (have: {', '.join(known)})")
    return [known[n] for n in names]


def _items(planner: Planner, tiers):
    seen = set()
    for tier in tiers:
        for item in planner.plan(tier):
            if item.key not in seen:
                seen.add(item.key)
                yield item


def cmd_probe(cfg: Config, state: State, args) -> int:
    art = Artifactory(cfg.artifactory)
    planner = Planner(cfg, art, state)
    tiers = cfg.tiers
    if args.project:
        tiers = [Tier("probe", cfg.tiers[0].targets, [Requirement(args.project)], latest=5, dependencies=False)]

    # One uncached file per method, so that no test can take credit for another's effect.
    # Not too small either: on a tiny file "sent nothing back" cannot be told from "sent it all".
    candidates, examined = [], 0
    with closing(_items(planner, tiers)) as items:
        for item in items:
            if item.size:
                suitable = 100 * 1024 <= item.size <= args.max_mib * 1024**2
            else:  # the index gives no sizes; pure-Python wheels are rarely big
                suitable = item.filename.endswith("-none-any.whl")
            if not suitable:
                continue
            examined += 1
            if art.lookup(item.key) is None:
                candidates.append(item)
            if len(candidates) == len(METHODS) or examined >= 300:
                break
    if not candidates:
        log.error("found no small uncached file to test with; name a project that is not cached yet with --project")
        return 1

    works = []
    for i, method in enumerate(METHODS):
        item = candidates[min(i, len(candidates) - 1)]
        if i >= len(candidates) and art.lookup(item.key) is not None:
            print(f"{LABELS[method]}: not tested, no uncached test file left.")
            continue
        trial = try_method(art, method, item)
        size = human(item.size) if item.size else "size not in index"
        print(f"{LABELS[method]}, tested on {item.filename} ({size}): {trial.verdict}.")
        if trial.cached:
            state.record_cached(item, trial.cached.path, trial.cached.size, trial.cached.sha256, by_tool=True)
        if trial.works_as:
            works.append(trial.works_as)
    if not works:
        print("\nNo method worked, so nothing was stored.")
        return 1
    best = min(works, key=METHODS.index)
    state.set_fact("method", best)
    print(f"\nResult: runs will use method {best!r} (remembered in {cfg.state.name}). "
          f"Cached files sit in {art.cfg.cache_repo} under {art.layout or ''}<hash folders>/<file name>.")
    if cfg.artifactory.method not in ("auto", best):
        print(f"Note: artifactory.method = {cfg.artifactory.method!r} in the config overrides this result.")
    return 0


def cmd_plan(cfg: Config, state: State, args) -> int:
    planner = Planner(cfg, Artifactory(cfg.artifactory), state)
    todo, done, waiting = Counter(), Counter(), Counter()
    todo_bytes, unknown = Counter(), Counter()
    tiers = _tiers(cfg, args.tier)
    for item in _items(planner, tiers):
        reason = state.skip_reason(item.key, cfg.limits.recheck_days)
        if reason == "cached":
            done[item.tier] += 1
        elif reason:
            waiting[item.tier] += 1
        else:
            todo[item.tier] += 1
            todo_bytes[item.tier] += item.size
            unknown[item.tier] += not item.size
            if args.list:
                print(f"{item.tier}\t{item.size}\t{item.filename}")
    out = sys.stderr if args.list else sys.stdout
    print(f"{'tier':<16}{'to cache':>10}{'size':>12}{'cached':>10}{'failed, waiting':>17}", file=out)
    for tier in tiers:
        n = tier.name
        size = human(todo_bytes[n]) + ("+" if unknown[n] else "")
        print(f"{n:<16}{todo[n]:>10}{size:>12}{done[n]:>10}{waiting[n]:>17}", file=out)
    total = sum(todo_bytes.values())
    if total:
        runs = -(-total // int(cfg.limits.gib_per_run * GIB))
        print(f"\nAt {cfg.limits.gib_per_run:g} GiB per run this needs about {runs} run(s). "
              "'cached' counts what the state file knows; files cached by other means are found during a run.", file=out)
    if any(unknown.values()):
        print("'+': the index gave no size for some files (Artifactory's JSON index is off), so the total is a lower bound.", file=out)
    if planner.stats:
        print("\nNotes:", file=out)
    _print_stats(planner.stats, out)
    return 0


def cmd_run(cfg: Config, state: State, args) -> int:
    art = Artifactory(cfg.artifactory)
    planner, warmer = Planner(cfg, art, state), Warmer(cfg, art, state)
    started = time.monotonic()
    try:
        warmer.run(_items(planner, _tiers(cfg, args.tier)))
    finally:
        s = warmer.stats
        print(f"Warmed {s['warmed']} files ({human(warmer.warmed_bytes)}) in {time.monotonic() - started:.0f} s; "
              f"{human(warmer.transferred)} of file content came back to this machine.")
        print(f"Already cached: {s['known cached'] + s['found cached']}. Failed: {s['failed']}. "
              f"Left for a later run: {s['left for a later run']}.")
        print(f"Stopped early because {warmer.stop_reason}." if warmer.stop_reason
              else "The whole plan was covered.")
        _print_stats(Counter({k: v for k, v in s.items() if k.startswith(("skipped", "failed earlier"))})
                     + planner.stats, sys.stdout)
    return 1 if args.strict and warmer.stats["failed"] else 0


def cmd_status(cfg: Config, state: State, args) -> int:
    print(f"State file: {cfg.state}\nWarming method: {state.fact('method') or 'not tested yet'}\n")
    print(f"{'tier':<16}{'projects':>10}{'cached':>10}{'size':>12}{'failed':>8}")
    for row in state.summary():
        print(f"{row['tier']:<16}{row['projects']:>10}{row['cached']:>10}{human(row['bytes']):>12}{row['failed']:>8}")
    if failures := state.failures():
        print("\nMost recent failures:")
        for f in failures:
            retry = datetime.fromtimestamp(f["retry_at"]).strftime("%Y-%m-%d %H:%M")
            print(f"  {f['filename']}: {f['error']} (attempt {f['attempts']}, next try after {retry})")
    return 0


def cmd_manifest(cfg: Config, state: State, args) -> int:
    since = 0.0
    if args.since.endswith("d") and args.since[:-1].replace(".", "", 1).isdigit():
        since = (datetime.now(timezone.utc) - timedelta(days=float(args.since[:-1]))).timestamp()
    elif args.since:
        try:
            since = datetime.fromisoformat(args.since).astimezone().timestamp()
        except ValueError:
            raise ConfigError("--since takes a date such as 2026-12-01, or a number of days such as 7d") from None
    rows = state.cached_since(since)
    repo = cfg.artifactory.cache_repo
    if args.format == "filespec":  # for: jf rt download --spec FILE
        json.dump({"files": [{"pattern": f"{repo}/{r['path']}", "flat": "false"} for r in rows]}, sys.stdout, indent=1)
        print()
    for r in rows if args.format != "filespec" else ():
        if args.format == "paths":
            print(f"{repo}/{r['path']}")
        else:
            print(json.dumps({**dict(r), "repo": repo}))
    return 0


def _print_stats(stats: Counter, out) -> None:
    for what, n in stats.items():
        if n:
            print(f"  {what}: {n}", file=out)
