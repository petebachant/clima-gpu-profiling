"""Fetch an upstream baseline from Buildkite instead of spending GPU hours.

CliMA's `climaatmos-end-to-end-performance` pipeline runs the flagship AMIP on
every push to main, so the number this project would otherwise reserve a GPU to
produce has usually already been produced. This harvests it: find the build, pin
what identified it, download the artifacts, cache them in Git.

HARVEST ONLY. It never creates a build. A build is compute someone else's
pipeline decided to spend; this only reads what already ran, which is why it
needs no write scope on the token.

WHAT THIS NUMBER IS, AND IS NOT. Upstream's flagship runs at dt = 180 s and this
project's benchmark config at 120 s, so a third fewer steps per simulated hour
raises SYPD by about half with nothing running faster. A fetched figure is
therefore NOT the other half of a comparison against our treated arm -- pairing
them would measure the timestep. It is a SENTINEL: the same lane measured twice
says how far main itself has moved, which is what tells us a local baseline has
gone stale and by how much. `scripts/upstream-drift.py` says the code moved;
this says the number did.

IDENTITY IS (commit, env), NEVER commit alone. The pipeline takes an
`UPSTREAM_PACKAGES` variable that substitutes a package branch, so two builds at
one commit can be entirely different experiments -- which is exactly how #639's
ratchet came to be green on a lane that never ran its own change. The cache
records both and refuses to treat a build as a match on the commit alone.

RETENTION OUTLIVES NOTHING. Buildkite keeps artifacts 30 days on Free and Pro,
so a build this cache names will usually outlive the bytes it was read from.
That is why the artifacts are copied into the repo rather than linked, and why
`artifacts_expired` is a state of its own rather than an error: the figure stays
citable, and the cache says the source is gone.

The token comes from `BUILDKITE_PAT` in the environment and from nowhere else.
The vendored client's own `load_token` also consults a `.env` file; this never
calls it, and reads the variable directly, so no credential file is opened.
Run it as:

    BUILDKITE_PAT=... calkit xenv -n py -- python scripts/fetch-buildkite-baseline.py
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vendor import buildkite_api as bk  # noqa: E402

DEFAULT_PIPELINE = "climaatmos-end-to-end-performance"
DEFAULT_ARTIFACTS = ["*sypd.txt"]
# The variables that make two builds at one commit different experiments.
IDENTITY_ENV = ("UPSTREAM_PACKAGES", "COUPLER_COMMIT", "CLIMACOMMS_DEVICE")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pipeline", default=DEFAULT_PIPELINE)
    ap.add_argument("--branch", default="main")
    ap.add_argument(
        "--commit",
        default=None,
        help="Require this commit; without it, the most recent passed build.",
    )
    ap.add_argument(
        "--artifact",
        action="append",
        default=None,
        help="Glob of artifact paths to download; repeatable.",
    )
    ap.add_argument("--out", default="results/upstream-baseline.json")
    ap.add_argument("--cache-dir", default="results/upstream-baseline")
    ap.add_argument("--max-builds", type=int, default=30)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the requests this would make and exit, touching no network.",
    )
    return ap.parse_args(argv)


def identity(build: dict) -> dict:
    env = build.get("env") or {}
    return {
        "number": build.get("number"),
        "commit": build.get("commit"),
        "branch": build.get("branch"),
        "state": build.get("state"),
        "web_url": build.get("web_url"),
        "finished_at": build.get("finished_at"),
        "env": {k: env[k] for k in IDENTITY_ENV if k in env},
        "meta_data": build.get("meta_data") or {},
    }


def pick_build(builds: list, commit: str | None) -> dict | None:
    """The newest passed build, optionally required to be at `commit`.

    Only `passed` counts. A failed build can still have uploaded artifacts, and
    reading a number out of one would be citing a run whose own pipeline says
    it did not work.
    """
    for build in builds:
        if build.get("state") != "passed":
            continue
        if commit and not build.get("commit", "").startswith(commit):
            continue
        return build
    return None


def wanted(artifacts: list, globs: list) -> list:
    out = []
    for art in artifacts:
        path = art.get("path") or ""
        if any(fnmatch.fnmatch(path, g) for g in globs):
            out.append(art)
    return out


def as_number(text: str):
    try:
        return float(text.strip().split()[0])
    except (ValueError, IndexError):
        return None


def harvest(args, token) -> dict:
    builds = bk.list_builds(args.pipeline, token, args.max_builds, args.branch)
    build = pick_build(builds or [], args.commit)
    if build is None:
        return {
            "status": "no_build",
            "pipeline": args.pipeline,
            "branch": args.branch,
            "requested_commit": args.commit,
            "builds_examined": len(builds or []),
        }

    arts = bk.list_artifacts(args.pipeline, build["number"], token) or []
    globs = args.artifact or DEFAULT_ARTIFACTS
    picked = wanted(arts, globs)
    os.makedirs(args.cache_dir, exist_ok=True)

    files, expired = {}, []
    for art in picked:
        data = bk.download_artifact(art.get("download_url", ""), token)
        if data is None:
            expired.append(art.get("path"))
            continue
        name = os.path.basename(art.get("path") or "artifact")
        dest = os.path.join(args.cache_dir, name)
        with open(dest, "wb") as f:
            f.write(data)
        text = data.decode("utf-8", errors="replace") if len(data) < 1 << 16 else ""
        files[art["path"]] = {
            "cached_as": dest,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "value": as_number(text) if text else None,
        }

    return {
        "status": "ok" if files else ("artifacts_expired" if expired else "no_artifacts"),
        "pipeline": args.pipeline,
        "branch": args.branch,
        "requested_commit": args.commit,
        "artifact_globs": globs,
        "build": identity(build),
        "artifacts": files,
        "artifacts_expired": expired,
        "artifacts_available": len(arts),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def unchanged(old: dict, new: dict) -> bool:
    """Whether a re-fetch found the same build with the same artifact bytes."""
    if not old or old.get("status") != new.get("status"):
        return False
    if (old.get("build") or {}).get("number") != (new.get("build") or {}).get("number"):
        return False
    hashes = lambda d: {p: a.get("sha256") for p, a in (d.get("artifacts") or {}).items()}
    return hashes(old) == hashes(new)


def main(argv=None) -> int:
    args = parse_args(argv)
    globs = args.artifact or DEFAULT_ARTIFACTS
    if args.dry_run:
        print(f"GET {bk.BASE}/{args.pipeline}/builds?branch={args.branch}"
              f"&per_page={args.max_builds}")
        print("  then, for the newest passed build:")
        print(f"GET {bk.BASE}/{args.pipeline}/builds/<number>/artifacts")
        print(f"  downloading artifacts matching: {globs}")
        print(f"  identity recorded as commit plus env {list(IDENTITY_ENV)}")
        print(f"  writing {args.out} and caching bytes under {args.cache_dir}/")
        print("\nNo network touched. Set BUILDKITE_PAT and drop --dry-run to run it.")
        return 0

    # Deliberately not bk.load_token(): that loads a .env file as well. The
    # token is taken from the process environment and nowhere else.
    token = os.getenv("BUILDKITE_PAT")
    if not token:
        print(
            "No Buildkite token. Set BUILDKITE_PAT in the environment for one\n"
            "command, e.g.\n\n"
            "  BUILDKITE_PAT=... calkit xenv -n py --no-check -- \\\n"
            "      python scripts/fetch-buildkite-baseline.py\n\n"
            "Use --dry-run to see the requests it would make without a token.",
            file=sys.stderr,
        )
        return 2
    result = harvest(args, token)

    old = None
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                old = json.load(f)
        except (OSError, json.JSONDecodeError):
            old = None
    result["unchanged_since_last_fetch"] = unchanged(old, result)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)

    print(f"wrote {args.out}: {result['status']}")
    build = result.get("build") or {}
    if build:
        print(f"  build {build['number']} at {(build.get('commit') or '')[:8]} "
              f"({build.get('state')}), finished {build.get('finished_at')}")
        if build.get("env"):
            print(f"  identity env: {build['env']}")
    for path, art in (result.get("artifacts") or {}).items():
        print(f"  {path} -> {art['cached_as']} ({art['bytes']} B, value={art['value']})")
    for path in result.get("artifacts_expired") or []:
        print(f"  EXPIRED (past Buildkite retention): {path}")
    return 0 if result["status"] in ("ok", "artifacts_expired") else 1


if __name__ == "__main__":
    raise SystemExit(main())
