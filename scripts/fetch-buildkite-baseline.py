"""Fetch an upstream baseline from Buildkite instead of spending GPU hours.

CliMA's `climaatmos-end-to-end-performance` pipeline runs the flagship AMIP on
every push to main, so the number this project would otherwise reserve a GPU to
produce has usually already been produced. This harvests it: find the build, pin
what identified it, download the artifacts, cache them in Git.

HARVEST ONLY. It never creates a build. A build is compute someone else's
pipeline decided to spend; this only reads what already ran, which is why it
needs no write scope on the token.

WHAT THIS NUMBER IS, AND IS NOT. It is a SENTINEL: the same lane measured twice
says how far main itself has moved, which is what tells us a local baseline has
gone stale and by how much. `scripts/upstream-drift.py` says the code moved;
this says the number did. It is NOT the other half of a comparison against our
treated arm, because the lane runs a different timestep from this project's
benchmark config -- pairing them would measure dt rather than any treatment.

The timestep is not taken on trust. SYPD and walltime per step are both
published, and dt = sypd * 365.25 * walltime_per_step recovers it to three
figures, so `implied_timestep_s` is derived per build and a config change
upstream shows up as that field moving rather than as a silent re-baseline.
Measured 2026-11-30 over six builds spanning three weeks: 30.0 s on every one.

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

The token comes from the environment and from nowhere else. `BUILDKITE_API_TOKEN`
is the canonical name because that is what Buildkite's own `bk` CLI reads --
verified 2026-11-30, with no config file and no `bk configure` -- so one
variable serves both this script and `bk`. `BUILDKITE_PAT` is still accepted,
and can be dropped once nothing sets it. The vendored client's own `load_token`
would also consult a `.env` file; this never calls it and reads the variable
directly, so no credential file is opened. Run it as:

    BUILDKITE_API_TOKEN=... calkit xenv -n py -- python scripts/fetch-buildkite-baseline.py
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
DEFAULT_ARTIFACTS = ["*sypd.txt", "*walltime_per_step.txt"]
# The variables that make two builds at one commit different experiments.
IDENTITY_ENV = ("UPSTREAM_PACKAGES", "COUPLER_COMMIT", "CLIMACOMMS_DEVICE")
# The config the lane runs, which is what makes its dt different from ours.
IDENTITY_CONFIG_ENV = ("CONFIG_PATH", "BENCHMARK_CONFIG_PATH")


def toolchain(build: dict) -> str | None:
    """The Julia module the build's agents loaded, from their own metadata.

    This is identity, not trivia: the 2026-11 migration to
    `climacommon/2026_11_06-1.13.3` moved this lane's step cost by a factor of
    25 for three days. It is on the agent rather than in the build env, so a
    check that reads only `env` cannot see the largest excursion in the series.
    """
    found = set()
    for job in build.get("jobs") or []:
        for item in ((job.get("agent") or {}).get("meta_data") or []):
            if item.startswith("modules="):
                found.add(item.split("=", 1)[1])
    if not found:
        return None
    return "+".join(sorted(found))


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
    ap.add_argument("--max-builds", type=int, default=100)
    ap.add_argument(
        "--since",
        default=None,
        help="YYYY-MM-DD; report how far main's own number moved since then.",
    )
    ap.add_argument(
        "--require-token",
        action="store_true",
        help="Fail without a token instead of leaving the cached record.",
    )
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
        "config": {k: env[k] for k in IDENTITY_CONFIG_ENV if k in env},
        "toolchain": toolchain(build),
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


def implied_timestep(files: dict):
    """The lane's dt, recovered from the two figures it publishes.

    sypd = 86400 / (steps_per_simulated_year * walltime_per_step), and
    steps_per_simulated_year = 365.25 * 86400 / dt, so dt falls out. A lane
    whose config changes underneath us moves this field instead of moving SYPD
    for no stated reason.
    """
    by_name = {os.path.basename(k): v.get("value") for k, v in files.items()}
    sypd, wps = by_name.get("sypd.txt"), by_name.get("walltime_per_step.txt")
    if not sypd or not wps:
        return None
    return round(sypd * 365.25 * wps, 2)


def series(builds: list) -> list:
    """Every listed build as one row, for free: the list call already ran.

    `baseline_sypd` is build meta_data, which outlives the artifacts -- those
    are kept 30 days, while the build record is kept for months. So the history
    stays readable long after the bytes it came from are gone.
    """
    rows = []
    for build in builds:
        md = build.get("meta_data") or {}
        sypd = md.get("baseline_sypd")
        try:
            sypd = float(sypd) if sypd is not None else None
        except ValueError:
            sypd = None
        rows.append({
            "number": build.get("number"),
            "commit": (build.get("commit") or "")[:9],
            "finished_at": (build.get("finished_at") or "")[:10],
            "state": build.get("state"),
            "sypd": sypd,
            "toolchain": toolchain(build),
        })
    return sorted(rows, key=lambda r: -(r["number"] or 0))


def series_stats(rows: list, latest: dict, since: str | None) -> dict:
    """What the series says about main's own number, with its outliers named.

    Never averages across an excursion silently. The lane's history contains a
    25x one (the Julia 1.13 migration window, 2026-11-07 to 2026-11-10), so a
    mean over "recent passed builds" would be meaningless and a reader has to
    be told the span contains it rather than shown a tidy number.
    """
    passed = [r for r in rows if r["state"] == "passed" and r["sypd"]]
    out = {"passed_in_series": len(passed), "builds_in_series": len(rows)}
    if not passed:
        return out
    ordered = sorted(passed, key=lambda r: r["sypd"])
    median = ordered[len(ordered) // 2]["sypd"]
    out["median_sypd"] = median
    # An order-of-magnitude move is not a performance change; name those builds
    # rather than letting them into any aggregate.
    is_excursion = lambda r: r["sypd"] < median / 5 or r["sypd"] > median * 5
    out["excursions"] = [
        {k: r[k] for k in ("number", "finished_at", "sypd", "toolchain")}
        for r in passed
        if is_excursion(r)
    ]
    # An excursion must not anchor a movement figure either. Excluding them
    # from the median and then letting one be an endpoint read +2651.61% on
    # 2026-11-30, because the oldest build on this toolchain is inside the
    # 2026-11-07 window.
    clean = [r for r in passed if not is_excursion(r)]
    out["excluded_as_excursions"] = len(passed) - len(clean)
    chain = latest.get("toolchain")
    same = [r for r in clean if r["toolchain"] == chain]
    out["toolchain"] = chain
    out["passed_on_current_toolchain"] = len(same)
    if same:
        oldest = min(same, key=lambda r: r["number"])
        newest = max(same, key=lambda r: r["number"])
        out["current_toolchain_first"] = oldest
        out["current_toolchain_latest"] = newest
        if oldest["sypd"]:
            out["moved_pct_on_current_toolchain"] = round(
                100 * (newest["sypd"] - oldest["sypd"]) / oldest["sypd"], 2
            )
    if since:
        after = [r for r in same if r["finished_at"] and r["finished_at"] >= since]
        if after:
            ref = min(after, key=lambda r: r["number"])
            newest = max(same, key=lambda r: r["number"])
            out["since"] = since
            out["reference_build"] = ref
            if ref["sypd"]:
                out["moved_pct_since"] = round(
                    100 * (newest["sypd"] - ref["sypd"]) / ref["sypd"], 2
                )
    return out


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

    ident = identity(build)
    rows = series(builds or [])
    return {
        "status": "ok" if files else ("artifacts_expired" if expired else "no_artifacts"),
        "pipeline": args.pipeline,
        "branch": args.branch,
        "requested_commit": args.commit,
        "artifact_globs": globs,
        "build": ident,
        "implied_timestep_s": implied_timestep(files),
        "artifacts": files,
        "artifacts_expired": expired,
        "artifacts_available": len(arts),
        "series": rows,
        "series_stats": series_stats(rows, ident, args.since),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def load_json(path: str):
    """The record from a previous run, or None if there isn't a readable one."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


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
        print(f"  identity recorded as commit plus env {list(IDENTITY_ENV)},")
        print(f"  the agents' loaded modules, and config {list(IDENTITY_CONFIG_ENV)}")
        print("  plus a per-build SYPD series from the same list call")
        print(f"  writing {args.out} and caching bytes under {args.cache_dir}/")
        print("\nNo network touched. Set BUILDKITE_API_TOKEN and drop --dry-run to run it.")
        return 0

    # Deliberately not bk.load_token(): that loads a .env file as well. The
    # token is taken from the process environment and nowhere else.
    # BUILDKITE_API_TOKEN is what `bk` itself reads, so it is the canonical
    # name here too; BUILDKITE_PAT is the older one this repo used.
    token = os.getenv("BUILDKITE_API_TOKEN") or os.getenv("BUILDKITE_PAT")
    if not token:
        advice = (
            "No Buildkite token. Set BUILDKITE_API_TOKEN in the environment for\n"
            "one command, e.g.\n\n"
            "  BUILDKITE_API_TOKEN=... calkit xenv -n py --no-check -- \\\n"
            "      python scripts/fetch-buildkite-baseline.py\n\n"
            "Use --dry-run to see the requests it would make without a token."
        )
        if args.require_token:
            print(advice, file=sys.stderr)
            return 2
        # As a pipeline stage this must not fail for someone who has no token:
        # the figure is cached in Git, so a fetch REFRESHES the record and is
        # not what makes it citable. An existing record is left untouched
        # rather than overwritten with a no-token one.
        if os.path.exists(args.out):
            print(f"No Buildkite token; leaving {args.out} as fetched "
                  f"{(load_json(args.out) or {}).get('fetched_at', 'earlier')}.")
            print(advice, file=sys.stderr)
            return 0
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({
                "status": "no_token",
                "pipeline": args.pipeline,
                "branch": args.branch,
                "fetched_at": None,
            }, f, indent=2, sort_keys=True)
        print(f"No Buildkite token; wrote {args.out} with status no_token.")
        print(advice, file=sys.stderr)
        return 0
    result = harvest(args, token)

    result["unchanged_since_last_fetch"] = unchanged(load_json(args.out), result)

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
        print(f"  toolchain: {build.get('toolchain')}")
    if result.get("implied_timestep_s"):
        print(f"  implied dt: {result['implied_timestep_s']} s "
              "(from sypd x 365.25 x walltime_per_step)")
    st = result.get("series_stats") or {}
    if st.get("passed_in_series"):
        print(f"  series: {st['passed_in_series']} passed of "
              f"{st['builds_in_series']} builds, median {st.get('median_sypd')}")
        if st.get("moved_pct_on_current_toolchain") is not None:
            print(f"  main moved {st['moved_pct_on_current_toolchain']:+.2f}% "
                  f"on {st.get('toolchain')} "
                  f"(build {st['current_toolchain_first']['number']} -> "
                  f"{st['current_toolchain_latest']['number']}, "
                  f"{st.get('excluded_as_excursions', 0)} excursions excluded)")
        if st.get("moved_pct_since") is not None:
            print(f"  main moved {st['moved_pct_since']:+.2f}% since "
                  f"{st.get('since')} (reference build "
                  f"{st['reference_build']['number']} at "
                  f"{st['reference_build']['sypd']:.5f})")
        for exc in st.get("excursions") or []:
            print(f"  EXCURSION: build {exc['number']} on {exc['finished_at']} "
                  f"read {exc['sypd']} ({exc['toolchain']})")
    for path, art in (result.get("artifacts") or {}).items():
        print(f"  {path} -> {art['cached_as']} ({art['bytes']} B, value={art['value']})")
    for path in result.get("artifacts_expired") or []:
        print(f"  EXPIRED (past Buildkite retention): {path}")
    return 0 if result["status"] in ("ok", "artifacts_expired") else 1


if __name__ == "__main__":
    raise SystemExit(main())
