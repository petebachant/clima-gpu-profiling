"""How far each submodule arm has drifted from its upstream main.

The pipeline pins submodule commits; upstream moves daily. Nothing else in
this project says when a pinned arm has fallen behind, so a baseline can go
stale with no signal.

Two choices make the answer usable rather than noisy:

  * The paths come from `calkit.yaml` itself -- every submodule path any stage
    declares as an input -- so the report covers exactly the code the pipeline
    depends on and ignores main's churn elsewhere.
  * Drift is reported as a content diff, not a commit count. CliMA squash
    merges, so a branch whose content IS in main is not an ancestor of it:
    `pb/gpoint-groups` carries #637, which landed as squash 97f93cb9, and
    ancestry therefore reports it as diverged. Commit counts inherit that lie.
"""

import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(REPO_ROOT, "results", "upstream-drift.json")
# Subjects are for reading, not for diffing, so the list is capped.
MAX_SUBJECTS = 12


def git(repo, *args, check=True):
    out = subprocess.run(
        ["git", "-C", os.path.join(REPO_ROOT, repo), *args],
        capture_output=True,
        text=True,
    )
    if check and out.returncode != 0:
        raise RuntimeError(f"git -C {repo} {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout.strip(), out.returncode


def submodule_dirs():
    out, _ = git(".", "config", "--file", ".gitmodules", "--get-regexp", "path")
    return sorted({line.split(" ", 1)[1] for line in out.splitlines() if " " in line})


def declared_paths(subs):
    """Every submodule path any stage declares as an input, grouped by arm.

    Read out of calkit.yaml rather than listed here, so adding a stage input
    widens the report without anyone remembering to.
    """
    import yaml

    with open(os.path.join(REPO_ROOT, "calkit.yaml")) as f:
        cfg = yaml.safe_load(f)
    paths = {s: set() for s in subs}

    def visit(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "inputs" and isinstance(value, list):
                    for item in value:
                        if isinstance(item, str):
                            add(item)
                        elif isinstance(item, dict) and "path" in item:
                            add(item["path"])
                else:
                    visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    def add(path):
        parts = path.split("/")
        if len(parts) > 1 and parts[0] in paths:
            paths[parts[0]].add("/".join(parts[1:]))

    visit(cfg)
    return {s: sorted(p) for s, p in paths.items() if p}


def drift(repo, paths, fetch=True):
    if fetch:
        git(repo, "fetch", "--quiet", "origin", "main", check=False)
    pinned, _ = git(repo, "rev-parse", "HEAD")
    upstream, code = git(repo, "rev-parse", "origin/main", check=False)
    if code != 0:
        return {"error": "no origin/main"}
    ref, _ = git(repo, "rev-parse", "--abbrev-ref", "HEAD", check=False)
    behind, _ = git(repo, "rev-list", "--count", f"{pinned}..{upstream}")
    _, anc = git(repo, "merge-base", "--is-ancestor", pinned, upstream, check=False)
    numstat, _ = git(repo, "diff", "--numstat", pinned, upstream, "--", *paths)
    files, added, removed = 0, 0, 0
    for line in numstat.splitlines():
        cols = line.split("\t")
        if len(cols) != 3:
            continue
        files += 1
        # A binary file's counts are "-", which no sum should swallow.
        added += int(cols[0]) if cols[0].isdigit() else 0
        removed += int(cols[1]) if cols[1].isdigit() else 0
    subjects, _ = git(
        repo,
        "log",
        "--no-merges",
        f"--max-count={MAX_SUBJECTS}",
        "--format=%h %s",
        f"{pinned}..{upstream}",
        "--",
        *paths,
    )
    return {
        "ref": ref,
        "pinned": pinned,
        "upstream": upstream,
        "commits_behind": int(behind),
        "pinned_is_ancestor": anc == 0,
        "declared_paths": paths,
        "files_differing": files,
        "lines_added": added,
        "lines_removed": removed,
        "lines_changed": added + removed,
        "commit_subjects": subjects.splitlines(),
    }


def main():
    fetch = "--no-fetch" not in sys.argv
    subs = submodule_dirs()
    paths = declared_paths(subs)
    arms = {repo: drift(repo, p, fetch=fetch) for repo, p in paths.items()}
    scored = {r: d for r, d in arms.items() if "lines_changed" in d}
    # An arm whose pin is an ancestor of upstream main is STRICTLY behind:
    # every differing line is code it has not got. An arm that is not an
    # ancestor carries its own commits, so its diff mixes our work with
    # upstream's and does not measure how far behind it is.
    behind = {
        r: d
        for r, d in scored.items()
        if d["pinned_is_ancestor"] and d["lines_changed"] > 0
    }
    worst = max(behind, key=lambda r: behind[r]["lines_changed"], default=None)
    out = {
        "fetched": fetch,
        "arms": arms,
        "n_arms": len(arms),
        "n_strictly_behind": len(behind),
        "n_differing": sum(1 for d in scored.values() if d["lines_changed"] > 0),
        "behind_lines_changed": sum(d["lines_changed"] for d in behind.values()),
        "total_lines_differing": sum(d["lines_changed"] for d in scored.values()),
        "most_behind": worst,
        "most_behind_files": behind[worst]["files_differing"] if worst else 0,
        "most_behind_lines": behind[worst]["lines_changed"] if worst else 0,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(f"wrote {OUT_PATH}")
    for repo, d in sorted(arms.items()):
        if "error" in d:
            print(f"  {repo}: {d['error']}")
            continue
        print(
            f"  {repo:20s} {d['commits_behind']:3d} commits behind, "
            f"{d['files_differing']:3d} files, {d['lines_changed']:6d} lines, "
            f"ancestor={d['pinned_is_ancestor']}"
        )


if __name__ == "__main__":
    main()
