"""Aggregate the RRTMGP PR-stack ladder into one results file.

Everything the write-up quotes comes from here, including the structural facts
about the stack -- whether each PR applies to main on its own, and how much of
each PR's work a later PR deletes again. Those are git questions with exact
answers, so they are computed rather than typed, the same rule the measured
numbers follow.
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RRTMGP = os.path.join(REPO, "RRTMGP.jl")
OUTDIR = os.path.join(REPO, "results", "experiments", "rrtmgp-stack")

# The ladder, bottom to top. `ref` is resolved to a SHA and recorded, because
# all three branches have been force-pushed at least once: a branch name is not
# a measurement's identity.
STACK = [
    ("main", None, "origin/main", "upstream main"),
    ("pr643", 643, "origin/dy/i32_indexing", "Use 32-bit index arithmetic in GPU kernels"),
    ("pr644", 644, "origin/dy/climacore_fusion", "Apply ClimaCore-style fusion to two-stream solver"),
    ("pr646", 646, "origin/dy/band_optics", "Remove redundant work from the two-stream solves"),
]


def git(*args, repo=RRTMGP):
    return subprocess.run(
        ["git", "-C", repo] + list(args), capture_output=True, text=True
    ).stdout


def resolve(ref):
    sha = git("rev-parse", ref).strip()
    if not sha:
        sys.exit(f"cannot resolve {ref} in {RRTMGP}; fetch the branches first")
    return sha


def applies_to_main(base_sha, head_sha, main_sha):
    """Does this PR's diff apply to main by itself?

    A 3-way merge of main and the PR head against the PR's own base is exactly
    'this PR, rebased onto main'. Conflicts here are what make an independent
    per-PR arm unavailable: resolving them would produce code in no PR.
    """
    r = subprocess.run(
        ["git", "-C", RRTMGP, "merge-tree", "--write-tree",
         "--merge-base", base_sha, main_sha, head_sha],
        capture_output=True, text=True,
    )
    if r.returncode == 0:
        return True, []
    files = sorted(set(re.findall(r"^CONFLICT \([^)]*\): Merge conflict in (.+)$",
                                  r.stdout, re.M)))
    return False, files


def hot_added_lines(base_sha, head_sha):
    """Lines this PR adds under src/ and ext/, deduplicated.

    Comments and blanks are dropped: a comment that a later PR rewords is not
    work being superseded.
    """
    out = git("diff", "--unified=0", base_sha, head_sha, "--", "src/", "ext/")
    added = set()
    for line in out.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            s = line[1:].strip()
            if s and not s.startswith("#"):
                added.add(s)
    return added


def tree_text(sha):
    files = [
        f for f in git("ls-tree", "-r", "--name-only", sha).splitlines()
        if f.startswith(("src/", "ext/")) and f.endswith(".jl")
    ]
    return "\n".join(git("show", f"{sha}:{f}") for f in files)


def _read_group_counts():
    """What scripts/compute-rrtmgp-group-counts.py worked out, if it has run.

    A ladder whose rungs solve different numbers of g-point groups compares
    configurations as well as implementations, so this is a precondition of
    the solver numbers meaning anything, not a footnote to them.
    """
    path = os.path.join(OUTDIR, "group-counts.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        g = json.load(f)
    return {
        "all_points_same_count": g.get("all_points_same_count"),
        "ngpt_groups": g.get("ngpt_groups"),
        "per_point": {k: v.get("ngpt_groups") for k, v in g.get("per_point", {}).items()},
        "min_affordable": min(
            (v.get("affordable") for v in g.get("per_point", {}).values()),
            default=None,
        ),
    }


def read_json_dir(d):
    recs = []
    if not os.path.isdir(d):
        return recs
    for name in sorted(os.listdir(d)):
        if name.endswith(".json"):
            with open(os.path.join(d, name)) as f:
                recs.append(json.load(f))
    return recs


def pct(new, old):
    """Percent change from old to new, positive meaning larger."""
    return None if (old in (None, 0) or new is None) else 100.0 * (new - old) / old


def main():
    shas = {label: resolve(ref) for label, _, ref, _ in STACK}
    main_sha = shas["main"]

    stack = []
    for i, (label, pr, ref, title) in enumerate(STACK):
        stack.append({
            "label": label,
            "pr": pr,
            "ref": ref,
            "sha": shas[label],
            "short_sha": shas[label][:9],
            "title": title,
            "base_label": STACK[i - 1][0] if i else None,
        })

    # --- can each PR be measured on its own? ---
    portability = {}
    for i, entry in enumerate(stack):
        if entry["pr"] is None:
            continue
        base = shas[STACK[i - 1][0]]
        ok, files = applies_to_main(base, entry["sha"], main_sha)
        portability[entry["label"]] = {
            "pr": entry["pr"],
            "applies_to_main_alone": ok,
            "conflict_files": files,
            "n_conflict_files": len(files),
        }
    portability["any_independent_arm_available"] = all(
        v["applies_to_main_alone"]
        for k, v in portability.items() if isinstance(v, dict)
    )

    # --- how much of each PR survives to the top of the stack? ---
    top_sha = stack[-1]["sha"]
    top_text = tree_text(top_sha)
    supersession = {}
    for i, entry in enumerate(stack):
        if entry["pr"] is None:
            continue
        added = hot_added_lines(shas[STACK[i - 1][0]], entry["sha"])
        if not added:
            continue
        alive = sum(1 for line in added if line in top_text)
        supersession[entry["label"]] = {
            "pr": entry["pr"],
            "added_lines": len(added),
            "surviving_at_top": alive,
            "superseded_at_top": len(added) - alive,
            "superseded_pct": round(100.0 * (len(added) - alive) / len(added), 1),
        }

    # --- solver benchmark ---
    solver_runs = read_json_dir(os.path.join(OUTDIR, "solver"))
    solver = {}
    for label in shas:
        mins = sorted(r["min_ms"] for r in solver_runs if r.get("label") == label)
        if not mins:
            continue
        solver[label] = {
            "n_repeats": len(mins),
            "best_ms": round(mins[0], 4),
            "min_ms_each": [round(m, 4) for m in mins],
            "spread_ms": round(mins[-1] - mins[0], 4),
            "spread_pct": round(100.0 * (mins[-1] - mins[0]) / mins[0], 3),
        }

    # --- AMIP ---
    amip_runs = {r["label"]: r for r in read_json_dir(os.path.join(OUTDIR, "amip"))}
    amip = {}
    for name, rec in amip_runs.items():
        amip[name] = {"sypd": rec["sypd"], "step_s": rec.get("step_s"),
                      "sha": rec.get("sha"), "gpu": rec.get("gpu")}

    # The same-session null: main run twice around the ladder.
    null = {}
    if "main" in amip and "main2" in amip:
        d = pct(amip["main2"]["sypd"], amip["main"]["sypd"])
        null = {
            "main_sypd": amip["main"]["sypd"],
            "main2_sypd": amip["main2"]["sypd"],
            "drift_pct": round(d, 3),
            "abs_drift_pct": round(abs(d), 3),
            "note": "main measured twice, before and after the ladder. This is "
                    "the session's own noise floor: any rung whose gain does "
                    "not exceed it is unresolved by this measurement.",
        }

    # --- marginal and cumulative, per instrument ---
    def ladder(series, key, lower_is_better):
        marginal, cumulative = {}, {}
        base_val = series.get("main", {}).get(key)
        for i, entry in enumerate(stack):
            label = entry["label"]
            if label not in series or entry["pr"] is None:
                continue
            prev_label = entry["base_label"]
            if prev_label not in series:
                continue
            cur = series[label][key]
            prev = series[prev_label][key]
            m = pct(cur, prev)
            c = pct(cur, base_val)
            sign = -1.0 if lower_is_better else 1.0
            marginal[label] = {
                "pr": entry["pr"],
                "vs": prev_label,
                "change_pct": round(m, 3),
                "gain_pct": round(sign * m, 3),
            }
            cumulative[label] = {
                "pr": entry["pr"],
                "vs": "main",
                "change_pct": round(c, 3),
                "gain_pct": round(sign * c, 3),
            }
        return marginal, cumulative

    solver_marginal, solver_cumulative = ladder(solver, "best_ms", True)
    amip_marginal, amip_cumulative = ladder(amip, "sypd", False)

    # Flag any AMIP rung that the session's own null cannot resolve.
    if null:
        floor = null["abs_drift_pct"]
        for d in (amip_marginal, amip_cumulative):
            for label, v in d.items():
                v["exceeds_session_null"] = abs(v["gain_pct"]) > floor
                v["session_null_pct"] = floor

    # --- the ceiling, from a measurement this project already owns ---
    # These three PRs rewrite the two-stream solves, so whatever they are worth
    # is bounded by what the two-stream solves still cost. results/gpoint-groups.json
    # measured exactly that across #637, which is the squash that main now is:
    # radiation was 20.1% of device time before it and a fraction of that after,
    # so the bound applies to the ladder's own main rather than to a pre-#637 arm.
    headroom = {}
    gp_path = os.path.join(REPO, "results", "gpoint-groups.json")
    if os.path.exists(gp_path):
        with open(gp_path) as f:
            gp = json.load(f)
        try:
            pre_ms = gp["device_total"]["baseline_elapsed_ms"]
            post_ms = gp["device_total"]["mod_elapsed_ms"]
            remaining_ms = 0.0
            pre_pct = 0.0
            for band in ("longwave", "shortwave"):
                b = gp[band]
                band_pre_ms = b["pct_of_device_baseline"] / 100.0 * pre_ms
                pre_pct += b["pct_of_device_baseline"]
                remaining_ms += band_pre_ms * (1.0 + b["change_pct"] / 100.0)
            headroom = {
                "source": "results/gpoint-groups.json",
                "pre_637_radiation_pct_of_device": round(pre_pct, 2),
                "pre_637_device_ms": pre_ms,
                "post_637_device_ms": post_ms,
                "post_637_radiation_ms": round(remaining_ms, 1),
                "post_637_radiation_pct_of_device": round(
                    100.0 * remaining_ms / post_ms, 2
                ),
                "note": "What the two-stream solves still cost on main, after "
                        "#637 took 12.3 points of device time out of them. A PR "
                        "stack that rewrites those solves cannot beat this even "
                        "by making radiation free, and device time converts to "
                        "SYPD at less than one for one.",
            }
        except (KeyError, TypeError, ZeroDivisionError) as exc:
            headroom = {"error": f"could not read the ceiling: {exc}"}

    # --- which physical GPU each rung was handed ---
    # This node has eight A100s and SLURM picks one per job, so a ladder can
    # straddle two cards. That is not fatal -- the cards are nominally
    # identical -- but it is a second source of variation on top of time, and
    # the honest thing is to say which rungs shared a card rather than to
    # average over the question. Where the top rung and a reference run of
    # main shared one, their comparison is quoted alongside the headline.
    gpus = {k: (v.get("gpu") or "") for k, v in amip.items()}
    same_gpu = {}
    top_label = stack[-1]["label"]
    if top_label in amip:
        top_gpu = gpus.get(top_label)
        refs = [k for k in ("main", "main2")
                if k in amip and gpus.get(k) == top_gpu]
        if refs:
            ref = refs[-1]
            g = pct(amip[top_label]["sypd"], amip[ref]["sypd"])
            same_gpu = {
                "top_label": top_label,
                "reference": ref,
                "gpu": top_gpu,
                "gain_pct": round(g, 3),
            }
    gpu_pairing = {
        "per_rung": gpus,
        "distinct_gpus": sorted({g for g in gpus.values() if g}),
        "all_same_gpu": len({g for g in gpus.values() if g}) <= 1,
        "same_gpu_comparison": same_gpu,
    }

    # --- do the two instruments agree? ---
    # The solver benchmark and the coupled run share no code: one times a single
    # update_fluxes! with BenchmarkTools, the other integrates 2880 steps and
    # reports SYPD. Radiation's share of device time is the only thing that
    # connects them, so predicting one from the other is a real check rather
    # than a restatement, and it is the check that says whether the cumulative
    # figure means anything while the per-PR rungs sit under the noise.
    prediction = {}
    rad_pct = (headroom or {}).get("post_637_radiation_pct_of_device")
    top = stack[-1]["label"]
    if rad_pct and top in solver and "main" in solver:
        ratio = solver["main"]["best_ms"] / solver[top]["best_ms"]
        device_saving = rad_pct * (1.0 - 1.0 / ratio)
        implied = 100.0 * device_saving / (100.0 - device_saving)
        prediction = {
            "solver_speedup_ratio": round(ratio, 3),
            "radiation_pct_of_device": rad_pct,
            "implied_device_saving_pct": round(device_saving, 3),
            "implied_sypd_gain_pct": round(implied, 3),
        }
        measured = (amip_cumulative.get(top) or {}).get("gain_pct")
        if measured is not None:
            prediction["measured_sypd_gain_pct"] = measured
            prediction["agreement_points"] = round(measured - implied, 3)
        prediction["note"] = (
            "The solver ladder and the AMIP ladder share no code. Radiation's "
            "share of device time is the only bridge between them, so the "
            "measured SYPD gain landing on the implied one is evidence that "
            "both instruments are measuring the thing they claim to."
        )

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": "What is each PR in the RRTMGP two-stream stack worth, and "
                    "can the three be separated?",
        "stack": stack,
        "portability": portability,
        "supersession": supersession,
        "solver": solver,
        "solver_marginal": solver_marginal,
        "solver_cumulative": solver_cumulative,
        "amip": amip,
        "amip_marginal": amip_marginal,
        "amip_cumulative": amip_cumulative,
        "session_null": null,
        "gpu_pairing": gpu_pairing,
        "headroom": headroom,
        "group_counts": _read_group_counts(),
        "prediction": prediction,
        "instrument": {
            "solver": "test/amip_solver_gpu_benchmark.jl from CliMA/RRTMGP.jl#642, "
                      "copied unmodified into all four checkouts",
            "amip": "ClimaCoupler experiments/AMIP at "
                    "amip_progedmf_1m_land_he16.yml, baseline-arm worktrees with "
                    "only RRTMGP varying",
            "float_type": "Float32",
        },
    }

    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, "stats.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"wrote {path}")
    print(f"  stack points      : {len(stack)}")
    print(f"  independent arms  : {portability['any_independent_arm_available']}")
    print(f"  solver points     : {len(solver)}")
    print(f"  amip points       : {len(amip)}")
    if null:
        print(f"  session null      : {null['abs_drift_pct']}%")


if __name__ == "__main__":
    main()
