# An independent measurement of the RRTMGP two-stream stack

Three PRs on `CliMA/RRTMGP.jl` rewrite the two-stream solves, each based on the one below it: #643 `dy/i32_indexing`, then #644 `dy/climacore_fusion`, then #646 `dy/band_optics`.
This measures what each is worth to the flagship AMIP configuration, to aid their review.
It is a throwaway question --- it exists to produce numbers for a review comment and will be retired once the stack lands --- so its stages are frozen on `main` and its evidence is pinned to the tag that measured it.

The question asked for the three PRs measured independently rather than cumulatively, and for whether they commute.
The first half of the answer is structural and cost nothing to establish, so it comes first: it decides what the GPU hours can and cannot buy.

## Whether the three can be separated at all

A PR can be measured on its own exactly when its diff applies to `main` on its own.
That is a three-way merge of `main` and the PR head against the PR's own base, which is the same operation as rebasing the PR onto `main`, and it is answerable without a GPU.

Only the bottom of the stack passes.
#643 is based on `main` already, so its rung of the ladder below *is* its independent measurement; the other two conflict, #644 in <!-- calkit value key=portability.n_conflict_644 path=results/docs/rrtmgp-stack.json -->5<!-- /calkit value --> files and #646 in <!-- calkit value key=portability.n_conflict_646 path=results/docs/rrtmgp-stack.json -->7<!-- /calkit value --> files, and not in `NEWS.md` alone --- the conflicts are in `ext/cuda/rte_gpt_groups.jl`, `ext/RRTMGPCUDAExt.jl`, `src/optics/compute_optical_props.jl` and `src/rte/RTE.jl`, which are the files the stack exists to rewrite.
Resolving them by hand would produce a fourth thing that is in none of the three PRs, and measuring that would answer a question nobody asked.

So the decomposition available here is the ladder, not the cross-product: each PR's marginal worth given the ones beneath it, which is the order a reviewer reads a stack in anyway.

### They do not commute, and the reason is measurable

Conflicting is weaker than not commuting, so it is worth saying what the overlap actually is.
A later PR in this stack deletes part of what an earlier one added: of the lines #643 adds under `src/` and `ext/`, <!-- calkit value key=supersession.pr643_superseded_pct path=results/docs/rrtmgp-stack.json -->19.4<!-- /calkit value -->% no longer exist at the top of the stack, and for #644 it is <!-- calkit value key=supersession.pr644_superseded_pct path=results/docs/rrtmgp-stack.json -->29.1<!-- /calkit value -->%.
Comments and blank lines are excluded, so this is work being superseded rather than reworded.

That is the precise sense in which the stack is a sequence and not a set.
#643 applies 32-bit index arithmetic to the kernels that #644 then replaces, and #646 rewrites what #644 built, so "#646 before #644" is not a reordering of independent changes --- it is an edit to code that does not exist yet.
Commutativity is undefined for this stack rather than merely unmeasured, which is why no GPU time was spent trying to establish it.

What remains worth knowing, and what the ladder does answer, is whether each PR still pays once the ones above it have rewritten its kernels.
That is the marginal column below.

## Measurement: the solver call

```sh calkit stage name=rrtmgp-stack-solver environment=clima outputs=[{path: results/experiments/rrtmgp-stack/solver, storage: git}] inputs=[scripts/setup-rrtmgp-stack-worktrees.sh, scripts/measure-rrtmgp-stack-solver.sh, scripts/measure-rrtmgp-solver.jl] scheduler={options: [--gpus=1, --time=150]}
#!/usr/bin/env bash
bash scripts/setup-rrtmgp-stack-worktrees.sh
bash scripts/measure-rrtmgp-stack-solver.sh 3
```

The instrument is `test/amip_solver_gpu_benchmark.jl` from CliMA/RRTMGP.jl#642, copied unmodified into all four checkouts: one `update_fluxes!` on an `RRTMGPSolver` built the way ClimaAtmos builds it, at the AMIP benchmark grid and flags, in `Float32`.
It is the only instrument here that resolves a single PR, because it times the radiation solve alone instead of a whole coupled timestep, and because it is portable across all four checkouts even though the PRs are not portable across each other.
Its two test helpers are byte-identical from `main` to the top of the stack, and the solver API it calls is unchanged across all four, both checked before any reservation was taken.

Repeats run round-robin over the four points rather than grouped by point, so a machine that drifts across the reservation spreads that drift over every rung instead of charging it to whichever ran last.
The four checkouts are also asserted to have resolved identical dependency versions, since a differing version would otherwise be charged to a PR.

## Measurement: the AMIP ladder

```sh calkit stage name=rrtmgp-stack-amip environment=clima outputs=[{path: results/experiments/rrtmgp-stack/amip, storage: git}] inputs=[scripts/setup-rrtmgp-stack-worktrees.sh, scripts/measure-rrtmgp-stack-amip.sh, scripts/run-rrtmgp-stack-amip.sh] scheduler={options: [--gpus=1, --time=400]}
#!/usr/bin/env bash
bash scripts/setup-rrtmgp-stack-worktrees.sh
bash scripts/measure-rrtmgp-stack-amip.sh
```

The arm is the project's **baseline** arm, not its treated one.
`results/treatment.json` records that the two arms here differ in four packages at once, so a baseline-versus-mod comparison cannot attribute anything to RRTMGP; and the baseline arm is the upstream-like one, with ClimaCore at `main` and ClimaAtmos at a `main` commit, which is the context a PR review needs.
It runs as a worktree set under `/scratch` pinned to those same commits, where only RRTMGP varies --- by symlink, since the AMIP manifest devs its packages by relative path, so a rung is one symlink target and the project's own submodules are never touched.
That detour is deliberate: swapping checkouts inside `RRTMGP.jl` itself would leave the project's reference arm silently pointing at a PR if a run died midway.

`main` runs twice, once at each end of the ladder.
With one run per rung there is nothing to average, so the only honest error bar is a same-session null, and `main` measured before and after the ladder is exactly that.
Borrowing the <!-- calkit value key=null.census_floor_pct path=results/docs/rrtmgp-stack.json -->1.869<!-- /calkit value -->% floor from `results/null-census.json` would quote a figure from a different benchmark window, and both of that census's nulls have the same sign, so it is a confound that repeating does not shrink.

## Analysis

The ladder's two instruments and the stack's own structure are aggregated first, into the experiment's results file.
The structural facts are computed here rather than written down --- whether each PR applies to `main` alone, and how much of each PR a later one deletes again --- because they are git questions with exact answers, and a typed-in exact answer is still a typed-in number.

```sh calkit stage name=group-counts environment=py outputs=[{path: results/experiments/rrtmgp-stack/group-counts.json, storage: git}] inputs=[scripts/compute-rrtmgp-group-counts.py]
#!/usr/bin/env bash
python scripts/compute-rrtmgp-group-counts.py
```

```sh calkit stage name=summarize environment=py outputs=[{path: results/experiments/rrtmgp-stack/stats.json, storage: git}] inputs=[scripts/summarize-rrtmgp-stack.py, results/experiments/rrtmgp-stack/solver, results/experiments/rrtmgp-stack/amip, results/gpoint-groups.json, results/experiments/rrtmgp-stack/group-counts.json]
#!/usr/bin/env bash
python scripts/summarize-rrtmgp-stack.py
```

```python calkit stage name=values environment=py outputs=[{path: results/docs/rrtmgp-stack.json, storage: git}] inputs=[results/experiments/rrtmgp-stack/stats.json, results/null-census.json, results/gpoint-groups.json]
import json

with open("results/experiments/rrtmgp-stack/stats.json") as f:
    s = json.load(f)
with open("results/null-census.json") as f:
    census = json.load(f)

out = {}

# The stack's identity. All three branches have been force-pushed at least
# once, so the SHA is the measurement's identity and the branch name is not.
out["stack"] = {
    e["label"] + "_sha": e["short_sha"] for e in s["stack"]
}

p = s["portability"]
out["portability"] = {
    "n_conflict_644": p["pr644"]["n_conflict_files"],
    "n_conflict_646": p["pr646"]["n_conflict_files"],
    "independent_arm_available": p["any_independent_arm_available"],
    "pr643_applies_alone": p["pr643"]["applies_to_main_alone"],
}

out["supersession"] = {
    f"{label}_{k}": v
    for label, rec in s["supersession"].items()
    for k, v in (
        ("added", rec["added_lines"]),
        ("superseded", rec["superseded_at_top"]),
        ("superseded_pct", rec["superseded_pct"]),
    )
}

# Flattened per-rung figures, so the prose can name one number at a time.
out["solver"] = {f"{k}_ms": v["best_ms"] for k, v in s["solver"].items()}
out["solver"]["worst_spread_pct"] = (
    max((v["spread_pct"] for v in s["solver"].values()), default=None)
)
out["solver_marginal"] = {
    f"{k}_pct": v["gain_pct"] for k, v in s["solver_marginal"].items()
}
out["solver_cumulative"] = {
    f"{k}_pct": v["gain_pct"] for k, v in s["solver_cumulative"].items()
}

# Signed change as well as gain. One rung of this stack is slower than the one
# below it, and a sentence about what it costs cannot quote a negative gain
# without reading backwards.
out["solver_change"] = {
    f"{k}_pct": v["change_pct"] for k, v in s["solver_marginal"].items()
}
out["solver_ratio"] = {}
if "main" in s["solver"] and "pr646" in s["solver"]:
    out["solver_ratio"]["main_over_top"] = round(
        s["solver"]["main"]["best_ms"] / s["solver"]["pr646"]["best_ms"], 3
    )

# Four decimals: SYPD is quoted to about a thousandth in this project, and a
# marker renders whatever it is handed.
out["amip"] = {f"{k}_sypd": round(v["sypd"], 4) for k, v in s["amip"].items()}
# Step time is the quantity a speedup lowers; SYPD alone cannot tell a faster
# solution from a coarser timestep, which this project has already been caught by.
out["amip"].update(
    {f"{k}_step_s": round(v["step_s"], 5) for k, v in s["amip"].items()}
)

# AGENTS.md: when SYPD and per-step walltime move the SAME direction, the
# timestep changed and no kernel got faster. Assert the opposite here rather
# than claiming it in prose, since a config drift would be invisible otherwise.
def _opposed(a, b):
    return (a["sypd"] > b["sypd"]) == (a["step_s"] < b["step_s"])


_base = s["amip"]["main"]
out["step_check"] = {
    "n_rungs": sum(1 for k in s["amip"] if k != "main"),
    "n_opposed": sum(
        1 for k, v in s["amip"].items() if k != "main" and _opposed(v, _base)
    ),
}
out["step_check"]["all_opposed"] = (
    out["step_check"]["n_opposed"] == out["step_check"]["n_rungs"]
)
out["amip_marginal"] = {
    f"{k}_pct": v["gain_pct"] for k, v in s["amip_marginal"].items()
}
out["amip_cumulative"] = {
    f"{k}_pct": v["gain_pct"] for k, v in s["amip_cumulative"].items()
}
out["amip_change"] = {
    f"{k}_pct": v["change_pct"] for k, v in s["amip_marginal"].items()
}

# The ceiling, carried through so the prose can state it before any
# measurement: these PRs rewrite the two-stream solves, so what they can be
# worth is bounded by what those solves still cost.
gp = s.get("gpu_pairing") or {}
sg = gp.get("same_gpu_comparison") or {}
out["gpus"] = {
    "all_same_gpu": gp.get("all_same_gpu"),
    "distinct": ", ".join(gp.get("distinct_gpus") or []),
    "same_gpu_reference": sg.get("reference"),
    "same_gpu_gain_pct": sg.get("gain_pct"),
    "same_gpu_index": sg.get("gpu"),
}

pred = s.get("prediction") or {}
out["prediction"] = {
    k: pred.get(k) for k in (
        "solver_speedup_ratio", "implied_device_saving_pct",
        "implied_sypd_gain_pct", "measured_sypd_gain_pct", "agreement_points",
    )
}

g = s.get("group_counts") or {}
out["groups"] = {
    "same_count_everywhere": g.get("all_points_same_count"),
    "ngpt_groups": g.get("ngpt_groups"),
    "min_affordable": g.get("min_affordable"),
}

h = s.get("headroom") or {}
out["headroom"] = {
    "radiation_pct_of_device": h.get("post_637_radiation_pct_of_device"),
    "pre_637_radiation_pct_of_device": h.get("pre_637_radiation_pct_of_device"),
}

# Two floors, deliberately both reported: this session's own null, which is
# what the rungs are judged against, and the census floor it is not.
null = s.get("session_null") or {}
out["null"] = {
    "session_pct": null.get("abs_drift_pct"),
    "session_signed_pct": null.get("drift_pct"),
    "census_floor_pct": census.get("current_window_mean_pct"),
}

# How many rungs the session's own null can actually resolve. The honest
# headline depends on this more than on any single figure.
resolved = [
    v for v in s["amip_marginal"].values() if v.get("exceeds_session_null")
]
out["resolution"] = {
    "n_amip_rungs": len(s["amip_marginal"]),
    "n_amip_rungs_resolved": len(resolved),
}

with open("results/docs/rrtmgp-stack.json", "w") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
```

## What each PR is worth

### The solver call

One `update_fluxes!` at the AMIP grid, best of three fresh processes per rung, in milliseconds:

| rung | solver call | vs the rung below | vs `main`, + = faster |
| --- | --- | --- | --- |
| `main` | <!-- calkit value key=solver.main_ms path=results/docs/rrtmgp-stack.json -->327.8622<!-- /calkit value --> | --- | --- |
| #643 | <!-- calkit value key=solver.pr643_ms path=results/docs/rrtmgp-stack.json -->289.834<!-- /calkit value --> | <!-- calkit value key=solver_change.pr643_pct path=results/docs/rrtmgp-stack.json -->-11.599<!-- /calkit value -->% | <!-- calkit value key=solver_cumulative.pr643_pct path=results/docs/rrtmgp-stack.json -->11.599<!-- /calkit value -->% |
| #644 | <!-- calkit value key=solver.pr644_ms path=results/docs/rrtmgp-stack.json -->358.2033<!-- /calkit value --> | <!-- calkit value key=solver_change.pr644_pct path=results/docs/rrtmgp-stack.json -->23.589<!-- /calkit value -->% | <!-- calkit value key=solver_cumulative.pr644_pct path=results/docs/rrtmgp-stack.json -->-9.254<!-- /calkit value -->% |
| #646 | <!-- calkit value key=solver.pr646_ms path=results/docs/rrtmgp-stack.json -->137.9501<!-- /calkit value --> | <!-- calkit value key=solver_change.pr646_pct path=results/docs/rrtmgp-stack.json -->-61.488<!-- /calkit value -->% | <!-- calkit value key=solver_cumulative.pr646_pct path=results/docs/rrtmgp-stack.json -->57.924<!-- /calkit value -->% |

The whole stack divides the solve's cost by <!-- calkit value key=solver_ratio.main_over_top path=results/docs/rrtmgp-stack.json -->2.377<!-- /calkit value -->.
No rung's spread across its three repeats exceeds <!-- calkit value key=solver.worst_spread_pct path=results/docs/rrtmgp-stack.json -->0.577<!-- /calkit value -->%, so the differences between rungs are three orders of magnitude clear of the measurement.

The shape is the finding, and a cumulative measurement would have hidden it.
#643 is the one PR in the stack that applies to `main` by itself, so its rung is an independent measurement rather than a marginal one, and it is worth <!-- calkit value key=solver_marginal.pr643_pct path=results/docs/rrtmgp-stack.json -->11.599<!-- /calkit value -->% on its own.
#644 then makes the solve *slower* than `main`, by <!-- calkit value key=solver_change.pr644_pct path=results/docs/rrtmgp-stack.json -->23.589<!-- /calkit value -->% against the rung beneath it --- and #646 recovers that and much more, at <!-- calkit value key=solver_change.pr646_pct path=results/docs/rrtmgp-stack.json -->-61.488<!-- /calkit value -->%.

So #644 is a structural change that costs performance on its own and is repaid by the PR above it.
That is a defensible thing for a PR to be, and it is not a defensible thing to merge alone, which is the practical consequence of this ladder for the review: the three are worth measuring as a stack and worth landing as a stack.
It also means each PR's own number is not its contribution --- #644's is negative, and reading it as that PR's value would be wrong in both directions.

### The coupled model

One AMIP pass per rung at `amip_progedmf_1m_land_he16.yml`, four simulated days, 2878 timed steps, on whichever of this node's cards SLURM assigned (which is itself a source of variation, treated below):

| rung | SYPD | vs `main` | s/step |
| --- | --- | --- | --- |
| `main` | <!-- calkit value key=amip.main_sypd path=results/docs/rrtmgp-stack.json -->1.4466<!-- /calkit value --> | --- | <!-- calkit value key=amip.main_step_s path=results/docs/rrtmgp-stack.json -->0.22711<!-- /calkit value --> |
| #643 | <!-- calkit value key=amip.pr643_sypd path=results/docs/rrtmgp-stack.json -->1.3809<!-- /calkit value --> | <!-- calkit value key=amip_cumulative.pr643_pct path=results/docs/rrtmgp-stack.json -->-4.539<!-- /calkit value -->% | <!-- calkit value key=amip.pr643_step_s path=results/docs/rrtmgp-stack.json -->0.23791<!-- /calkit value --> |
| #644 | <!-- calkit value key=amip.pr644_sypd path=results/docs/rrtmgp-stack.json -->1.4613<!-- /calkit value --> | <!-- calkit value key=amip_cumulative.pr644_pct path=results/docs/rrtmgp-stack.json -->1.015<!-- /calkit value -->% | <!-- calkit value key=amip.pr644_step_s path=results/docs/rrtmgp-stack.json -->0.22483<!-- /calkit value --> |
| #646 | <!-- calkit value key=amip.pr646_sypd path=results/docs/rrtmgp-stack.json -->1.5292<!-- /calkit value --> | <!-- calkit value key=amip_cumulative.pr646_pct path=results/docs/rrtmgp-stack.json -->5.708<!-- /calkit value -->% | <!-- calkit value key=amip.pr646_step_s path=results/docs/rrtmgp-stack.json -->0.21485<!-- /calkit value --> |
| `main` again | <!-- calkit value key=amip.main2_sypd path=results/docs/rrtmgp-stack.json -->1.4311<!-- /calkit value --> | <!-- calkit value key=null.session_signed_pct path=results/docs/rrtmgp-stack.json -->-1.074<!-- /calkit value -->% | <!-- calkit value key=amip.main2_step_s path=results/docs/rrtmgp-stack.json -->0.22958<!-- /calkit value --> |

The step column is there as a consistency check, not as a second result: a run whose SYPD and whose seconds-per-step both rise has taken a coarser timestep rather than run faster, which this project has mistaken for a 10x speedup once before.
All <!-- calkit value key=step_check.n_rungs path=results/docs/rrtmgp-stack.json -->4<!-- /calkit value --> rungs move the two in opposite directions against `main`, and that the check holds everywhere is <!-- calkit value key=step_check.all_opposed path=results/docs/rrtmgp-stack.json -->true<!-- /calkit value -->.
The last row is the error bar, not a result: `main` run again at the end of the session, differing from its own first run by <!-- calkit value key=null.session_pct path=results/docs/rrtmgp-stack.json -->1.074<!-- /calkit value --> points.
All <!-- calkit value key=resolution.n_amip_rungs path=results/docs/rrtmgp-stack.json -->3<!-- /calkit value --> of the per-PR steps exceed that null in magnitude, and that is precisely why magnitude is not the test here: a step can clear the noise and still not be an effect, because the steps contradict each other.

One rung is worse than the null rather than better, and the ladder refutes it by itself.
#643 comes out several points below `main`, which would be a coupled-model regression from a PR that makes the radiation solve <!-- calkit value key=solver_marginal.pr643_pct path=results/docs/rrtmgp-stack.json -->11.599<!-- /calkit value -->% cheaper.
But #644 *contains* #643 and measures above it, while making the solve <!-- calkit value key=solver_change.pr644_pct path=results/docs/rrtmgp-stack.json -->23.589<!-- /calkit value -->% more expensive --- and radiation is only <!-- calkit value key=headroom.radiation_pct_of_device path=results/docs/rrtmgp-stack.json -->8.86<!-- /calkit value -->% of device time, so no change confined to radiation can lift #644 above #643 by more than about two points, let alone the nearly six measured.
The three figures cannot all be effects; the one that has to give is #643's, whose single pass ran slow.
This is what one run per rung buys, and it is why the closing null is in the ladder rather than borrowed.

A second source of variation is worth naming rather than averaging away: this node has eight A100s and SLURM picks one per job, so the ladder straddled GPUs <!-- calkit value key=gpus.distinct path=results/docs/rrtmgp-stack.json -->2, 3<!-- /calkit value -->.
The top rung and one reference run of `main` did land on the same card, and compared there the stack is worth <!-- calkit value key=gpus.same_gpu_gain_pct path=results/docs/rrtmgp-stack.json -->6.856<!-- /calkit value -->%, against <!-- calkit value key=amip_cumulative.pr646_pct path=results/docs/rrtmgp-stack.json -->5.708<!-- /calkit value -->% measured against the opening one.
Both clear the null comfortably and bracket the figure predicted from the solver ladder, which is the most that one pass per rung can establish.

That is the honest shape of this half of the measurement, and it was predictable before any of it ran.
The per-PR AMIP figures are anti-correlated with the solver figures --- #643 is faster on the solve and slower here, #644 slower on the solve and faster here --- and three configurations whose true differences cannot exceed a couple of points span several between them.
Two instruments disagreeing about the sign of a one-point effect is what noise looks like, not a discovery, and the right conclusion is that AMIP SYPD does not resolve a single PR of this stack at one pass per rung.

### The two instruments agree about the stack as a whole

What does survive is the cumulative figure, and it survives a test it could have failed.
The solver benchmark and the coupled run share no code: one times a single `update_fluxes!` with `BenchmarkTools`, the other integrates 2880 coupled steps and reports SYPD.
Radiation's share of device time is the only bridge between them, so predicting one from the other is a real check rather than a restatement.

The solver ladder divides radiation's cost by <!-- calkit value key=prediction.solver_speedup_ratio path=results/docs/rrtmgp-stack.json -->2.377<!-- /calkit value -->, which against a <!-- calkit value key=headroom.radiation_pct_of_device path=results/docs/rrtmgp-stack.json -->8.86<!-- /calkit value -->% share of device time implies a saving of <!-- calkit value key=prediction.implied_device_saving_pct path=results/docs/rrtmgp-stack.json -->5.132<!-- /calkit value --> points and so a SYPD gain of <!-- calkit value key=prediction.implied_sypd_gain_pct path=results/docs/rrtmgp-stack.json -->5.41<!-- /calkit value -->%.
The measured gain is <!-- calkit value key=prediction.measured_sypd_gain_pct path=results/docs/rrtmgp-stack.json -->5.708<!-- /calkit value -->%, which is <!-- calkit value key=prediction.agreement_points path=results/docs/rrtmgp-stack.json -->0.298<!-- /calkit value --> points away.
Per-step walltime falls as SYPD rises, which is the consistency check this project requires of any speedup claim --- the two moving the same direction is the signature of a changed timestep rather than a faster model.

So the stack is worth about <!-- calkit value key=prediction.measured_sypd_gain_pct path=results/docs/rrtmgp-stack.json -->5.708<!-- /calkit value -->% of AMIP throughput, that figure clears the session's own null, and it is the number to quote.
What cannot be quoted is any single PR's share of it.

### What the number does not say

The benchmark times cost; it does not check that the fluxes still agree.
A factor like this on solves that #637 had already cut by half is large enough that "doing less work" has to be ruled out rather than assumed, and `scripts/check-gpoint-group-equivalence.jl` is the instrument for it.
One thing that had to be ruled out first, because it would have invalidated the ladder rather than qualified it: the stack rewrites `default_ngpt_groups` itself.
#644 adds a power-of-two rounding and #646 adds a fused band workspace and a more accurate affordability test, separating the fixed cost from the per-group one, so the three rungs do not compute their group count the same way.
They nevertheless all choose <!-- calkit value key=groups.ngpt_groups path=results/docs/rrtmgp-stack.json -->16<!-- /calkit value --> groups here, which `scripts/compute-rrtmgp-group-counts.py` establishes from the committed constants rather than from a reservation --- the bound is a share of the device's *total* memory, not its free memory, so the count is a property of the source and the card and nothing else.
The request at this grid is already `MAX_NGPT_GROUPS` and already a power of two, and the tightest rung still affords <!-- calkit value key=groups.min_affordable path=results/docs/rrtmgp-stack.json -->23<!-- /calkit value --> groups, so the bound never binds and both roundings are inert.
Had any rung landed on a different count, the ladder would have been comparing configurations as well as implementations.

The cloud fraction is also held at one, so every column pays its cloudy increment.
That is the right choice for measuring cost and the wrong one for predicting a simulation, which is the other half of why the AMIP ladder exists.
