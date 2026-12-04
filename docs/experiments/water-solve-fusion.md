# What one file of CliMA/ClimaAtmos.jl#4985 is worth to AMIP

CliMA/ClimaAtmos.jl#4985 changes more than six thousand lines, and it sits on #4984, which needs new Thermodynamics and SurfaceFluxes releases.
One of its files, `src/prognostic_equations/implicit/water_coupled_solve.jl`, undoes the largest single cost of the 2026-12-02 regression on its own, and it drops onto today's `main` unchanged.
This document measures that file alone, to give the PR's review a smaller piece that could land first.
It is a throwaway question, frozen on `main` and live at the tag that measured it.

## Why one file

ClimaCore fuses a whole matrix-solver tree into one column loop only when no algorithm in the tree reports `MatrixFields.is_debugging`, and that check recurses through every field of the algorithm.
CliMA/ClimaAtmos.jl#5024 added `_WaterCoupledSolve` with `is_debugging` set to `true` and no band-solve steps, so the entire implicit linear solve fell out of the fused loop, not just the water part.
The #4985 version of the file solves the same coupled system with lazy blocks and band solves, which ClimaCore can fuse again.
It keeps the struct and its constructor, and it uses only ClimaCore 1.1 APIs that are already on `main`, so the rest of #4985 is not needed for it to build.

## Treatment

The two arms differ in exactly one file.
The mod arm is ClimaAtmos `main` plus the file from #4985's head at `1f158a63a`, on branch `pb/water-solve-fusion` (ClimaAtmos <!-- calkit value key=treatment.mod_atmos_sha path=results/docs/water-solve-fusion.json -->f419365e7<!-- /calkit value -->, against baseline <!-- calkit value key=treatment.base_atmos_sha path=results/docs/water-solve-fusion.json -->8dee204fb<!-- /calkit value -->), and ClimaCore and RRTMGP are at `main` in both arms.
`record-treatment` lists the arms as differing in <!-- calkit value key=treatment.arms_differ_in path=results/docs/water-solve-fusion.json -->ClimaAtmos.jl-mod, ClimaCoupler.jl-mod<!-- /calkit value -->, the Coupler only through the `[sources]` block that points each arm at its own checkouts.

The measurements are the project's standing stages: the nsys pair over 120 profiled steps, the unprofiled AMIP pair over four simulated days at dt = 120 s, and `diff-amip-outputs` on the AMIP pair's diagnostics.

## Throughput

AMIP throughput goes from <!-- calkit value key=amip.baseline_sypd path=results/docs/water-solve-fusion.json -->0.9855<!-- /calkit value --> to <!-- calkit value key=amip.mod_sypd path=results/docs/water-solve-fusion.json -->1.1277<!-- /calkit value --> SYPD, a gain of <!-- calkit value key=amip.sypd_gain_pct path=results/docs/water-solve-fusion.json -->14.43<!-- /calkit value -->%.
Wall time per coupling step falls by <!-- calkit value key=amip.step_reduction_pct path=results/docs/water-solve-fusion.json -->12.61<!-- /calkit value -->%, from <!-- calkit value key=amip.baseline_step_s path=results/docs/water-solve-fusion.json -->0.33339<!-- /calkit value --> to <!-- calkit value key=amip.mod_step_s path=results/docs/water-solve-fusion.json -->0.29135<!-- /calkit value --> s, and the two moving in opposite directions is <!-- calkit value key=amip.opposed path=results/docs/water-solve-fusion.json -->true<!-- /calkit value -->, which rules out a changed timestep.
Both arms ran on GPU <!-- calkit value key=amip.gpus path=results/docs/water-solve-fusion.json -->0<!-- /calkit value -->.

This is one pair, and one AMIP arm here has wandered by several percent between runs of identical code.
The project's null census for this benchmark window has a floor of <!-- calkit value key=null.floor_pct path=results/docs/water-solve-fusion.json -->1.869<!-- /calkit value -->%, and the step-time gain clears it by <!-- calkit value key=null.margin_points path=results/docs/water-solve-fusion.json -->10.741<!-- /calkit value --> points, so the sign and rough size are not in doubt even though the second decimal is.

## Where the time went

The device profile says the same thing independently.
Device time over the 120 profiled steps falls by <!-- calkit value key=device.change_pct path=results/docs/water-solve-fusion.json -->-13.73<!-- /calkit value -->%, and the linear solve, `ldiv!`, accounts for <!-- calkit value key=device.ldiv_share_of_saving_pct path=results/docs/water-solve-fusion.json -->99.8<!-- /calkit value -->% of the saving.

| Phase | Baseline (ms) | One file (ms) | Baseline launches | One-file launches |
|---|---|---|---|---|
| `ldiv!` | <!-- calkit value key=phases.ldiv_base_ms path=results/docs/water-solve-fusion.json -->10242.0<!-- /calkit value --> | <!-- calkit value key=phases.ldiv_mod_ms path=results/docs/water-solve-fusion.json -->5302.1<!-- /calkit value --> | <!-- calkit value key=phases.ldiv_base_launches path=results/docs/water-solve-fusion.json -->257760<!-- /calkit value --> | <!-- calkit value key=phases.ldiv_mod_launches path=results/docs/water-solve-fusion.json -->480<!-- /calkit value --> |
| `update_jacobian!` | <!-- calkit value key=phases.jac_base_ms path=results/docs/water-solve-fusion.json -->5242.1<!-- /calkit value --> | <!-- calkit value key=phases.jac_mod_ms path=results/docs/water-solve-fusion.json -->5238.7<!-- /calkit value --> | <!-- calkit value key=phases.jac_base_launches path=results/docs/water-solve-fusion.json -->40800<!-- /calkit value --> | <!-- calkit value key=phases.jac_mod_launches path=results/docs/water-solve-fusion.json -->40800<!-- /calkit value --> |
| `implicit_tendency!` | <!-- calkit value key=phases.imp_base_ms path=results/docs/water-solve-fusion.json -->6716.6<!-- /calkit value --> | <!-- calkit value key=phases.imp_mod_ms path=results/docs/water-solve-fusion.json -->6721.1<!-- /calkit value --> | <!-- calkit value key=phases.imp_base_launches path=results/docs/water-solve-fusion.json -->18720<!-- /calkit value --> | <!-- calkit value key=phases.imp_mod_launches path=results/docs/water-solve-fusion.json -->18720<!-- /calkit value --> |

The launch count is the signature of fusion: the solve goes back to a handful of launches per Newton iteration, from hundreds of thousands per window.
Every other phase is unchanged, which is what a one-file treatment confined to the linear solve should look like.
At <!-- calkit value key=phases.ldiv_mod_launches path=results/docs/water-solve-fusion.json -->480<!-- /calkit value --> launches, the <!-- calkit value key=phases.ldiv_mod_ms path=results/docs/water-solve-fusion.json -->5302.1<!-- /calkit value --> ms the fused solve still costs is its own arithmetic, not launch overhead.

## Answers

AMIP runs on this stack are deterministic.
The pass before this one compared baseline with an arm whose code differed but was bit-for-bit by construction (the order-and-cap treatment), and all of its <!-- calkit value key=null_pair.n_variables path=results/docs/water-solve-fusion.json -->79<!-- /calkit value --> diagnostics were bitwise identical (`bitwise_identical` is <!-- calkit value key=null_pair.bitwise_identical path=results/docs/water-solve-fusion.json -->true<!-- /calkit value -->).
So any difference below is the file's, not noise.

```sh calkit stage name=null-pair environment=nc outputs=[{path: results/experiments/water-solve-fusion/null-pair.json, storage: git}, {path: results/experiments/water-solve-fusion/null-pair, storage: git}] inputs=[scripts/diff-amip-outputs.py]
#!/usr/bin/env bash
# The run directories that the AMIP logs committed at 002ac75 name.
python scripts/diff-amip-outputs.py \
  --baseline-dir output/gpu_amip_progedmf_1M_land_he16_baseline/output_0000 \
  --mod-dir output/gpu_amip_progedmf_1M_land_he16_mod/output_0000 \
  --out results/experiments/water-solve-fusion/null-pair.json \
  --fig-dir results/experiments/water-solve-fusion/null-pair
```

The file changes the answers, as #4985's own description says it does: the first pass of the rewritten solve starts from zero, and the PR increments the reproducibility reference counter.
Of <!-- calkit value key=answers.n_variables path=results/docs/water-solve-fusion.json -->79<!-- /calkit value --> diagnostics, <!-- calkit value key=answers.n_identical path=results/docs/water-solve-fusion.json -->5<!-- /calkit value --> are bitwise identical, and those are the static fields (orography, land and ocean fraction, sea-ice concentration, geopotential height of the levels).
Pointwise, the largest RMS difference on day 1 is <!-- calkit value key=answers.max_day1_rms_over_std path=results/docs/water-solve-fusion.json -->0.125<!-- /calkit value --> of the field's spatial standard deviation, in <!-- calkit value key=answers.max_day1_variable path=results/docs/water-solve-fusion.json -->clima_atmos/clwen<!-- /calkit value -->, and it grows to <!-- calkit value key=answers.max_last_rms_over_std path=results/docs/water-solve-fusion.json -->0.442<!-- /calkit value --> by day 4; for air temperature the day-1 figure is <!-- calkit value key=answers.ta_day1_rms_over_std path=results/docs/water-solve-fusion.json -->0.00092<!-- /calkit value -->.
Global means move far less: no diagnostic's area-weighted global mean changes by more than <!-- calkit value key=answers.max_abs_global_mean_change_over_std path=results/docs/water-solve-fusion.json -->0.0123<!-- /calkit value --> of its spatial standard deviation on any day.
The largest is <!-- calkit value key=answers.max_gm_variable path=results/docs/water-solve-fusion.json -->swp<!-- /calkit value --> on day <!-- calkit value key=answers.max_gm_day path=results/docs/water-solve-fusion.json -->4<!-- /calkit value -->, whose global mean moves by <!-- calkit value key=answers.max_gm_pct_of_mean path=results/docs/water-solve-fusion.json -->-2.16<!-- /calkit value -->% of itself.
The near-surface air temperature's global mean moves by <!-- calkit value key=answers.tas_day4_global_mean_change_k path=results/docs/water-solve-fusion.json -->-0.007<!-- /calkit value --> K by day 4.
Only <!-- calkit value key=answers.n_same_sign path=results/docs/water-solve-fusion.json -->20<!-- /calkit value --> of the <!-- calkit value key=answers.n_four_day path=results/docs/water-solve-fusion.json -->77<!-- /calkit value --> four-day diagnostics keep one sign of global-mean change across all four days.

That pattern --- pointwise divergence growing day over day, global means nearly still and mostly changing sign --- is what a small perturbation of a chaotic run looks like, rather than a bias.
It is not proof: this project has no reference run with a one-ULP perturbation of the initial state, so it cannot say the change sits inside the roundoff envelope, only that nothing at the global-mean level stands out.

![Divergence of every diagnostic by day](../../results/experiments/water-solve-fusion/growth.png)

![Zonal-mean differences on days 1 and 4](../../results/experiments/water-solve-fusion/zonal-means.png)

## Values

```python calkit stage name=values environment=py outputs=[{path: results/docs/water-solve-fusion.json, storage: git}, {path: results/experiments/water-solve-fusion/growth.png, storage: git}, {path: results/experiments/water-solve-fusion/zonal-means.png, storage: git}] inputs=[results/summary.json, results/nvtx-phases.json, results/amip-answer-diff.json, results/amip-answer-diff, results/sypd-repeats.json, results/null-census.json, results/treatment.json, results/experiments/water-solve-fusion/null-pair.json]
import json
import shutil


def load(p):
    with open(p) as f:
        return json.load(f)


summary = load("results/summary.json")
phases = load("results/nvtx-phases.json")
diff = load("results/amip-answer-diff.json")
repeats = load("results/sypd-repeats.json")
census = load("results/null-census.json")
treatment = load("results/treatment.json")
null_pair = load("results/experiments/water-solve-fusion/null-pair.json")

subs = treatment["submodules"]
# The arms must differ in this file and nothing else that runs.
assert subs["ClimaAtmos.jl-mod"]["ref"] == "pb/water-solve-fusion", subs["ClimaAtmos.jl-mod"]
assert subs["ClimaCore.jl-mod"]["sha"] == subs["ClimaCore.jl"]["sha"]
assert treatment["reproducible"], treatment["dirty_trees"]

out = {}
out["treatment"] = {
    "mod_atmos_sha": subs["ClimaAtmos.jl-mod"]["sha"][:9],
    "base_atmos_sha": subs["ClimaAtmos.jl"]["sha"][:9],
    "arms_differ_in": ", ".join(treatment["arms_differ_in"]),
}

b, m = summary["baseline"], summary["mod"]
latest = repeats["latest_treatment"]
gpus = sorted({g for a in latest["gpu_assignments"] for arm in a.values() for g in arm})
out["amip"] = {
    "baseline_sypd": round(b["sypd"], 4),
    "mod_sypd": round(m["sypd"], 4),
    "sypd_gain_pct": round(100 * (m["sypd"] / b["sypd"] - 1), 2),
    "baseline_step_s": round(b["walltime_per_step_s"], 5),
    "mod_step_s": round(m["walltime_per_step_s"], 5),
    "step_reduction_pct": round(summary["speedup_pct"], 2),
    "opposed": (m["sypd"] > b["sypd"]) == (m["walltime_per_step_s"] < b["walltime_per_step_s"]),
    "gpus": ", ".join(map(str, gpus)),
}
out["null"] = {
    "floor_pct": census["current_window_mean_pct"],
    "margin_points": latest["margin_over_null_points"],
}

by = phases["by_phase"]
ldiv = by["LinearAlgebra.ldiv!"]
saving = phases["baseline"]["device_ms"] - phases["mod"]["device_ms"]
out["device"] = {
    "change_pct": phases["device_change_pct"],
    "ldiv_share_of_saving_pct": round(100 * -ldiv["change_ms"] / saving, 1),
}
out["phases"] = {}
for short, name in (("ldiv", "LinearAlgebra.ldiv!"), ("jac", "update_jacobian!"), ("imp", "implicit_tendency!")):
    r = by[name]
    out["phases"].update({
        f"{short}_base_ms": r["baseline_ms"],
        f"{short}_mod_ms": r["mod_ms"],
        f"{short}_base_launches": r["baseline_launches"],
        f"{short}_mod_launches": r["mod_launches"],
    })

v = diff["variables"]


def worst_global_mean(v):
    """The largest global-mean change against spatial spread, and what it is relative to the mean."""
    s, name, day, d = max(
        (abs(d["global_mean_change_over_std"]), k, i, d) for k, s in v.items() for i, d in enumerate(s["days"])
    )
    return {
        "max_gm_variable": name.split("/")[-1],
        "max_gm_day": day + 1,
        "max_gm_pct_of_mean": round(100 * d["global_mean_change"] / d["global_mean_baseline"], 2),
    }


four = {k: s for k, s in v.items() if len(s["days"]) >= 4}
signs = [{(d["global_mean_change"] > 0) - (d["global_mean_change"] < 0) for d in s["days"]} for s in four.values()]
out["answers"] = {
    "n_variables": diff["n_variables"],
    "n_identical": diff["n_identical"],
    "max_day1_rms_over_std": round(diff["largest_day1"][0]["rms_over_std"], 3),
    "max_day1_variable": diff["largest_day1"][0]["variable"],
    "max_last_rms_over_std": round(diff["largest_last_day"][0]["rms_over_std"], 3),
    "ta_day1_rms_over_std": round(v["clima_atmos/ta"]["days"][0]["rms_over_std"], 5),
    "max_abs_global_mean_change_over_std": round(
        max(abs(d["global_mean_change_over_std"]) for s in v.values() for d in s["days"]), 4
    ),
    "tas_day4_global_mean_change_k": round(v["clima_atmos/tas"]["days"][3]["global_mean_change"], 4),
    **worst_global_mean(v),
    "n_four_day": len(four),
    "n_same_sign": sum(len(s) == 1 and 0 not in s for s in signs),
    "digests": diff["answer_digest"],
}
out["null_pair"] = {
    "n_variables": null_pair["n_variables"],
    "bitwise_identical": null_pair["bitwise_identical"],
}
assert out["null_pair"]["bitwise_identical"], "the null pair is not a null"

for name in ("growth.png", "zonal-means.png"):
    shutil.copy(f"results/amip-answer-diff/{name}", f"results/experiments/water-solve-fusion/{name}")

with open("results/docs/water-solve-fusion.json", "w") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
```

## Draft review comment

Not posted.
It is written for the user to post, edit or discard, and every figure in it is injected from the values above.

> From Claude: An independent measurement in case it helps to land part of this sooner. Taking only `src/prognostic_equations/implicit/water_coupled_solve.jl` from this PR's head (`1f158a63a`) onto current `main` (`8dee204fb`), with nothing else changed, the AMIP benchmark (he16, dt = 120 s, four simulated days, one A100) goes from <!-- calkit value key=amip.baseline_sypd path=results/docs/water-solve-fusion.json -->0.9855<!-- /calkit value --> to <!-- calkit value key=amip.mod_sypd path=results/docs/water-solve-fusion.json -->1.1277<!-- /calkit value --> SYPD, <!-- calkit value key=amip.sypd_gain_pct path=results/docs/water-solve-fusion.json -->14.43<!-- /calkit value -->% more throughput, or <!-- calkit value key=amip.step_reduction_pct path=results/docs/water-solve-fusion.json -->12.61<!-- /calkit value -->% less wall time per coupling step. The file builds on `main` alone: same struct and constructor, and only ClimaCore 1.1 APIs.
>
> The mechanism is the one the description names. On `main`, `is_debugging(::_WaterCoupledSolve) = true` from #5024 takes the whole `ldiv!` out of ClimaCore's fused column loop, not just the water part, because `is_debugging` recurses over the solver tree. With this file, `ldiv!` over 120 profiled steps goes from <!-- calkit value key=phases.ldiv_base_launches path=results/docs/water-solve-fusion.json -->257760<!-- /calkit value --> launches and <!-- calkit value key=phases.ldiv_base_ms path=results/docs/water-solve-fusion.json -->10242.0<!-- /calkit value --> ms of device time to <!-- calkit value key=phases.ldiv_mod_launches path=results/docs/water-solve-fusion.json -->480<!-- /calkit value --> launches and <!-- calkit value key=phases.ldiv_mod_ms path=results/docs/water-solve-fusion.json -->5302.1<!-- /calkit value --> ms, a drop that is <!-- calkit value key=device.ldiv_share_of_saving_pct path=results/docs/water-solve-fusion.json -->99.8<!-- /calkit value -->% of the device-time saving; the Jacobian update and implicit tendency are unchanged.
>
> As the description says, the answers change. Our AMIP runs are deterministic (two arms with different but bit-for-bit code wrote identical diagnostics), so the difference is the file's: <!-- calkit value key=answers.n_identical path=results/docs/water-solve-fusion.json -->5<!-- /calkit value --> of <!-- calkit value key=answers.n_variables path=results/docs/water-solve-fusion.json -->79<!-- /calkit value --> diagnostics are identical (the static ones), pointwise differences grow day over day, and no global mean moves by more than <!-- calkit value key=answers.max_abs_global_mean_change_over_std path=results/docs/water-solve-fusion.json -->0.0123<!-- /calkit value --> of its field's spatial standard deviation over the four days; the largest relative move is <!-- calkit value key=answers.max_gm_variable path=results/docs/water-solve-fusion.json -->swp<!-- /calkit value --> (snow water path) on day <!-- calkit value key=answers.max_gm_day path=results/docs/water-solve-fusion.json -->4<!-- /calkit value -->, at <!-- calkit value key=answers.max_gm_pct_of_mean path=results/docs/water-solve-fusion.json -->-2.16<!-- /calkit value -->% of its global mean. We have no perturbed-initial-condition reference, so that is "nothing stands out", not "within roundoff".
>
> One pair of runs on one GPU; the margin over our null floor is about <!-- calkit value key=null.margin_points path=results/docs/water-solve-fusion.json -->10.741<!-- /calkit value --> points, so the size is approximate but the sign is not.
