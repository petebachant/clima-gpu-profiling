# What CliMA/ClimaAtmos.jl#4993 does to AMIP throughput, stability and accuracy

CliMA/ClimaAtmos.jl#4993 replaces the implicit column tendencies with column physics that runs after each ARK step (a Lie split).
Turbulence, convection, microphysics and sedimentation leave the Newton solve, which keeps only the wave core and takes one iteration instead of two, and the column physics takes substeps of at most 60 s.
The PR asks for testing rather than review, so this document asks three questions of it on the AMIP benchmark: how much faster it runs, whether it stays stable, and whether its answers are worse.
Only the second has an answer: #4993 goes to NaN <!-- calkit value key=stability.first_nan_minutes path=results/docs/lie-split.json -->90<!-- /calkit value --> minutes into the benchmark, which leaves the other two unmeasurable.
It is a throwaway question, frozen on `main` and live at the tag that measured it.

## Treatment

The mod arm is ClimaAtmos at the head of #4993, <!-- calkit value key=treatment.mod_atmos_sha path=results/docs/lie-split.json -->af1c79e16<!-- /calkit value --> (branch `pb/pr4993-af1c79e16`, kept in case the PR is force-pushed), and the baseline is the commit it is based on, <!-- calkit value key=treatment.base_atmos_sha path=results/docs/lie-split.json -->5b76cd870<!-- /calkit value -->, which is ClimaAtmos v0.43.2.
`record-treatment` lists the arms as differing in <!-- calkit value key=treatment.arms_differ_in path=results/docs/lie-split.json -->ClimaAtmos.jl-mod, ClimaCoupler.jl-mod<!-- /calkit value -->, the Coupler only through the `[sources]` block that points each arm at its own checkouts.
In ClimaAtmos's `src`, the treatment changes <!-- calkit value key=treatment.src_files_changed path=results/docs/lie-split.json -->85<!-- /calkit value --> files, adding <!-- calkit value key=treatment.src_files_added path=results/docs/lie-split.json -->26<!-- /calkit value --> and deleting <!-- calkit value key=treatment.src_files_deleted path=results/docs/lie-split.json -->8<!-- /calkit value -->, for <!-- calkit value key=treatment.src_insertions path=results/docs/lie-split.json -->18720<!-- /calkit value --> lines added and <!-- calkit value key=treatment.src_deletions path=results/docs/lie-split.json -->13840<!-- /calkit value --> removed ([the diff](../../diffs/ClimaAtmos.jl.diff)).

#4993 needs CliMA/CloudMicrophysics.jl#862, which adds the coupled 1M and 2M cell steps its sweeps call.
Both arms take #862 at `21278c098` (branch `pb/cm862-21278c098`), so the arms differ only in ClimaAtmos.
#862 says its defaults are bitwise identical to CloudMicrophysics `main` except for 1M `TemperatureDependent` ice formation, and the benchmark uses the default `TemperatureDependentIceNumber`; that claim is not checked here.

The benchmark config is unchanged and sets none of the keys #4993 changes, so its new defaults apply: one Newton iteration (`max_newton_iters_ode`, previously 2) and 60 s physics substeps (`dt_physics_substep`), two per 120 s step.

## Runs

The benchmark pair is the project's standing unprofiled AMIP pair, four simulated days at dt = 120 s.
This document adds three reruns of the mod arm, declared below so that it owns them:

| Run | Arm | What it is for |
|---|---|---|
| `baseline` | `main` | The benchmark (standing `amip-baseline`) |
| `mod` | #4993 | The benchmark (standing `amip-mod`), which went to NaN |
| `mod-nancheck` | #4993 | The benchmark, NaN-checked every step with hourly snapshots, to find when |
| `mod-nanstep` | #4993 | The same with a snapshot every step, updraft included, up to the NaN |
| `mod-nanlocate` | #4993 | The same without the check, stopped two steps past the NaN, to find which columns |

Their configs are generated from the benchmark config by `scripts/make-amip-variants.py`, so they cannot drift from it, and they differ from it only in the NaN check, the snapshots and, for `mod-nanlocate`, the end time.
`scripts/locate-amip-nan.py` reduces the snapshots of the last two to `results/experiments/lie-split/nan-location.json`, since the model output itself is not kept.

## Stability

The benchmark run checks for NaN only every <!-- calkit value key=benchmark.check_step path=results/docs/lie-split.json -->1024<!-- /calkit value --> steps, and at its first check its whole density field was NaN: <!-- calkit value key=benchmark.all_nan path=results/docs/lie-split.json -->true<!-- /calkit value -->.
Rerun with a check every step, it stops at step <!-- calkit value key=stability.first_nan_step path=results/docs/lie-split.json -->45<!-- /calkit value -->, <!-- calkit value key=stability.first_nan_time path=results/docs/lie-split.json -->01:30<!-- /calkit value --> UTC on the first simulated day, with <!-- calkit value key=stability.nan_columns path=results/docs/lie-split.json -->36<!-- /calkit value --> of the model's <!-- calkit value key=stability.model_columns path=results/docs/lie-split.json -->24576<!-- /calkit value --> columns NaN at all <!-- calkit value key=stability.z_elem path=results/docs/lie-split.json -->79<!-- /calkit value --> levels.
The checked run and the unchecked one wrote identical snapshots of temperature, humidity, vertical velocity and TKE on every step before that: <!-- calkit value key=stability.checked_identical path=results/docs/lie-split.json -->true<!-- /calkit value -->.
So the failure is deterministic, and checking for it does not move it.

In the snapshots, which are remapped to a latitude-longitude grid of <!-- calkit value key=stability.total_cells path=results/docs/lie-split.json -->18432<!-- /calkit value --> cells, those columns are <!-- calkit value key=stability.cells_first path=results/docs/lie-split.json -->15<!-- /calkit value --> cells between <!-- calkit value key=stability.lat_min path=results/docs/lie-split.json -->19.9<!-- /calkit value --> and <!-- calkit value key=stability.lat_max path=results/docs/lie-split.json -->27.5<!-- /calkit value --> degrees north and <!-- calkit value key=stability.lon_min path=results/docs/lie-split.json -->129.1<!-- /calkit value --> and <!-- calkit value key=stability.lon_max path=results/docs/lie-split.json -->134.8<!-- /calkit value --> degrees east, over the western Pacific south of Japan.
One step later <!-- calkit value key=stability.cells_next path=results/docs/lie-split.json -->1487<!-- /calkit value --> cells are NaN, and two steps later <!-- calkit value key=stability.cells_after path=results/docs/lie-split.json -->7115<!-- /calkit value -->.
At the first NaN step every one of the <!-- calkit value key=stability.levels path=results/docs/lie-split.json -->79<!-- /calkit value --> levels in those cells is NaN, and so is precipitation (<!-- calkit value key=stability.pr_nan path=results/docs/lie-split.json -->true<!-- /calkit value -->), while surface temperature and the latent and sensible heat fluxes are still finite (<!-- calkit value key=stability.surface_finite path=results/docs/lie-split.json -->true<!-- /calkit value -->).

In the model state at that step, the updraft's vertical velocity is NaN on <!-- calkit value key=stability.u3_sgs_faces_nan path=results/docs/lie-split.json -->2880<!-- /calkit value --> faces, every face of the failing columns, but the grid-mean vertical velocity on only <!-- calkit value key=stability.u3_grid_faces_nan path=results/docs/lie-split.json -->72<!-- /calkit value -->.
A NaN that came out of the dynamical step would not leave most of the grid-mean vertical velocity finite while every cell-center variable in the column is NaN, so the NaN most likely enters in the column physics #4993 runs after it.
That is an inference from where the NaN is, not from the code, and which operation produces it is not established here.

On the <!-- calkit value key=stability.prior_steps path=results/docs/lie-split.json -->5<!-- /calkit value --> steps before, steps <!-- calkit value key=stability.first_prior_step path=results/docs/lie-split.json -->40<!-- /calkit value --> to <!-- calkit value key=stability.last_prior_step path=results/docs/lie-split.json -->44<!-- /calkit value -->, nothing set the failing cells apart from the <!-- calkit value key=stability.neighbor_cells path=results/docs/lie-split.json -->195<!-- /calkit value --> cells within <!-- calkit value key=stability.neighbor_deg path=results/docs/lie-split.json -->10<!-- /calkit value --> degrees of them:

- latent heat flux <!-- calkit value key=prior.hfls.failing_min path=results/docs/lie-split.json -->278<!-- /calkit value --> to <!-- calkit value key=prior.hfls.failing_max path=results/docs/lie-split.json -->354<!-- /calkit value --> W/m², inside the neighbors' <!-- calkit value key=prior.hfls.neighbor_min path=results/docs/lie-split.json -->4<!-- /calkit value --> to <!-- calkit value key=prior.hfls.neighbor_max path=results/docs/lie-split.json -->695<!-- /calkit value -->: <!-- calkit value key=prior.hfls.inside path=results/docs/lie-split.json -->true<!-- /calkit value -->;
- surface temperature <!-- calkit value key=prior.ts.failing_min path=results/docs/lie-split.json -->295.0<!-- /calkit value --> to <!-- calkit value key=prior.ts.failing_max path=results/docs/lie-split.json -->299.2<!-- /calkit value --> K, inside <!-- calkit value key=prior.ts.neighbor_min path=results/docs/lie-split.json -->269.5<!-- /calkit value --> to <!-- calkit value key=prior.ts.neighbor_max path=results/docs/lie-split.json -->301.8<!-- /calkit value -->: <!-- calkit value key=prior.ts.inside path=results/docs/lie-split.json -->true<!-- /calkit value -->;
- the column's largest updraft area fraction <!-- calkit value key=prior.arup.failing_min path=results/docs/lie-split.json -->0.11<!-- /calkit value --> to <!-- calkit value key=prior.arup.failing_max path=results/docs/lie-split.json -->0.17<!-- /calkit value -->, inside <!-- calkit value key=prior.arup.neighbor_min path=results/docs/lie-split.json -->0.03<!-- /calkit value --> to <!-- calkit value key=prior.arup.neighbor_max path=results/docs/lie-split.json -->0.37<!-- /calkit value -->: <!-- calkit value key=prior.arup.inside path=results/docs/lie-split.json -->true<!-- /calkit value -->;
- the column's largest TKE <!-- calkit value key=prior.tke.failing_min path=results/docs/lie-split.json -->0.65<!-- /calkit value --> to <!-- calkit value key=prior.tke.failing_max path=results/docs/lie-split.json -->1.16<!-- /calkit value --> m²/s², inside <!-- calkit value key=prior.tke.neighbor_min path=results/docs/lie-split.json -->0.11<!-- /calkit value --> to <!-- calkit value key=prior.tke.neighbor_max path=results/docs/lie-split.json -->4.03<!-- /calkit value -->: <!-- calkit value key=prior.tke.inside path=results/docs/lie-split.json -->true<!-- /calkit value -->;
- precipitation at most <!-- calkit value key=prior.precip.failing_max path=results/docs/lie-split.json -->1e-06<!-- /calkit value --> mm/h, effectively none, where the neighbors range from <!-- calkit value key=prior.precip.neighbor_min path=results/docs/lie-split.json -->2e-11<!-- /calkit value --> to <!-- calkit value key=prior.precip.neighbor_max path=results/docs/lie-split.json -->0.27<!-- /calkit value --> mm/h and <!-- calkit value key=prior.precip.global_pct_above path=results/docs/lie-split.json -->75.6<!-- /calkit value -->% of all cells had more.

Nor were they extreme for the globe: on the last finite step, <!-- calkit value key=prior.hfls.global_pct_above path=results/docs/lie-split.json -->1.6<!-- /calkit value -->% of all cells had a larger latent heat flux than the largest among them, <!-- calkit value key=prior.arup.global_pct_above path=results/docs/lie-split.json -->12.0<!-- /calkit value -->% a larger updraft fraction and <!-- calkit value key=prior.tke.global_pct_above path=results/docs/lie-split.json -->21.6<!-- /calkit value -->% a larger TKE.
So this is a single-step breakdown of an ordinary marine column, not an instability that grew.
Finding the operation needs one failing column's state on the last finite step, replayed through #4993's column physics alone, which is not done here.

## Throughput

Not measured.
The nsys profile takes <!-- calkit value key=throughput.n_steps path=results/docs/lie-split.json -->120<!-- /calkit value --> steps after <!-- calkit value key=throughput.warmup_steps path=results/docs/lie-split.json -->3<!-- /calkit value --> warmup steps, steps <!-- calkit value key=throughput.first_profiled path=results/docs/lie-split.json -->4<!-- /calkit value --> to <!-- calkit value key=throughput.last_profiled path=results/docs/lie-split.json -->123<!-- /calkit value -->, so <!-- calkit value key=throughput.nan_steps_profiled path=results/docs/lie-split.json -->79<!-- /calkit value --> of them run on a state that has NaN in it, and a NaN takes different branches through the physics than a number does.
Its figures for #4993 are not quoted, and the four-day run that would give SYPD did not finish.

## Accuracy

Not measured.
This document first declared a perturbed null, a dt = 30 s pair and a dt = 180 s pair, all scored against ERA5, and every one of them assumes the treatment survives the benchmark timestep, so they were withdrawn without being run.
`scripts/verify-amip-runs.py` and `scripts/fetch-era5-verification.py` remain for when it does.

## Stages

```python calkit stage name=variants environment=py outputs=[{path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_perturbed.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt30.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt180.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nancheck.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nanstep.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nanlocate.yml, storage: git}, {path: results/experiments/lie-split/config/roundoff-perturbation.toml, storage: git}] inputs=[scripts/make-amip-variants.py, ClimaCoupler.jl/config/benchmark_configs/amip_progedmf_1m_land_he16.yml, ClimaCoupler.jl-mod/config/benchmark_configs/amip_progedmf_1m_land_he16.yml]
import subprocess
import sys

subprocess.run(
    [sys.executable, "scripts/make-amip-variants.py", "--out-dir", "results/experiments/lie-split/config"],
    check=True,
)
```

```sh calkit stage name=mod-nancheck environment=clima inputs=[scripts/run-julia-script.sh, results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nancheck.yml, RRTMGP.jl-mod/src, RRTMGP.jl-mod/ext, ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl, ClimaCoupler.jl-mod/src, ClimaCoupler.jl-mod/config/atmos_configs/climaatmos_progedmf_1m.yml, ClimaCoupler.jl-mod/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl-mod/experiments/AMIP/code_loading.jl, ClimaCore.jl-mod/ext, ClimaCore.jl-mod/src, ClimaCore.jl-mod/lib, ClimaAtmos.jl-mod/src, ClimaAtmos.jl-mod/toml] scheduler={options: [--gpus=1, --time=120]}
#!/usr/bin/env bash
# The benchmark run that went to NaN, checked every step so it stops on the
# first one; its status is recorded and the stage succeeds either way.
bash scripts/run-julia-script.sh --project=ClimaCoupler.jl-mod/experiments/AMIP \
  ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl \
  --config_file results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nancheck.yml \
  --job_id lie-split-mod-nancheck
echo "stability-probe exit status: $?"
```

```sh calkit stage name=mod-nanstep environment=clima inputs=[scripts/run-julia-script.sh, results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nanstep.yml, RRTMGP.jl-mod/src, RRTMGP.jl-mod/ext, ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl, ClimaCoupler.jl-mod/src, ClimaCoupler.jl-mod/config/atmos_configs/climaatmos_progedmf_1m.yml, ClimaCoupler.jl-mod/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl-mod/experiments/AMIP/code_loading.jl, ClimaCore.jl-mod/ext, ClimaCore.jl-mod/src, ClimaCore.jl-mod/lib, ClimaAtmos.jl-mod/src, ClimaAtmos.jl-mod/toml] scheduler={options: [--gpus=1, --time=120]}
#!/usr/bin/env bash
# The same run with a snapshot every step, to find where the NaN starts; its
# status is recorded and the stage succeeds either way.
bash scripts/run-julia-script.sh --project=ClimaCoupler.jl-mod/experiments/AMIP \
  ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl \
  --config_file results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nanstep.yml \
  --job_id lie-split-mod-nanstep
echo "stability-probe exit status: $?"
```

```sh calkit stage name=mod-nanlocate environment=clima inputs=[scripts/run-julia-script.sh, results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nanlocate.yml, RRTMGP.jl-mod/src, RRTMGP.jl-mod/ext, ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl, ClimaCoupler.jl-mod/src, ClimaCoupler.jl-mod/config/atmos_configs/climaatmos_progedmf_1m.yml, ClimaCoupler.jl-mod/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl-mod/experiments/AMIP/code_loading.jl, ClimaCore.jl-mod/ext, ClimaCore.jl-mod/src, ClimaCore.jl-mod/lib, ClimaAtmos.jl-mod/src, ClimaAtmos.jl-mod/toml] scheduler={options: [--gpus=1, --time=120]}
#!/usr/bin/env bash
# The same run unchecked and stopped just past the NaN, so the snapshots
# include it; its status is recorded and the stage succeeds either way.
bash scripts/run-julia-script.sh --project=ClimaCoupler.jl-mod/experiments/AMIP \
  ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl \
  --config_file results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nanlocate.yml \
  --job_id lie-split-mod-nanlocate
echo "stability-probe exit status: $?"
```

```python calkit stage name=nan-location environment=nc outputs=[{path: results/experiments/lie-split/nan-location.json, storage: git}] inputs=[scripts/locate-amip-nan.py, .calkit/scheduler/logs/lie-split/mod-nanlocate.out, .calkit/scheduler/logs/lie-split/mod-nanstep.out]
import subprocess
import sys

subprocess.run(
    [sys.executable, "scripts/locate-amip-nan.py",
     "--unchecked", "lie-split-mod-nanlocate", "--checked", "lie-split-mod-nanstep",
     "--out", "results/experiments/lie-split/nan-location.json"],
    check=True,
)
```

## Values

```python calkit stage name=values environment=py outputs=[{path: results/docs/lie-split.json, storage: git}] inputs=[results/treatment.json, diffs/ClimaAtmos.jl.diff, scripts/run.jl, .calkit/scheduler/logs/amip-mod.out, .calkit/scheduler/logs/lie-split/mod-nancheck.out, results/experiments/lie-split/nan-location.json]
import json
import re


def load(p):
    with open(p) as f:
        return json.load(f)


treatment = load("results/treatment.json")
loc = load("results/experiments/lie-split/nan-location.json")

subs = treatment["submodules"]
assert subs["ClimaAtmos.jl-mod"]["sha"].startswith("af1c79e16"), subs["ClimaAtmos.jl-mod"]
assert subs["ClimaAtmos.jl"]["sha"].startswith("5b76cd870"), subs["ClimaAtmos.jl"]
assert subs["ClimaCore.jl-mod"]["sha"] == subs["ClimaCore.jl"]["sha"]
assert treatment["reproducible"], treatment["dirty_trees"]

# File and line counts of the treatment in ClimaAtmos's src, from make-diffs.
files = {}
with open("diffs/ClimaAtmos.jl.diff", errors="replace") as f:
    current = None
    for line in f:
        if line.startswith("diff --git "):
            # Paths start with the arm's directory, ClimaAtmos.jl or ClimaAtmos.jl-mod.
            m = re.match(r"diff --git a/[^/]+/(\S+) b/[^/]+/(\S+)", line)
            current = m.group(2) if m.group(2).startswith("src/") else None
            if current:
                files[current] = {"status": "M", "add": 0, "del": 0}
        elif current is None:
            continue
        elif line.startswith("new file mode"):
            files[current]["status"] = "A"
        elif line.startswith("deleted file mode"):
            files[current]["status"] = "D"
        elif line.startswith("+") and not line.startswith("+++"):
            files[current]["add"] += 1
        elif line.startswith("-") and not line.startswith("---"):
            files[current]["del"] += 1

assert files, "no src files parsed from the diff"
out = {}
out["treatment"] = {
    "mod_atmos_sha": subs["ClimaAtmos.jl-mod"]["sha"][:9],
    "base_atmos_sha": subs["ClimaAtmos.jl"]["sha"][:9],
    "arms_differ_in": ", ".join(treatment["arms_differ_in"]),
    "src_files_changed": len(files),
    "src_files_added": sum(f["status"] == "A" for f in files.values()),
    "src_files_deleted": sum(f["status"] == "D" for f in files.values()),
    "src_insertions": sum(f["add"] for f in files.values()),
    "src_deletions": sum(f["del"] for f in files.values()),
}

# ClimaAtmos's NaN check logs one line per field it finds NaN in.
NAN_LINE = re.compile(r"NaN found on rank \d+ in (\S+): (\d+) / (\d+) elements \(t = ([\d.]+) seconds")


def nan_report(log):
    with open(log, errors="replace") as f:
        text = f.read()
    found = {}
    for name, n, total, t in NAN_LINE.findall(text):
        found.setdefault(name, (int(n), int(total), float(t)))
    dt = float(re.search(r'"dt" => "(\d+)secs"', text).group(1))
    z_elem = int(re.search(r'"z_elem" => (\d+)', text).group(1))
    return found, dt, z_elem


bench, bench_dt, _ = nan_report(".calkit/scheduler/logs/amip-mod.out")
n, total, t = bench["Y.c.ρ"]
out["benchmark"] = {
    "check_step": round(t / bench_dt),
    "all_nan": n == total,
}

check, dt, z_elem = nan_report(".calkit/scheduler/logs/lie-split/mod-nancheck.out")
n_rho, cells, t = check["Y.c.ρ"]
assert n_rho % z_elem == 0 and cells % z_elem == 0, (n_rho, cells, z_elem)
nan_columns, model_columns = n_rho // z_elem, cells // z_elem
step = round(t / dt)
assert step == loc["first_nan_step"] and dt == loc["dt_s"], (step, loc["first_nan_step"])
u3_grid = check["Y.f.u₃"][0]
u3_sgs = check["Y.f.sgsʲs"][0]
# The updraft carries one face field, its vertical velocity.
assert u3_sgs == nan_columns * (z_elem + 1), (u3_sgs, nan_columns)

surface = loc["failing"]["surface"]
by_step = loc["nan_cells_by_step"]
out["stability"] = {
    "first_nan_step": step,
    "first_nan_minutes": round(t / 60),
    "first_nan_time": loc["first_nan_time"].split("T")[1],
    "nan_columns": nan_columns,
    "model_columns": model_columns,
    "z_elem": z_elem,
    "checked_identical": all(loc["checked_identical_before_nan"].values()),
    "total_cells": loc["total_cells"],
    "cells_first": by_step[str(step)],
    "cells_next": by_step[str(step + 1)],
    "cells_after": by_step[str(step + 2)],
    "lat_min": round(loc["failing"]["lat_min"], 1),
    "lat_max": round(loc["failing"]["lat_max"], 1),
    "lon_min": round(loc["failing"]["lon_min"], 1),
    "lon_max": round(loc["failing"]["lon_max"], 1),
    "levels": loc["failing"]["levels"],
    "pr_nan": surface["pr"]["nan_fraction"] == 1.0,
    "surface_finite": all(surface[k]["nan_fraction"] == 0.0 for k in ("hfls", "hfss", "ts")),
    "u3_sgs_faces_nan": u3_sgs,
    "u3_grid_faces_nan": u3_grid,
    "prior_steps": loc["prior_steps"],
    "first_prior_step": step - loc["prior_steps"],
    "last_prior_step": step - 1,
    "neighbor_cells": loc["neighbors"]["n_cells"],
    "neighbor_deg": round(loc["neighbors"]["deg"]),
}
assert loc["failing"]["levels_nan_min"] == loc["failing"]["levels"]
assert loc["nan_cells_before_first"] == 0

digits = {"hfls": 0, "ts": 1, "arup": 2, "tke": 2}
source = {"hfls": "hfls", "ts": "ts", "arup": "arup_column_max", "tke": "tke_column_max"}
out["prior"] = {}
for key, name in source.items():
    p = loc["prior"][name]
    r = lambda x: round(x, digits[key]) if digits[key] else round(x)
    out["prior"][key] = {
        "failing_min": r(p["failing_min"]),
        "failing_max": r(p["failing_max"]),
        "neighbor_min": r(p["neighbor_min"]),
        "neighbor_max": r(p["neighbor_max"]),
        "inside": p["inside_neighbor_range"],
        "global_pct_above": round(p["global_pct_above_failing_max"], 1),
    }
precip = loc["prior"]["precip_mm_h"]
out["prior"]["precip"] = {
    "failing_max": f"{precip['failing_max']:.1g}",
    "neighbor_min": f"{precip['neighbor_min']:.1g}",
    "neighbor_max": round(precip["neighbor_max"], 2),
    "global_pct_above": round(precip["global_pct_above_failing_max"], 1),
}

with open("scripts/run.jl") as f:
    run_jl = f.read()
warmup = int(re.search(r"^n_warmup_steps = (\d+)$", run_jl, re.M).group(1))
n_steps = int(re.search(r"^n_steps = (\d+)$", run_jl, re.M).group(1))
out["throughput"] = {
    "warmup_steps": warmup,
    "n_steps": n_steps,
    "first_profiled": warmup + 1,
    "last_profiled": warmup + n_steps,
    "nan_steps_profiled": max(0, warmup + n_steps - step + 1),
}

with open("results/docs/lie-split.json", "w") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
```
