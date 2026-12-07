# What CliMA/ClimaAtmos.jl#4993 does to AMIP throughput, stability and accuracy

CliMA/ClimaAtmos.jl#4993 replaces the implicit column tendencies with column physics that runs after each ARK step (a Lie split).
Turbulence, convection, microphysics and sedimentation leave the Newton solve, which keeps only the wave core and takes one iteration instead of two, and the column physics takes substeps of at most 60 s.
The PR asks for testing rather than review, so this document asks three questions of it on the AMIP benchmark: how much faster it runs, whether it stays stable, and whether its answers are worse.
It is a throwaway question, frozen on `main` and live at the tag that measured it.

## Treatment

The mod arm is ClimaAtmos at the head of #4993, <!-- calkit value key=treatment.mod_atmos_sha path=results/docs/lie-split.json -->0<!-- /calkit value --> (branch `pb/pr4993-af1c79e16`, kept in case the PR is force-pushed), and the baseline is the commit it is based on, <!-- calkit value key=treatment.base_atmos_sha path=results/docs/lie-split.json -->0<!-- /calkit value -->, which is ClimaAtmos v0.43.2.
`record-treatment` lists the arms as differing in <!-- calkit value key=treatment.arms_differ_in path=results/docs/lie-split.json -->x<!-- /calkit value -->, the Coupler only through the `[sources]` block that points each arm at its own checkouts.
In ClimaAtmos's `src`, the treatment changes <!-- calkit value key=treatment.src_files_changed path=results/docs/lie-split.json -->0<!-- /calkit value --> files, adding <!-- calkit value key=treatment.src_files_added path=results/docs/lie-split.json -->0<!-- /calkit value --> and deleting <!-- calkit value key=treatment.src_files_deleted path=results/docs/lie-split.json -->0<!-- /calkit value -->, for <!-- calkit value key=treatment.src_insertions path=results/docs/lie-split.json -->0<!-- /calkit value --> lines added and <!-- calkit value key=treatment.src_deletions path=results/docs/lie-split.json -->0<!-- /calkit value --> removed ([the diff](../../diffs/ClimaAtmos.jl.diff)).

#4993 needs CliMA/CloudMicrophysics.jl#862, which adds the coupled 1M and 2M cell steps its sweeps call.
Both arms take #862 at `21278c098` (branch `pb/cm862-21278c098`), so the arms differ only in ClimaAtmos.
#862 says its defaults are bitwise identical to CloudMicrophysics `main` except for 1M `TemperatureDependent` ice formation, and the benchmark uses the default `TemperatureDependentIceNumber`.
That claim is checkable here: the baseline's answer digest is <!-- calkit value key=answers.baseline_digest path=results/docs/lie-split.json -->x<!-- /calkit value -->, against <!-- calkit value key=answers.previous_baseline_digest path=results/docs/lie-split.json -->x<!-- /calkit value --> for the previous pass's baseline, which had registry CloudMicrophysics and ClimaAtmos one release earlier, so the two baselines are bitwise identical: <!-- calkit value key=answers.baseline_unchanged path=results/docs/lie-split.json -->x<!-- /calkit value -->.

The benchmark config is unchanged and sets none of the keys #4993 changes, so its new defaults apply: one Newton iteration (`max_newton_iters_ode`, previously 2) and 60 s physics substeps (`dt_physics_substep`), two per 120 s step.

## Runs

The throughput figures and the benchmark-timestep pair come from the project's standing stages: the nsys pair over 120 profiled steps and the unprofiled AMIP pair over four simulated days at dt = 120 s.
This document adds eight more AMIP runs, declared below so that it owns them:

| Run | Arm | dt | What it is for |
|---|---|---|---|
| `baseline` | `main` | 120 s | The benchmark (standing `amip-baseline`) |
| `mod` | #4993 | 120 s | The benchmark (standing `amip-mod`) |
| `baseline-perturbed` | `main` | 120 s | The null: dry-air molar mass moved by one part per million, a roundoff-sized seed |
| `baseline-dt30` | `main` | 30 s | A reference for the baseline's time-step error |
| `mod-dt30` | #4993 | 30 s | A reference for #4993's time-step error |
| `baseline-dt180` | `main` | 180 s | Stability at the timestep upstream's nightly AMIP now uses |
| `mod-dt180` | #4993 | 180 s | The same for #4993 |
| `mod-nancheck` | #4993 | 120 s | The benchmark, NaN-checked every step with hourly snapshots, to find when `mod` went to NaN |
| `mod-nanstep` | #4993 | 120 s | The same with a snapshot every step, updraft included, up to the NaN |
| `mod-nanlocate` | #4993 | 120 s | The same without the check, stopped two steps past the NaN, to find which columns |

AMIP runs here are deterministic, and `perturb_initstate` only applies to idealized setups, so without the perturbed run there is nothing to say whether a difference between arms is larger than chaos would make it.
The variant configs are generated from the benchmark config by `scripts/make-amip-variants.py`, so they cannot drift from it.
The dt = 180 s runs record their exit status instead of failing, since a run that dies there is the result.

Every run is scored against ERA5 over the same four days: WeatherBench2's public copy, 6-hourly at 1.5 degrees, read anonymously from Google Cloud by `scripts/fetch-era5-verification.py`.
That copy's radiative fluxes are missing for 2010, so radiation is not scored.
`scripts/verify-amip-runs.py` does the scoring and the run-to-run comparison.

<!-- RESULTS: Throughput, Stability, Accuracy and the draft comment go here once the runs are in. -->

## Stages

```python calkit stage name=variants environment=py outputs=[{path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_perturbed.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt30.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt180.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nancheck.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nanstep.yml, storage: git}, {path: results/experiments/lie-split/config/amip_progedmf_1m_land_he16_nanlocate.yml, storage: git}, {path: results/experiments/lie-split/config/roundoff-perturbation.toml, storage: git}] inputs=[scripts/make-amip-variants.py, ClimaCoupler.jl/config/benchmark_configs/amip_progedmf_1m_land_he16.yml, ClimaCoupler.jl-mod/config/benchmark_configs/amip_progedmf_1m_land_he16.yml]
import subprocess
import sys

subprocess.run(
    [sys.executable, "scripts/make-amip-variants.py", "--out-dir", "results/experiments/lie-split/config"],
    check=True,
)
```

```python calkit stage name=era5 environment=era5 outputs=[data/era5/era5-wb2-1p5deg-20100101-20100105.nc] inputs=[scripts/fetch-era5-verification.py]
import subprocess
import sys

subprocess.run(
    [sys.executable, "scripts/fetch-era5-verification.py", "--out", "data/era5/era5-wb2-1p5deg-20100101-20100105.nc"],
    check=True,
)
```

```sh calkit stage name=baseline-perturbed environment=clima inputs=[scripts/run-julia-script.sh, results/experiments/lie-split/config/amip_progedmf_1m_land_he16_perturbed.yml, results/experiments/lie-split/config/roundoff-perturbation.toml, RRTMGP.jl/src, RRTMGP.jl/ext, ClimaCoupler.jl/experiments/AMIP/run_simulation.jl, ClimaCoupler.jl/src, ClimaCoupler.jl/config/atmos_configs/climaatmos_progedmf_1m.yml, ClimaCoupler.jl/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl/experiments/AMIP/code_loading.jl, ClimaCore.jl/ext, ClimaCore.jl/src, ClimaCore.jl/lib, ClimaAtmos.jl/src, ClimaAtmos.jl/toml] scheduler={options: [--gpus=1, --time=120]}
#!/usr/bin/env bash
bash scripts/run-julia-script.sh --project=ClimaCoupler.jl/experiments/AMIP \
  ClimaCoupler.jl/experiments/AMIP/run_simulation.jl \
  --config_file results/experiments/lie-split/config/amip_progedmf_1m_land_he16_perturbed.yml \
  --job_id lie-split-baseline-perturbed
```

```sh calkit stage name=baseline-dt30 environment=clima inputs=[scripts/run-julia-script.sh, results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt30.yml, RRTMGP.jl/src, RRTMGP.jl/ext, ClimaCoupler.jl/experiments/AMIP/run_simulation.jl, ClimaCoupler.jl/src, ClimaCoupler.jl/config/atmos_configs/climaatmos_progedmf_1m.yml, ClimaCoupler.jl/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl/experiments/AMIP/code_loading.jl, ClimaCore.jl/ext, ClimaCore.jl/src, ClimaCore.jl/lib, ClimaAtmos.jl/src, ClimaAtmos.jl/toml] scheduler={options: [--gpus=1, --time=240]}
#!/usr/bin/env bash
bash scripts/run-julia-script.sh --project=ClimaCoupler.jl/experiments/AMIP \
  ClimaCoupler.jl/experiments/AMIP/run_simulation.jl \
  --config_file results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt30.yml \
  --job_id lie-split-baseline-dt30
```

```sh calkit stage name=mod-dt30 environment=clima inputs=[scripts/run-julia-script.sh, results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt30.yml, RRTMGP.jl-mod/src, RRTMGP.jl-mod/ext, ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl, ClimaCoupler.jl-mod/src, ClimaCoupler.jl-mod/config/atmos_configs/climaatmos_progedmf_1m.yml, ClimaCoupler.jl-mod/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl-mod/experiments/AMIP/code_loading.jl, ClimaCore.jl-mod/ext, ClimaCore.jl-mod/src, ClimaCore.jl-mod/lib, ClimaAtmos.jl-mod/src, ClimaAtmos.jl-mod/toml] scheduler={options: [--gpus=1, --time=240]}
#!/usr/bin/env bash
bash scripts/run-julia-script.sh --project=ClimaCoupler.jl-mod/experiments/AMIP \
  ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl \
  --config_file results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt30.yml \
  --job_id lie-split-mod-dt30
```

```sh calkit stage name=baseline-dt180 environment=clima inputs=[scripts/run-julia-script.sh, results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt180.yml, RRTMGP.jl/src, RRTMGP.jl/ext, ClimaCoupler.jl/experiments/AMIP/run_simulation.jl, ClimaCoupler.jl/src, ClimaCoupler.jl/config/atmos_configs/climaatmos_progedmf_1m.yml, ClimaCoupler.jl/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl/experiments/AMIP/code_loading.jl, ClimaCore.jl/ext, ClimaCore.jl/src, ClimaCore.jl/lib, ClimaAtmos.jl/src, ClimaAtmos.jl/toml] scheduler={options: [--gpus=1, --time=120]}
#!/usr/bin/env bash
# A run that dies at this timestep is the result, so its status is recorded
# and the stage succeeds either way.
bash scripts/run-julia-script.sh --project=ClimaCoupler.jl/experiments/AMIP \
  ClimaCoupler.jl/experiments/AMIP/run_simulation.jl \
  --config_file results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt180.yml \
  --job_id lie-split-baseline-dt180
echo "stability-probe exit status: $?"
```

```sh calkit stage name=mod-dt180 environment=clima inputs=[scripts/run-julia-script.sh, results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt180.yml, RRTMGP.jl-mod/src, RRTMGP.jl-mod/ext, ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl, ClimaCoupler.jl-mod/src, ClimaCoupler.jl-mod/config/atmos_configs/climaatmos_progedmf_1m.yml, ClimaCoupler.jl-mod/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl-mod/experiments/AMIP/code_loading.jl, ClimaCore.jl-mod/ext, ClimaCore.jl-mod/src, ClimaCore.jl-mod/lib, ClimaAtmos.jl-mod/src, ClimaAtmos.jl-mod/toml] scheduler={options: [--gpus=1, --time=120]}
#!/usr/bin/env bash
# A run that dies at this timestep is the result, so its status is recorded
# and the stage succeeds either way.
bash scripts/run-julia-script.sh --project=ClimaCoupler.jl-mod/experiments/AMIP \
  ClimaCoupler.jl-mod/experiments/AMIP/run_simulation.jl \
  --config_file results/experiments/lie-split/config/amip_progedmf_1m_land_he16_dt180.yml \
  --job_id lie-split-mod-dt180
echo "stability-probe exit status: $?"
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

```python calkit stage name=verify environment=era5 outputs=[{path: results/experiments/lie-split/verification.json, storage: git}, {path: results/experiments/lie-split/era5-rmse.png, storage: git}, {path: results/experiments/lie-split/pair-distances.png, storage: git}] inputs=[scripts/verify-amip-runs.py, data/era5/era5-wb2-1p5deg-20100101-20100105.nc, .calkit/scheduler/logs/amip-baseline.out, .calkit/scheduler/logs/amip-mod.out, .calkit/scheduler/logs/lie-split/baseline-perturbed.out, .calkit/scheduler/logs/lie-split/baseline-dt30.out, .calkit/scheduler/logs/lie-split/mod-dt30.out, .calkit/scheduler/logs/lie-split/baseline-dt180.out, .calkit/scheduler/logs/lie-split/mod-dt180.out]
import subprocess
import sys

logs = ".calkit/scheduler/logs"
runs = {
    "baseline": f"{logs}/amip-baseline.out",
    "mod": f"{logs}/amip-mod.out",
    "baseline-perturbed": f"{logs}/lie-split/baseline-perturbed.out",
    "baseline-dt30": f"{logs}/lie-split/baseline-dt30.out",
    "mod-dt30": f"{logs}/lie-split/mod-dt30.out",
    "baseline-dt180": f"{logs}/lie-split/baseline-dt180.out",
    "mod-dt180": f"{logs}/lie-split/mod-dt180.out",
}
# Each pair is (a, b): the distance of a from b.
pairs = {
    "null": ("baseline-perturbed", "baseline"),
    "treatment": ("mod", "baseline"),
    "treatment-at-dt30": ("mod-dt30", "baseline-dt30"),
    "baseline-dt-error": ("baseline", "baseline-dt30"),
    "mod-dt-error": ("mod", "mod-dt30"),
    "baseline-dt180": ("baseline-dt180", "baseline"),
    "mod-dt180": ("mod-dt180", "mod"),
}
cmd = [sys.executable, "scripts/verify-amip-runs.py", "--reference", "baseline",
       "--era5", "data/era5/era5-wb2-1p5deg-20100101-20100105.nc",
       "--out", "results/experiments/lie-split/verification.json",
       "--fig-dir", "results/experiments/lie-split"]
for name, log in runs.items():
    cmd += ["--run", f"{name}={log}"]
for label, (a, b) in pairs.items():
    cmd += ["--pair", f"{label}={a},{b}"]
subprocess.run(cmd, check=True)
```

## Values

```python calkit stage name=values environment=py outputs=[{path: results/docs/lie-split.json, storage: git}] inputs=[results/summary.json, results/nvtx-phases.json, results/amip-answer-diff.json, results/sypd-repeats.json, results/null-census.json, results/treatment.json, results/docs/pr4985.json, diffs/ClimaAtmos.jl.diff, results/experiments/lie-split/verification.json]
import json
import re


def load(p):
    with open(p) as f:
        return json.load(f)


summary = load("results/summary.json")
phases = load("results/nvtx-phases.json")
diff = load("results/amip-answer-diff.json")
repeats = load("results/sypd-repeats.json")
census = load("results/null-census.json")
treatment = load("results/treatment.json")
previous = load("results/docs/pr4985.json")
verification = load("results/experiments/lie-split/verification.json")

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
            m = re.match(r"diff --git a/(\S+) b/(\S+)", line)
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

b, m = summary["baseline"], summary["mod"]
latest = repeats["latest_treatment"]
out["amip"] = {
    "baseline_sypd": round(b["sypd"], 4),
    "mod_sypd": round(m["sypd"], 4),
    "sypd_gain_pct": round(100 * (m["sypd"] / b["sypd"] - 1), 2),
    "baseline_step_s": round(b["walltime_per_step_s"], 5),
    "mod_step_s": round(m["walltime_per_step_s"], 5),
    "step_reduction_pct": round(summary["speedup_pct"], 2),
    "opposed": (m["sypd"] > b["sypd"]) == (m["walltime_per_step_s"] < b["walltime_per_step_s"]),
}
out["null"] = {
    "floor_pct": census["current_window_mean_pct"],
    "margin_points": latest["margin_over_null_points"],
}
out["device"] = {
    "change_pct": phases["device_change_pct"],
    "base_launches": phases["baseline"]["launches"],
    "mod_launches": phases["mod"]["launches"],
}

out["answers"] = {
    "n_variables": diff["n_variables"],
    "n_identical": diff["n_identical"],
    "baseline_digest": diff["answer_digest"]["baseline"],
    "previous_baseline_digest": previous["answers"]["baseline_digest"],
    "baseline_unchanged": diff["answer_digest"]["baseline"] == previous["answers"]["baseline_digest"],
}

runs = verification["runs"]
out["runs"] = {}
for name, r in runs.items():
    s = r.get("stability") or {}
    out["runs"][name.replace("-", "_")] = {
        "completed": r["completed"],
        "days": r["days"],
        "exit_status": "none" if r["exit_status"] is None else r["exit_status"],
        "sypd": None if r["sypd"] is None else round(r["sypd"], 4),
        "step_s": None if r["walltime_per_step_s"] is None else round(r["walltime_per_step_s"], 5),
        "non_finite": s.get("non_finite"),
        "hus_negative_pct": None if "hus" not in s.get("negative_fraction", {}) else round(100 * s["negative_fraction"]["hus"], 3),
        "max_abs_wa": None if "max_abs_wa_m_s" not in s else round(s["max_abs_wa_m_s"], 3),
    }

pairs = verification["pairs"]
out["pairs"] = {}
for label, p in pairs.items():
    if p["available"]:
        out["pairs"][label.replace("-", "_")] = {
            f"day{i + 1}": round(x, 4) for i, x in enumerate(p["median_rms_over_std"])
        }

era5 = verification["era5"]
out["era5"] = {}
for name, scores in era5.items():
    out["era5"][name.replace("-", "_")] = {
        key: {"day1": round(s["rmse"][0], 4), "day4": round(s["rmse"][-1], 4), "bias_day4": round(s["bias"][-1], 4)}
        for key, s in scores.items()
    }
out["persistence"] = {
    key: {"day1": round(s["rmse"][0], 4), "day4": round(s["rmse"][-1], 4)}
    for key, s in verification["persistence"].items()
}

with open("results/docs/lie-split.json", "w") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
```
