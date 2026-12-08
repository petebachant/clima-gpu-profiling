# What ClimaCore's automatic register cap is worth on the 2026-12-08 stack

CliMA/ClimaCore.jl#2720 compiles a kernel a second time at the edge of the occupancy band below it and keeps the cap when it is honored, buys warps and costs little local memory.
`docs/experiments/auto-register-cap.md` priced it on the 2026-11-16 stack, and two things it rested on have moved since.
Upstream has removed or rewritten most of the kernels it capped, and ClimaCore#2738 raised the default launch from one wave of blocks to sixteen, so every capped figure in the pull request was taken under a launch model main no longer uses.
This re-asks the same three questions on the current stack: what the policy caps, what that is worth on the device, and whether it changes any answer.

## Treatment

The two arms differ in ClimaCore alone.
The baseline is ClimaCore main at `6f13265a1` with `pb/kernel-names-call-site` merged in, so both arms name kernels by call site, on branch `pb/main-kernel-names-2026-12-08` (`a4bd2b4b1`).
The mod arm is that commit with #2720 merged in, on branch `pb/auto-cap-on-main-2026-12-08` (`a81bcc7f6`), and its diff against the baseline is #2720's diff exactly.
Both arms take ClimaAtmos main `ce5e1919c`, RRTMGP main `4b1290b2` and ClimaCoupler main, with no CloudMicrophysics source pin.
The policy is on by default, so the mod arm's profile and AMIP stages run it without any setting, and the baseline has no policy to turn off.

## What the policy decides

The census runs the coupled model with the policy on and dumps every decision it made, as `auto-register-cap.md` did.
It is taken at the shipped thresholds, so the arithmetic filters can be replayed at other settings from the record, but a kernel the residency filter declined never paid for its second compile (`docs/learnings.md` 8w).

```sh calkit stage name=census environment=clima outputs=[{path: results/experiments/auto-cap-on-main/census.toml, storage: git}] inputs=[scripts/census-auto-register-cap.jl, scripts/run-julia-script.sh, ClimaCore.jl-mod/src, ClimaCore.jl-mod/ext, ClimaAtmos.jl-mod/src, RRTMGP.jl-mod/src, ClimaCoupler.jl-mod/src, ClimaCoupler.jl-mod/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl-mod/experiments/AMIP/code_loading.jl, ClimaCoupler.jl-mod/config/benchmark_configs/amip_progedmf_1m_land_he16.yml, .calkit/env-locks/clima] scheduler={options: [--gpus=1, --time=90]}
#!/usr/bin/env bash
# The policy reads its settings in the extension's __init__, so they are set
# before the process starts; naming is what attributes a decision to a call site.
export CLIMA_AUTO_REGISTER_CAP=true
export CLIMA_NAME_CUDA_KERNELS_FROM_STACK_TRACE=true
mkdir -p results/experiments/auto-cap-on-main
bash scripts/run-julia-script.sh \
  --project=ClimaCoupler.jl-mod/experiments/AMIP \
  scripts/census-auto-register-cap.jl \
  --out results/experiments/auto-cap-on-main/census.toml \
  --config_file ClimaCoupler.jl-mod/config/benchmark_configs/amip_progedmf_1m_land_he16.yml
```

## Values

The device figures come from the standing nsys pair, aggregated over every kernel rather than the twenty rows of `results/top-kernels.csv`, which would leave the smaller capped kernels unpriced.
A kernel name is a call site, and one call site can compile to several specializations of which the policy caps only some, so a name the policy capped is priced whole and flagged when it also carries a declined specialization.

```python calkit stage name=values environment=py outputs=[{path: results/docs/auto-cap-on-main.json, storage: git}] inputs=[results/experiments/auto-cap-on-main/census.toml, results/nsys/baseline.sqlite, results/nsys/mod.sqlite, results/summary.json, results/null-census.json, results/amip-answer-diff.json, results/treatment.json, results/docs/auto-register-cap.json]
import json
import sqlite3
import tomllib
from collections import defaultdict

census = tomllib.load(open("results/experiments/auto-cap-on-main/census.toml", "rb"))
rows = list(census["decisions"].values())


# A call-site name carries the arm's checkout path, which is the only thing
# that differs between the arms' names, so both arms and the census are keyed
# on the baseline's spelling.
def profile_name(name):
    return name.replace("_jl_mod_", "_jl_")


def by_name(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    q = """select s.value, count(*), sum(k.end - k.start), group_concat(distinct k.registersPerThread)
           from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName group by 1"""
    out = {}
    for name, n, ns, regs in con.execute(q):
        key = profile_name(name)
        assert key not in out, f"two names map to {key}"
        out[key] = (n, ns / 1e6, regs)
    con.close()
    return out


base = by_name("results/nsys/baseline.sqlite")
mod = by_name("results/nsys/mod.sqlite")
device_base = sum(v[1] for v in base.values())
device_mod = sum(v[1] for v in mod.values())
paired = set(base) & set(mod)


decisions_by_name = defaultdict(list)
for r in rows:
    if r.get("kernel"):
        decisions_by_name[profile_name(r["kernel"])].append(r)

capped_names = sorted(
    {n for n, ds in decisions_by_name.items() if any(d["reason"] == "capped" for d in ds)},
    key=lambda n: -base.get(n, (0, 0.0))[1],
)
priced = [n for n in capped_names if n in paired]
capped_base = sum(base[n][1] for n in priced)
capped_mod = sum(mod[n][1] for n in priced)
untreated = paired - set(priced)
untreated_base = sum(base[n][1] for n in untreated)
untreated_mod = sum(mod[n][1] for n in untreated)
saving_ms = device_base - device_mod
capped_saving_ms = capped_base - capped_mod
untreated_drift_pct = 100.0 * (untreated_mod - untreated_base) / untreated_base


def passing(max_warps):
    return sum(1 for r in rows if r["warps_per_sm"] <= max_warps)


by_reason = census["by_reason"]
null = json.load(open("results/null-census.json"))
summary = json.load(open("results/summary.json"))
answers = json.load(open("results/amip-answer-diff.json"))
margin = summary["speedup_pct"] - null["current_window_mean_pct"]

values = {
    "census": {
        "specializations": census["n_specializations"],
        "capped": census["n_capped"],
        "already_resident": by_reason.get("already_resident", 0),
        "edge_too_far": by_reason.get("edge_too_far", 0),
        "spill_over_budget": by_reason.get("spill_over_budget", 0),
        "cap_not_honored": by_reason.get("cap_not_honored", 0),
        "buys_no_warps": by_reason.get("buys_no_warps", 0),
        "max_shed": census["max_shed"],
        "max_warps": census.get("max_warps", 16),
        "steps": census["steps"],
        "pass_filter_at_16": passing(16),
        "pass_filter_at_32": passing(32),
    },
    "capped_kernels": [
        {
            "kernel": n[:72],
            "decisions": [
                {
                    "reason": d["reason"],
                    "registers": d["registers"],
                    "cap": d.get("cap"),
                    "warps_before": d["warps_per_sm"],
                    "warps_after": d.get("capped_warps_per_sm"),
                    "local_before": d.get("local_bytes"),
                    "local_after": d.get("capped_local_bytes"),
                }
                for d in decisions_by_name[n]
            ],
            "shares_name_with_declined": any(d["reason"] != "capped" for d in decisions_by_name[n]),
            "registers_baseline": base[n][2],
            "registers_mod": mod[n][2],
            "launches": base[n][0],
            "baseline_ms": round(base[n][1], 1),
            "mod_ms": round(mod[n][1], 1),
            "change_pct": round(100.0 * (mod[n][1] - base[n][1]) / base[n][1], 2),
        }
        for n in priced
    ],
    "device": {
        "device_ms_baseline": round(device_base, 1),
        "device_ms": round(device_mod, 1),
        "capped_priced": len(priced),
        "capped_unpriced": len(capped_names) - len(priced),
        "capped_pct_of_device": round(100.0 * capped_base / device_base, 2),
        "saving_ms": round(saving_ms, 1),
        "saving_pct": round(100.0 * saving_ms / device_base, 3),
        "capped_saving_ms": round(capped_saving_ms, 1),
        "capped_saving_pct": round(100.0 * capped_saving_ms / capped_base, 2) if capped_base else None,
        "capped_share_of_saving_pct": round(100.0 * capped_saving_ms / saving_ms, 1) if saving_ms else None,
        "untreated_drift_pct": round(untreated_drift_pct, 3),
        "unpaired_names_baseline": len(set(base) - paired),
        "unpaired_names_mod": len(set(mod) - paired),
    },
    "wall_clock": {
        "sypd_pct": round(summary["speedup_pct"], 3),
        "nsys_pct": round(summary["nsys_speedup_pct"], 3),
        "null_floor_pct": null["current_window_mean_pct"],
        "null_spread_points": null["current_window_spread_points"],
        "margin_over_null_points": round(margin, 3),
        "margin_exceeds_null_spread": margin > null["current_window_spread_points"],
    },
    "answers": {
        "bitwise_identical": answers["bitwise_identical"],
        "n_variables": answers["n_variables"],
        "n_identical": answers["n_identical"],
    },
}


# One entry per capped call site, keyed by its function name (or its line when
# the call site has none), carrying the specialization the policy capped.
def label(n):
    return n.split("_FILE_")[0].rstrip("_") or n.rsplit("_src_", 1)[-1]


values["capped_by_function"] = {}
for n in priced:
    d = next(d for d in decisions_by_name[n] if d["reason"] == "capped")
    values["capped_by_function"][label(n)] = {
        "registers": d["registers"],
        "cap": d["cap"],
        "warps_before": d["warps_per_sm"],
        "warps_after": d["capped_warps_per_sm"],
        "pct_of_device": round(100.0 * base[n][1] / device_base, 2),
        "change_pct": round(100.0 * (mod[n][1] - base[n][1]) / base[n][1], 2),
    }

# The 2026-11-16 pricing this re-asks, for the comparison only.
prior = json.load(open("results/docs/auto-register-cap.json"))
values["prior"] = {
    "specializations": prior["census"]["specializations"],
    "capped": prior["census"]["capped"],
    "capped_pct_of_device": prior["device"]["capped_pct_of_device"],
    "saving_pct": prior["device"]["saving_pct"],
}
json.dump(values, open("results/docs/auto-cap-on-main.json", "w"), indent=2)
```

<!-- calkit values path=results/docs/auto-cap-on-main.json -->

## Result

### What it caps

Over a <!-- calkit value key=census.steps -->35<!-- /calkit value -->-step run the policy saw <!-- calkit value key=census.specializations -->696<!-- /calkit value --> specializations and capped <!-- calkit value key=census.capped -->3<!-- /calkit value -->, against <!-- calkit value key=prior.capped -->5<!-- /calkit value --> of <!-- calkit value key=prior.specializations -->690<!-- /calkit value --> on the 2026-11-16 stack.
It declined <!-- calkit value key=census.already_resident -->688<!-- /calkit value --> as already resident above <!-- calkit value key=census.max_warps -->16<!-- /calkit value --> warps per SM and <!-- calkit value key=census.edge_too_far -->5<!-- /calkit value --> because the edge below was more than <!-- calkit value key=census.max_shed -->12<!-- /calkit value --> registers away, and no kernel reached the honored, warp or spill gates and failed them.
So the residency filter still does all the selecting, as `docs/learnings.md` 8w found.

The three it capped are different kernels from the ones the pull request priced.
`set_environment_1m_tendency` goes from <!-- calkit value key=capped_by_function.set_environment_1m_tendency.registers -->105<!-- /calkit value --> to <!-- calkit value key=capped_by_function.set_environment_1m_tendency.cap -->96<!-- /calkit value --> registers and from <!-- calkit value key=capped_by_function.set_environment_1m_tendency.warps_before -->16<!-- /calkit value --> to <!-- calkit value key=capped_by_function.set_environment_1m_tendency.warps_after -->20<!-- /calkit value --> warps per SM, and is <!-- calkit value key=capped_by_function.set_environment_1m_tendency.pct_of_device format="{:.2f}" -->10.43<!-- /calkit value -->% of baseline device time.
`update_sgs_massflux_jacobian` goes from <!-- calkit value key=capped_by_function.update_sgs_massflux_jacobian.registers -->140<!-- /calkit value --> to <!-- calkit value key=capped_by_function.update_sgs_massflux_jacobian.cap -->128<!-- /calkit value --> registers and from <!-- calkit value key=capped_by_function.update_sgs_massflux_jacobian.warps_before -->12<!-- /calkit value --> to <!-- calkit value key=capped_by_function.update_sgs_massflux_jacobian.warps_after -->16<!-- /calkit value --> warps, and is <!-- calkit value key=capped_by_function.update_sgs_massflux_jacobian.pct_of_device format="{:.2f}" -->6.57<!-- /calkit value -->%.
A ClimaLand driver kernel goes from <!-- calkit value key=capped_by_function.shared_utilities_drivers_jl_L538.registers -->108<!-- /calkit value --> to <!-- calkit value key=capped_by_function.shared_utilities_drivers_jl_L538.cap -->96<!-- /calkit value --> and is <!-- calkit value key=capped_by_function.shared_utilities_drivers_jl_L538.pct_of_device format="{:.2f}" -->0.19<!-- /calkit value -->%.
Together the capped call sites are <!-- calkit value key=device.capped_pct_of_device format="{:.2f}" -->17.20<!-- /calkit value -->% of device time, against <!-- calkit value key=prior.capped_pct_of_device format="{:.2f}" -->25.74<!-- /calkit value -->% on the earlier stack.

### What it is worth on the device

The mod arm spends <!-- calkit value key=device.saving_pct format="{:.3f}" -->0.946<!-- /calkit value -->% less device time than the baseline, against <!-- calkit value key=prior.saving_pct format="{:.3f}" -->2.917<!-- /calkit value -->% on the earlier stack.
Of that saving, <!-- calkit value key=device.capped_share_of_saving_pct format="{:.1f}" -->98.2<!-- /calkit value -->% is in the capped call sites, while the untreated kernels move by <!-- calkit value key=device.untreated_drift_pct format="{:.3f}" -->-0.020<!-- /calkit value -->%, so the saving is the policy's and is resolved well above the profile's own drift.
`set_environment_1m_tendency` changes by <!-- calkit value key=capped_by_function.set_environment_1m_tendency.change_pct format="{:.2f}" -->-7.17<!-- /calkit value -->%, priced over its whole call site, which also carries an already-resident specialization the policy left alone.
`update_sgs_massflux_jacobian` changes by <!-- calkit value key=capped_by_function.update_sgs_massflux_jacobian.change_pct format="{:.2f}" -->-2.66<!-- /calkit value -->% and the ClimaLand kernel by <!-- calkit value key=capped_by_function.shared_utilities_drivers_jl_L538.change_pct format="{:.2f}" -->-3.02<!-- /calkit value -->%.
Both arms run main's multi-wave default launch, so these are the policy's figures under the launch model it would ship into.

### Wall clock and answers

The unprofiled AMIP pair moves SYPD by <!-- calkit value key=wall_clock.sypd_pct format="{:.3f}" -->-0.057<!-- /calkit value -->%, against a null floor of <!-- calkit value key=wall_clock.null_floor_pct format="{:.3f}" -->1.869<!-- /calkit value -->%, so a device saving this size cannot be seen on the wall clock and this pair says nothing about it either way.
The two arms wrote <!-- calkit value key=answers.n_identical -->79<!-- /calkit value --> of <!-- calkit value key=answers.n_variables -->79<!-- /calkit value --> diagnostic variables bitwise identical, so on this stack the caps change no answer.

<!-- /calkit values -->
