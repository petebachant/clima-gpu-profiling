# The level-aligned thread order and the register cap, together

Two accuracy-neutral levers on the 1M SGS closure had each been measured alone and neither cleared the wall-clock null floor: the level-aligned thread order of `docs/experiments/sgs-thread-order.md` and the automatic register cap of `docs/experiments/auto-register-cap.md`.
This measures them as a 2x2, because they are not independent --- the thread-order experiment's own profile recorded `registers_baseline = 136, registers_mod = 128`, so the reorder moves the register count by itself, which is the quantity the cap sets.
One combined arm could not have attributed a null between them.

The cap value is 96, not the 128 the earlier branch carried.
On this stack the kernel compiles to 104 registers uncapped, which is already inside the 97-128 band, so `Val(128)` is inert; 96 is the band edge below, and a compile-only probe found it honored at 96 registers and 320 B of spill against 104 and 296 B, trading 24 bytes of spill for a quarter more warps.

## Measurement

```sh calkit stage name=order-and-cap environment=clima outputs=[{path: results/experiments/order-and-cap/order-and-cap.toml, storage: git}] inputs=[scripts/measure-order-and-cap.jl, scripts/run-julia-script.sh, ClimaAtmos.jl-mod/src, ClimaCore.jl-mod/src, ClimaCore.jl-mod/ext, ClimaCoupler.jl-mod/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl-mod/experiments/AMIP/code_loading.jl, ClimaCoupler.jl-mod/config/benchmark_configs/amip_progedmf_1m_land_he16.yml, ClimaCoupler.jl-mod/config/atmos_configs/climaatmos_progedmf_1m.yml] scheduler={options: [--gpus=1, --time=120]}
#!/usr/bin/env bash
bash scripts/run-julia-script.sh \
  --project=ClimaCoupler.jl-mod/experiments/AMIP \
  scripts/measure-order-and-cap.jl \
  --out results/experiments/order-and-cap/order-and-cap.toml \
  --config_file ClimaCoupler.jl-mod/config/benchmark_configs/amip_progedmf_1m_land_he16.yml
```

All four configurations call the live `set_environment_1m_tendency!` on one simulation state, interleaved with a rotating visit order, because timing configurations in blocks reads device drift as a treatment.
Each effect is the median of per-round differences and `resolved` is a two-sided sign test on them.
`exactness` compares every configuration with the uncapped vertical one on the production field's own storage as integers, so a NaN cannot pass as equal: the order is bit-for-bit by construction, while a cap changes codegen and codegen decides which multiply-adds `ptxas` contracts into an `fma`, so the cap's exactness is a result here rather than an assumption.

## Analysis

```python calkit stage name=values environment=py outputs=[{path: results/docs/order-and-cap.json, storage: git}] inputs=[results/experiments/order-and-cap/order-and-cap.toml, results/summary.json, results/null-census.json, results/docs/auto-register-cap.json, results/docs/sgs-thread-order.json]
import json
import tomllib

d = tomllib.load(open("results/experiments/order-and-cap/order-and-cap.toml", "rb"))
summary = json.load(open("results/summary.json"))
nulls = json.load(open("results/null-census.json"))
cap = json.load(open("results/docs/auto-register-cap.json"))
order = json.load(open("results/docs/sgs-thread-order.json"))

STEPS = d["steps"]
# The device span of the arm a treatment would ship on, not the span the
# earlier two experiments divided by: those were taken against 31-34 s
# profiles and this arm is smaller, so the same milliseconds are a larger
# share. Reading the mod arm's kernel span rather than its nsys duration
# keeps the denominator device time.
device_ms = summary["mod"]["kernel_span_s"] * 1e3

def window(arm, ms_per_call):
    return ms_per_call * d[arm]["calls_per_step"] * STEPS

# The configuration the branch actually ships: the order is passed only at the
# explicit call site, and the cap is the default on both.
shipped_ms = (
    window("explicit", d["explicit"]["combined"]["median_ms"])
    + window("implicit", d["implicit"]["cap_effect"]["vertical"]["median_ms"])
)
# What applying both everywhere would have cost, which is the comparison that
# makes the selective version a decision rather than an accident.
blanket_ms = (
    window("explicit", d["explicit"]["combined"]["median_ms"])
    + window("implicit", d["implicit"]["combined"]["median_ms"])
)
order_only_ms = window("explicit", d["explicit"]["order_effect"]["uncapped"]["median_ms"])
cap_only_ms = (
    window("explicit", d["explicit"]["cap_effect"]["vertical"]["median_ms"])
    + window("implicit", d["implicit"]["cap_effect"]["vertical"]["median_ms"])
)

# The device-to-SYPD conversion this family has actually been measured at,
# rather than an assumption that device time converts one for one.
sypd_per_device = cap["wall_clock"]["sypd_pct"] / cap["device"]["saving_pct"]
shipped_device_pct = 100.0 * shipped_ms / device_ms
null_floor_pct = nulls["current_window_mean_pct"]

exact = {
    arm: all(c["bitwise_identical"] for c in d[arm]["exactness"].values())
    for arm in ("explicit", "implicit")
}

out = {
    "device_ms": device_ms,
    "steps": STEPS,
    "explicit": {
        "baseline_ms": d["explicit"]["baseline_ms"],
        "both_ms": d["explicit"]["both_ms"],
        "combined_pct": d["explicit"]["combined"]["pct"],
        "order_uncapped_pct": d["explicit"]["order_effect"]["uncapped"]["pct"],
        "order_capped_pct": d["explicit"]["order_effect"]["capped"]["pct"],
        "cap_vertical_pct": d["explicit"]["cap_effect"]["vertical"]["pct"],
        "cap_level_aligned_pct": d["explicit"]["cap_effect"]["level_aligned"]["pct"],
        "interaction_ms": d["explicit"]["interaction_ms"],
        "interaction_pct_of_combined": d["explicit"]["interaction_pct_of_combined"],
        "sign_test_p": d["explicit"]["combined"]["sign_test_p"],
        "rounds_agreeing": d["explicit"]["combined"]["rounds_agreeing"],
        "rounds_compared": d["explicit"]["combined"]["rounds_compared"],
    },
    "implicit": {
        "combined_pct": d["implicit"]["combined"]["pct"],
        "order_uncapped_pct": d["implicit"]["order_effect"]["uncapped"]["pct"],
        "order_capped_pct": d["implicit"]["order_effect"]["capped"]["pct"],
        "cap_vertical_pct": d["implicit"]["cap_effect"]["vertical"]["pct"],
        "cap_level_aligned_pct": d["implicit"]["cap_effect"]["level_aligned"]["pct"],
        "interaction_ms": d["implicit"]["interaction_ms"],
    },
    "shipped": {
        "window_ms": shipped_ms,
        "device_pct": shipped_device_pct,
        "projected_sypd_pct": shipped_device_pct * sypd_per_device,
    },
    "alternatives": {
        "blanket_window_ms": blanket_ms,
        "blanket_device_pct": 100.0 * blanket_ms / device_ms,
        "order_only_window_ms": order_only_ms,
        "order_only_device_pct": 100.0 * order_only_ms / device_ms,
        "cap_only_window_ms": cap_only_ms,
        "cap_only_device_pct": 100.0 * cap_only_ms / device_ms,
    },
    "exactness": {
        "explicit_all_identical": exact["explicit"],
        "implicit_all_identical": exact["implicit"],
        "configurations_compared": len(d["explicit"]["exactness"]),
        "values_compared": d["explicit"]["values_compared"],
        "values_differing": d["explicit"]["values_differing"],
    },
    "wall_clock": {
        "null_floor_pct": null_floor_pct,
        "sypd_per_device_point": sypd_per_device,
        "clears_null_floor": shipped_device_pct * sypd_per_device > null_floor_pct,
    },
    "prior": {
        "order_alone_device_pct": order["arms"]["explicit"]["device_pct"],
        "cap_alone_device_pct": cap["device"]["saving_pct"],
    },
    "provenance": d["provenance"],
}
json.dump(out, open("results/docs/order-and-cap.json", "w"), indent=2, sort_keys=True)
```

<!-- calkit values path=results/docs/order-and-cap.json -->

## Result

On the explicit call, the hot one, the two treatments add.
The call takes <!-- calkit value key=explicit.baseline_ms format="{:.3f}" -->9.031<!-- /calkit value --> ms under neither and <!-- calkit value key=explicit.both_ms format="{:.3f}" -->6.826<!-- /calkit value --> ms under both, a saving of <!-- calkit value key=explicit.combined_pct format="{:.2f}" -->24.78<!-- /calkit value -->%, against <!-- calkit value key=explicit.order_uncapped_pct format="{:.2f}" -->13.75<!-- /calkit value -->% for the order alone and <!-- calkit value key=explicit.cap_vertical_pct format="{:.2f}" -->10.66<!-- /calkit value -->% for the cap alone.
The interaction is <!-- calkit value key=explicit.interaction_ms format="{:.4f}" -->0.0333<!-- /calkit value --> ms, or <!-- calkit value key=explicit.interaction_pct_of_combined format="{:.2f}" -->1.49<!-- /calkit value -->% of the combined effect, so the prediction that they would compete for the registers they both move was wrong: they act on separate costs and simply add.
Every effect resolved, at <!-- calkit value key=explicit.rounds_agreeing -->31<!-- /calkit value --> of <!-- calkit value key=explicit.rounds_compared -->31<!-- /calkit value --> rounds agreeing.
Each lever was measured at both settings of the other, which is what makes the addition a finding rather than an assumption: the order is worth <!-- calkit value key=explicit.order_uncapped_pct format="{:.2f}" -->13.75<!-- /calkit value -->% uncapped and <!-- calkit value key=explicit.order_capped_pct format="{:.2f}" -->15.91<!-- /calkit value -->% capped, and the cap <!-- calkit value key=explicit.cap_vertical_pct format="{:.2f}" -->10.66<!-- /calkit value -->% at the vertical order and <!-- calkit value key=explicit.cap_level_aligned_pct format="{:.2f}" -->12.81<!-- /calkit value -->% at the level-aligned one.

The implicit sibling splits them, which is why the 2x2 was necessary.
The cap helps there too, <!-- calkit value key=implicit.cap_vertical_pct format="{:.2f}" -->2.18<!-- /calkit value -->% at the vertical order and <!-- calkit value key=implicit.cap_level_aligned_pct format="{:.2f}" -->5.42<!-- /calkit value -->% at the level-aligned one, while the order still costs <!-- calkit value key=implicit.order_uncapped_pct format="{:.2f}" -->-20.58<!-- /calkit value -->% uncapped and <!-- calkit value key=implicit.order_capped_pct format="{:.2f}" -->-18.47<!-- /calkit value -->% capped.
The interaction on that path is <!-- calkit value key=implicit.interaction_ms format="{:.3f}" -->0.268<!-- /calkit value --> ms and runs the helpful way --- each treatment softens the other --- but not nearly enough to rescue the order there.

## What to ship

The order belongs on the explicit call only and the cap on both, which is the configuration the branch already carries: `microphysics_cache.jl` passes `DataLayouts.LevelAlignedOrder()` at the explicit call site and nothing at the implicit one, and both take the `maxregs = Val(96)` default.
That is worth <!-- calkit value key=shipped.window_ms format="{:.1f}" -->601.6<!-- /calkit value --> ms over the <!-- calkit value key=steps -->120<!-- /calkit value -->-step window, or <!-- calkit value key=shipped.device_pct format="{:.3f}" -->2.358<!-- /calkit value -->% of the mod arm's <!-- calkit value key=device_ms format="{:.0f}" -->25513<!-- /calkit value --> ms device span.
Applying both everywhere instead collects only <!-- calkit value key=alternatives.blanket_device_pct format="{:.3f}" -->0.724<!-- /calkit value -->%, less than either lever alone --- the order alone is <!-- calkit value key=alternatives.order_only_device_pct format="{:.3f}" -->1.168<!-- /calkit value -->% and the cap alone <!-- calkit value key=alternatives.cap_only_device_pct format="{:.3f}" -->1.158<!-- /calkit value -->% --- so the selective version is a decision the 2x2 forced, not a default.

The cap moves no bits.
All <!-- calkit value key=exactness.configurations_compared -->4<!-- /calkit value --> configurations are bit-identical to the uncapped vertical one on both paths, over <!-- calkit value key=exactness.values_compared format="{:,}" -->7,766,016<!-- /calkit value --> values with <!-- calkit value key=exactness.values_differing -->0<!-- /calkit value --> differing.
That was the open question, since a register cap changes codegen, and it matters beyond this experiment: physics accuracy is not available as a lever here, so a lever is only admissible if the arithmetic each point performs is unchanged.

## What it does not clear

The wall clock.
The null floor over the current window is <!-- calkit value key=wall_clock.null_floor_pct format="{:.3f}" -->1.869<!-- /calkit value -->%, and this family's measured conversion is <!-- calkit value key=wall_clock.sypd_per_device_point format="{:.3f}" -->0.646<!-- /calkit value --> SYPD points per device point, which projects the shipped configuration to <!-- calkit value key=shipped.projected_sypd_pct format="{:.2f}" -->1.52<!-- /calkit value -->% --- inside the floor, with `clears_null_floor` reading <!-- calkit value key=wall_clock.clears_null_floor -->false<!-- /calkit value -->.
So this is a device-resolved result and not a wall-clock one, and quoting it as an AMIP speedup would be quoting a number the benchmark cannot see.

The two prior device percentages are not comparable to the figure above and should not be differenced against it: the order alone was published at <!-- calkit value key=prior.order_alone_device_pct format="{:.3f}" -->1.779<!-- /calkit value -->% and the cap at <!-- calkit value key=prior.cap_alone_device_pct format="{:.3f}" -->2.917<!-- /calkit value -->%, both against device spans around 31-34 s, where this arm's is smaller.

One sub-path is the shakiest figure here: the implicit cap effect changes regime mid-run, from roughly 0.34-0.42 ms in the early rounds to 0.17-0.27 in the late ones.
The median is honest and the sign never turns, but it is one state's scatter and not an error bar.

## Provenance

This measurement was taken before it had anywhere to live, and was filed afterwards, which is why its provenance is written down rather than assumed.
It ran on <!-- calkit value key=provenance.measured_on -->2026-11-27<!-- /calkit value --> against ClimaCore.jl-mod <!-- calkit value key=provenance.ClimaCore_jl_mod -->e8e7d691f7d48799327ea2d1025eb700e25bf542<!-- /calkit value --> and ClimaAtmos.jl-mod <!-- calkit value key=provenance.ClimaAtmos_jl_mod -->883615e0f27e7c5d759c167dbf0ecf9c841df236<!-- /calkit value -->, both on `pb/order-and-cap`, both clean and both pushed, on GPU <!-- calkit value key=provenance.gpu_index -->5<!-- /calkit value --> of this node.
The superproject pointers were never advanced to those commits, so `results/treatment.json` does not describe this run and the `[provenance]` table in the TOML is the only record of what produced it; `order-and-cap-run.txt` beside it is the run's own output, kept because the table was filled in from it and named away from the `*.log` the repo ignores.
`scripts/measure-order-and-cap.jl` now writes that table itself, so a future run records the same thing without anyone remembering to.

<!-- /calkit values -->
