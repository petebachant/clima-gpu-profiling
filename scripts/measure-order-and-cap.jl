# What the level-aligned thread order and the register cap are worth on the SGS
# 1M closure, each alone and together.
#
# Neither clears the wall-clock null floor by itself -- the order measured 1.779%
# of device and the automatic cap 2.917%, against a 1.869% floor -- so the
# question is whether they add. They cannot be assumed to: the order changed the
# kernel's register count by itself (136 -> 128 in the profile of
# `docs/experiments/sgs-thread-order.md`), which is the same quantity the cap
# sets, so the two treatments act through each other. Four configurations in one
# process on one state therefore measure both effects and their interaction,
# rather than two differences taken apart and added.
#
# `measure-thread-order.jl` is the order's own instrument and is left alone: its
# committed TOML and its experiment document are a measured record, and this
# probe's configurations are keyed differently.
#
# `cloud-mask-census` measured the opportunity: `_sum_1m_over_sgs` returns a
# zero tendency at 22.91% of environment cells, and under the order the launch
# uses -- the parent layout's own, vertical fastest, so a warp is 32 levels of
# one column -- those cells fill a warp 0.31% of the time. Reordered so that a
# warp is two spectral elements at one level, they fill 10.26% of warps and
# 7.80% of 128-thread blocks. The census could only bracket what that is worth,
# because a warp count cannot say how much of a skipped point body was
# CloudMicrophysics and how much was the node rule around it.
#
# `DataLayouts.LevelAlignedOrder` marks every point active, like `NoMask`, and
# only changes which points consecutive threads take, so the two orders evaluate
# the same function at the same cells with no reduction between them and must
# agree to the bit. The cap carries no such guarantee: it changes codegen, and
# codegen decides which multiply-adds `ptxas` contracts into an `fma`. So every
# configuration writes the production destination in turn and is compared with
# the uncapped vertical one as integers, and the cap's exactness is a result
# here rather than an assumption.
#
# Both paths are timed. The explicit call runs twice per step and the implicit
# one six times, and the guard is live on both -- `mode` binds the positional
# argument ahead of `args...`, so `isempty(args)` holds whichever mode is
# passed -- so the implicit calls are a second site to decide rather than a
# control.
#
# THE DEVICE DRIFTS DURING A RUN, AND THAT IS WHAT THE DESIGN IS FOR.
# Timing each configuration in its own block of repeats and comparing the
# blocks' medians reads the drift as a difference between the configurations:
# measured that way the explicit call fell monotonically with execution order,
# 20.04 -> 16.90 -> 16.23 -> 13.89 ms across four blocks, with a 3.3 ms spread
# inside a single block, while the same four configurations put the two
# destinations 19% apart in one direction on the explicit path and 22% the other
# way on the implicit one. So the configurations are interleaved instead: one
# round visits all of them, the visiting order rotates by one each round, and
# the effect is the median of the per-round differences. A drift that is slow
# compared with a round then falls on both arms of every difference, and the
# claim that an effect is resolved is that every round agrees on its sign --
# which is a statement about the differences rather than about a spread that the
# drift itself sets.
#
# Every point runs against one settled AMIP state in one process, which is the
# only way to resolve a change of this size on a machine where one arm wandered
# 7.73% between two runs of identical code.

import CUDA
import Dates
import TOML
import ClimaAtmos as CA
import ClimaCore: DataLayouts, Fields

project_dir = dirname(Base.active_project())
include(joinpath(project_dir, "code_loading.jl"))

# `let` is a hard scope, so assigning `out_path` inside one makes a local and
# leaves the global at its default: the flag parses and is then discarded.
function arg_value(flag, default)
    i = findfirst(==(flag), ARGS)
    isnothing(i) && return default
    value = ARGS[i + 1]
    deleteat!(ARGS, i:(i + 1))
    return value
end

out_path = arg_value(
    "--out", "results/experiments/order-and-cap/order-and-cap.toml",
)

const ROUNDS = 31
const WARMUP_STEPS = 3
const STEPS = 120
const EXPLICIT_CALLS_PER_STEP = 2
const IMPLICIT_CALLS_PER_STEP = 6

config_file = Input.parse_commandline(Input.argparse_settings())["config_file"]

cs = CoupledSimulation(config_file)

for i in 1:WARMUP_STEPS
    @info "warmup step $i / $WARMUP_STEPS"
    step!(cs)
end

integrator = cs.model_sims.atmos_sim.integrator
Y = integrator.u
p = integrator.p
atmos = p.atmos
mp1m = atmos.microphysics_model
tm = atmos.turbconv_model

mp1m isa CA.NonEquilibriumMicrophysics1M ||
    error("expected NonEquilibriumMicrophysics1M, got $(typeof(mp1m))")
tm isa CA.PrognosticEDMFX ||
    error("expected PrognosticEDMFX, got $(typeof(tm))")
CA.not_quadrature(atmos.sgs_quadrature) &&
    error("the SGS quadrature is off, so the kernel this orders is not launched")

thp = CA.Parameters.thermodynamics_params(p.params)
cmp = CA.Parameters.microphysics_1m_params(p.params)
cmp_i = CA.Parameters.microphysics_1m_implicit_params(p.params)
has_implicit = !isnothing(cmp_i) &&
               hasproperty(p.precomputed, :ᶜmp_tendency_implicit⁰)
nsubs = mp1m.n_substeps
nsubs_quad = mp1m.n_substeps_quad
dt_explicit = CA.mp_averaging_dt(p, p.mp_averaging)
dt_implicit = p.dtγ

# The orders, as the `mask` argument `copyto_capped!` already takes. `NoMask` is
# the vertical order, the one the launch uses without being asked.
const ORDERS = (
    "vertical" => DataLayouts.NoMask(),
    "level_aligned" => DataLayouts.LevelAlignedOrder(),
)

# The register caps, as the `maxregs` argument the capped copy takes. `Val(:auto)`
# is the compiler's own choice, which is what the kernel compiles to unasked;
# `Val(96)` is the occupancy band edge below it, honored at 320 bytes of spill
# against 296 uncapped, for 20 resident warps against 16.
const CAPS = ("uncapped" => Val(:auto), "capped" => Val(96))

# One destination, the field the model writes: `measure-thread-order.jl` carried
# a fresh allocation beside it to find out whether a probe's own destination
# misleads, and reported 0.17% unresolved, so the slot is spent on the cap here.
config_key(cap, order) = "$cap/$order"

explicit!(dest, order, maxregs) = CA.set_environment_1m_tendency!(
    dest, Y, p, tm, cmp, thp, dt_explicit, nsubs, nsubs_quad, (), order, maxregs,
)
implicit!(dest, order, maxregs) = CA.set_environment_1m_tendency!(
    dest, Y, p, tm, cmp_i, thp, dt_implicit, nsubs, nsubs_quad,
    (CA.BMT.Instantaneous(),), order, maxregs,
)

median(xs) = (s = sort(xs); s[(length(s) + 1) ÷ 2])

# Two-sided sign test on the per-round differences. A contended round can put
# one difference the wrong way round without the effect being in doubt, so the
# claim is that the rounds agree more often than chance allows rather than that
# they all agree -- and the alternative, a spread, is set by the drift the
# rounds exist to cancel.
function sign_test(ds)
    pos = count(>(0), ds)
    neg = count(<(0), ds)
    n = pos + neg
    n == 0 && return (; agreeing = 0, trials = 0, p = 1.0)
    k = max(pos, neg)
    tail = sum(binomial(n, i) for i in k:n)
    return (; agreeing = k, trials = n, p = min(1.0, 2.0 * tail / 2.0^n))
end

# Bitwise, not approximate: a reorder that changes a value has a bug, and a
# float comparison would hide a NaN moving. The integers are the field's own
# storage reinterpreted, so padding is compared too.
function agreement(a, b)
    FT = eltype(a)
    FT === Float32 || error("expected Float32 fields, got $FT")
    ia = reinterpret(UInt32, vec(a))
    ib = reinterpret(UInt32, vec(b))
    differing = count(!=(0), ia .⊻ ib)
    diff = abs.(a .- b)
    worst = differing == 0 ? 0.0 :
            Float64(maximum(x -> isfinite(x) ? x : zero(x), diff))
    return (; values = length(ia), differing, worst)
end

function arm(call!, production, calls_per_step)
    calls = Pair{String, Any}[]
    for (cname, cap) in CAPS, (oname, order) in ORDERS
        f = let d = production, o = order, c = cap
            () -> call!(d, o, c)
        end
        push!(calls, config_key(cname, oname) => f)
    end

    for (_, f) in calls
        f()
    end
    CUDA.synchronize()

    times = Dict(key => Float64[] for (key, _) in calls)
    rounds = Dict{String, Float64}[]
    for r in 1:ROUNDS
        round = Dict{String, Float64}()
        for (key, f) in circshift(calls, r)
            CUDA.synchronize()
            ms = CUDA.@elapsed(f()) * 1e3
            round[key] = ms
            push!(times[key], ms)
        end
        push!(rounds, round)
    end

    configs = Dict{String, Any}()
    for (key, _) in calls
        ts = times[key]
        configs[key] = Dict{String, Any}(
            "ms" => median(ts),
            "ms_min" => minimum(ts),
            "ms_max" => maximum(ts),
        )
    end

    # One difference per round, so a drift slow compared with a round cancels.
    function effect(a, b)
        ds = [round[a] - round[b] for round in rounds]
        med = median(ds)
        base = median([round[a] for round in rounds])
        (; agreeing, trials, p) = sign_test(ds)
        return Dict{String, Any}(
            "median_ms" => med,
            "min_ms" => minimum(ds),
            "max_ms" => maximum(ds),
            "pct" => 100.0 * med / base,
            "differences_ms" => ds,
            "rounds_agreeing" => agreeing,
            "rounds_compared" => trials,
            "sign_test_p" => p,
            "sign_consistent" => agreeing == trials,
            "resolved" => p < 0.01,
        )
    end

    order_effect = Dict(
        cname => effect(
            config_key(cname, "vertical"), config_key(cname, "level_aligned"),
        ) for (cname, _) in CAPS
    )
    cap_effect = Dict(
        oname => effect(
            config_key("uncapped", oname), config_key("capped", oname),
        ) for (oname, _) in ORDERS
    )

    # Both treatments against neither, which is the arm a run would ship.
    combined = effect(
        config_key("uncapped", "vertical"), config_key("capped", "level_aligned"),
    )

    # Whether they add. Each effect measured in isolation is the order at the
    # uncapped setting and the cap at the vertical order; their sum is what the
    # combination would save if neither acted through the other. A negative
    # interaction is the two competing for the registers they both move.
    additive_ms =
        order_effect["uncapped"]["median_ms"] + cap_effect["vertical"]["median_ms"]
    interaction_ms = combined["median_ms"] - additive_ms

    # Every configuration against the uncapped vertical one, on the production
    # field's own storage as integers.
    snapshots = Dict{String, Any}()
    for (cname, cap) in CAPS, (oname, order) in ORDERS
        call!(production, order, cap)
        CUDA.synchronize()
        snapshots[config_key(cname, oname)] = Array(parent(production))
    end
    reference = snapshots[config_key("uncapped", "vertical")]
    exactness = Dict{String, Any}()
    for (key, snap) in snapshots
        (; values, differing, worst) = agreement(reference, snap)
        exactness[key] = Dict{String, Any}(
            "values_compared" => values,
            "values_differing" => differing,
            "bitwise_identical" => differing == 0,
            "worst_abs_difference" => worst,
        )
    end
    (; values, differing, worst) =
        agreement(reference, snapshots[config_key("capped", "level_aligned")])

    saved = combined["median_ms"]
    return Dict{String, Any}(
        "configs" => configs,
        "order_effect" => order_effect,
        "cap_effect" => cap_effect,
        "combined" => combined,
        "additive_ms" => additive_ms,
        "interaction_ms" => interaction_ms,
        "interaction_pct_of_combined" =>
            saved == 0 ? 0.0 : 100.0 * interaction_ms / saved,
        "calls_per_step" => calls_per_step,
        "baseline_ms" => configs[config_key("uncapped", "vertical")]["ms"],
        "both_ms" => configs[config_key("capped", "level_aligned")]["ms"],
        "saved_ms_per_call" => saved,
        "saved_pct" => combined["pct"],
        "window_saved_ms" => saved * calls_per_step * STEPS,
        "resolved" => combined["resolved"],
        "exactness" => exactness,
        "values_compared" => values,
        "values_differing" => differing,
        "bitwise_identical" => differing == 0,
        "worst_abs_difference" => worst,
    )
end

results = Dict{String, Any}(
    "config_file" => config_file,
    "float_type" => string(eltype(Y.c.ρ)),
    "rounds" => ROUNDS,
    "warmup_steps" => WARMUP_STEPS,
    "steps" => STEPS,
    "n_substeps_quad" => nsubs_quad,
    "orders" => [name for (name, _) in ORDERS],
    "caps" => [name for (name, _) in CAPS],
    "has_implicit_path" => has_implicit,
    "explicit" => arm(
        explicit!, p.precomputed.ᶜmp_tendency⁰, EXPLICIT_CALLS_PER_STEP,
    ),
    "note" => "Each configuration calls the live " *
              "`set_environment_1m_tendency!` on one simulation state, so the " *
              "configurations differ by the thread order and the register " *
              "cap and no two runs are differenced. `vertical` is " *
              "`DataLayouts.NoMask()`, the order the launch uses unasked: the " *
              "parent layout's own, with the vertical fastest, so a warp is " *
              "32 levels of one column. `level_aligned` is " *
              "`DataLayouts.LevelAlignedOrder()`, which gives a warp the " *
              "cells of one level. Both mark every point active and evaluate " *
              "the same function at the same cells with no reduction between " *
              "them, so they must agree to the bit; bitwise_identical is that " *
              "check, taken on the production field's own storage " *
              "reinterpreted as integers so a NaN cannot pass as equal. The " *
              "device drifts during a run, so the configurations are " *
              "interleaved: one round visits all four, the visiting order " *
              "rotates each round, and an effect is the median of the " *
              "per-round differences. resolved is a two-sided sign test on " *
              "those differences at p < 0.01 rather than a comparison against " *
              "a spread, because the drift sets the spread and one contended " *
              "round can reverse a single difference without putting the " *
              "effect in doubt; rounds_agreeing and sign_test_p carry the " *
              "test and differences_ms the differences themselves. Figures " *
              "outside `configs` describe `combined`, both treatments " *
              "against neither. order_effect and cap_effect give each one at " *
              "both settings of the other, and interaction_ms is combined " *
              "less the sum of the two measured in isolation -- negative " *
              "where the treatments compete for the registers they both act " *
              "through. exactness compares every configuration with the " *
              "uncapped vertical one: the order is exact by construction, " *
              "while a cap changes codegen and so which multiply-adds are " *
              "contracted. window_saved_ms scales the per-call figure by the calls " *
              "a step makes and the 120 steps the profile covers. The guard " *
              "the order collects is live on both paths, since `mode` binds " *
              "the positional argument ahead of `args...`.",
)
if has_implicit
    results["implicit"] = arm(
        implicit!, p.precomputed.ᶜmp_tendency_implicit⁰, IMPLICIT_CALLS_PER_STEP,
    )
end

# What ran, recorded beside what it measured: a frozen snapshot that cannot say
# which code produced it is not a record.
function provenance()
    sha(sub) = strip(read(`git -C $sub rev-parse HEAD`, String))
    dirty(sub) = !isempty(strip(read(`git -C $sub status --porcelain`, String)))
    subs = ("ClimaCore.jl-mod", "ClimaAtmos.jl-mod", "ClimaCoupler.jl-mod")
    out = Dict{String, Any}(
        "measured_on" => string(Dates.today()),
        "gpu_index" => get(ENV, "CUDA_VISIBLE_DEVICES", "unset"),
    )
    unclean = String[]
    for sub in subs
        out[replace(sub, "." => "_", "-" => "_")] = sha(sub)
        dirty(sub) && push!(unclean, sub)
    end
    out["dirty"] = unclean
    return out
end
results["provenance"] = provenance()

mkpath(dirname(out_path))
open(out_path, "w") do io
    TOML.print(io, results; sorted = true)
end
@info "wrote $out_path" results["explicit"]["saved_pct"] results["explicit"]["resolved"] results["explicit"]["bitwise_identical"]
