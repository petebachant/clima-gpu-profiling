# A resident REPL for iterating on the hottest kernel.
#
# `set_environment_1m_tendency!` is 13.65% of device time in the treated arm and
# 1.30x the runner-up, so it is what to work on. The obstacle is not the kernel,
# it is that reaching it costs about 19 minutes of coupled-model setup, almost
# all of it compilation. Spending that per idea is what makes this kernel
# expensive to iterate on rather than expensive to run.
#
# So the model is built once and left alive. Revise picks up an edit to
# ClimaAtmos's `microphysics_cache.jl`, the next `measure()` recompiles only the
# kernel, and the loop becomes: edit, up-arrow, `measure()`.
#
#     tmux new -s kernel            # so a dropped connection does not kill it
#     bash scripts/kernel-repl.sh
#     julia> measure()
#
# TWO THINGS IT CHECKS THAT A STOPWATCH WOULD NOT.
#
# The device drifts. Timing an edit against a number taken forty minutes ago
# reads that drift as the edit's effect -- the same mistake
# `measure-order-and-cap.jl` documents, where one call fell 20.04 -> 13.89 ms
# across four blocks of identical work. There is no way to interleave against
# code that no longer exists, so a control broadcast of the same shape is timed
# in the same round and reported beside the target. A target that moves while
# the control holds still is an effect; both moving together is the machine.
#
# Microphysics accuracy is not available as a lever here, so an edit has to be
# arithmetic-neutral. Every `measure()` compares the kernel's output with the
# session's reference on the field's own storage as integers, so a NaN cannot
# pass as equal and a one-ulp move cannot pass as nothing.

# Revise is deliberately NOT a dependency of the AMIP environment: adding one
# rewrites `Manifest-v1.13.toml`, which every profiling stage declares as an
# input, so it would invalidate the whole pipeline to get a convenience. The
# launcher stacks the default environment on the load path instead, so a Revise
# installed globally is importable here without the manifest moving.
const HAVE_REVISE = try
    @eval import Revise
    true
catch
    @warn """Revise is not importable, so an edit will not be picked up and the
    loop is only as good as a restart. Install it into the DEFAULT environment
    for this toolchain, never into the AMIP project:

        julia -e 'using Pkg; Pkg.activate(); Pkg.add("Revise")'
    """
    false
end


import CUDA
import Statistics
import ClimaAtmos as CA
import ClimaCore: DataLayouts, Fields
import ClimaCoupler: Interfacer
using ClimaCoupler.Interfacer: CoupledSimulation
import ClimaCoupler.Utilities: Input
import ClimaCoupler: step!

const WARMUP_STEPS = 3
const DEFAULT_REPS = 15

config_file = get(
    ENV,
    "KERNEL_REPL_CONFIG",
    "ClimaCoupler.jl-mod/config/benchmark_configs/amip_progedmf_1m_land_he16.yml",
)

@info "building the coupled simulation (about 19 minutes, mostly compilation)" config_file
cs = CoupledSimulation(config_file)

function warm_up!(cs, n)
    for i in 1:n
        @info "warmup step $i / $n"
        step!(cs)
    end
    return nothing
end
warm_up!(cs, WARMUP_STEPS)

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
    error("the SGS quadrature is off, so this kernel is not launched")

thp = CA.Parameters.thermodynamics_params(p.params)
cmp = CA.Parameters.microphysics_1m_params(p.params)
nsubs = mp1m.n_substeps
nsubs_quad = mp1m.n_substeps_quad
dt_explicit = CA.mp_averaging_dt(p, p.mp_averaging)
dest = p.precomputed.ᶜmp_tendency⁰

target!() = CA.set_environment_1m_tendency!(
    dest, Y, p, tm, cmp, thp, dt_explicit, nsubs, nsubs_quad, (),
    DataLayouts.LevelAlignedOrder(),
)

# A broadcast over a field of the same shape that no microphysics edit can
# reach, timed in the same round as the target so drift is visible rather than
# attributed. It is not a null for the target's cost, only for the machine's.
const control_dest = similar(Y.c.ρ)
control!() = (@. control_dest = Y.c.ρ * 2 + 1; nothing)

function time_ms(f, reps)
    f()
    CUDA.synchronize()
    ts = Float64[]
    for _ in 1:reps
        CUDA.synchronize()
        t = CUDA.@elapsed f()
        push!(ts, 1e3 * t)
    end
    return Statistics.median(ts)
end

# The field's raw storage as integers: a bit-for-bit comparison that a NaN
# cannot pass and that does not depend on a tolerance nobody chose.
bits(field) = Array(reinterpret(UInt32, parent(field)))

mutable struct Reference
    ms::Float64
    control_ms::Float64
    bits::Vector{UInt32}
    taken_at::Float64
end

const REF = Ref{Union{Nothing, Reference}}(nothing)

"""
    set_reference!(; reps = $DEFAULT_REPS)

Pin the current code as the thing later measurements are compared with: its
median time, the control's, and its output bits. Call it after loading and
again whenever an edit is accepted as the new starting point.
"""
function set_reference!(; reps = DEFAULT_REPS)
    target!()
    snapshot = bits(dest)
    ms = time_ms(target!, reps)
    control_ms = time_ms(control!, reps)
    REF[] = Reference(ms, control_ms, snapshot, time())
    @info "reference pinned" target_ms = ms control_ms = control_ms
    return REF[]
end

"""
    measure(; reps = $DEFAULT_REPS)

Time the kernel as it is now, against the pinned reference, and say whether its
output still matches bit for bit. `drift_corrected_pct` divides out the
control's own move, so it is the number to read when the two disagree.
"""
function measure(; reps = DEFAULT_REPS)
    isnothing(REF[]) && return set_reference!(; reps)
    ref = REF[]
    target!()
    now_bits = bits(dest)
    ms = time_ms(target!, reps)
    control_ms = time_ms(control!, reps)

    differing = count(!=(0), now_bits .⊻ ref.bits)
    control_pct = 100 * (control_ms - ref.control_ms) / ref.control_ms
    raw_pct = 100 * (ms - ref.ms) / ref.ms
    result = (;
        target_ms = ms,
        reference_ms = ref.ms,
        saved_pct = -raw_pct,
        control_ms = control_ms,
        control_pct = control_pct,
        drift_corrected_pct = -(raw_pct - control_pct),
        bitwise_identical = differing == 0,
        values_compared = length(now_bits),
        values_differing = differing,
        minutes_since_reference = (time() - ref.taken_at) / 60,
    )
    if differing != 0
        @warn "the output moved: this edit is not arithmetic-neutral" values_differing =
            differing
    end
    return result
end

"""
    status()

What is loaded and what the reference is, for when the session has been open
long enough to have forgotten.
"""
function status()
    ref = REF[]
    return (;
        config = config_file,
        kernel = "set_environment_1m_tendency! (explicit, level-aligned)",
        reference_ms = isnothing(ref) ? nothing : ref.ms,
        minutes_since_reference =
            isnothing(ref) ? nothing : (time() - ref.taken_at) / 60,
        revise_active = HAVE_REVISE,
        revise_tracking = HAVE_REVISE ? length(Revise.watched_files) : 0,
    )
end

set_reference!()

@info """ready.

  measure()          time this code against the reference, and check its bits
  set_reference!()   accept the current code as the new reference
  status()           what is loaded and how old the reference is

Edit ClimaAtmos.jl-mod/src/cache/microphysics_cache.jl and call measure() again;
Revise reloads it and only the kernel recompiles. Read drift_corrected_pct when
control_pct is not near zero, and treat bitwise_identical = false as a stop.
"""
