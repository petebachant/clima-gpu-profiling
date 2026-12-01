#!/usr/bin/env julia
# Time one `update_fluxes!` at the AMIP grid for whichever RRTMGP checkout the
# given test directory belongs to. One process per measurement, because a
# package version cannot be swapped inside a live session.
#
# The instrument is test/amip_solver_gpu_benchmark.jl from CliMA/RRTMGP.jl#642,
# copied unmodified into every checkout: the solver call ClimaAtmos makes, at
# the AMIP benchmark grid. The PRs under test are not portable across each
# other, but this one file is portable across all of them, which is what makes
# a four-point ladder possible at all.

import ClimaComms
@static pkgversion(ClimaComms) >= v"0.6" && ClimaComms.@import_required_backends
using CUDA
using BenchmarkTools
using Statistics
using Printf
using Dates

# Parsed in a function: a top-level `let` or loop assigns a local and leaves
# the global at its default, silently -- see AGENTS.md.
function arg_value(flag, default)
    i = findfirst(==(flag), ARGS)
    isnothing(i) && return default
    value = ARGS[i + 1]
    deleteat!(ARGS, i:(i + 1))
    return value
end

const TEST_DIR = arg_value("--test-dir", "")
const OUT = arg_value("--out", "")
const LABEL = arg_value("--label", "unknown")
const SHA = arg_value("--sha", "unknown")
const REPEAT = parse(Int, arg_value("--repeat", "1"))

isempty(TEST_DIR) && error("--test-dir is required")
isempty(OUT) && error("--out is required")

include(joinpath(TEST_DIR, "amip_solver_gpu_benchmark.jl"))

function measure()
    context = ClimaComms.context()
    ClimaComms.init(context)
    device = ClimaComms.device(context)
    device isa ClimaComms.CUDADevice ||
        error("this measurement needs a CUDA device, got $device")

    gpu = CUDA.deviceid(CUDA.device())
    name = CUDA.name(CUDA.device())
    trial = benchmark_amip_solver(context, Float32)
    times_ms = sort(trial.times ./ 1e6)
    return (;
        gpu,
        name,
        min_ms = minimum(times_ms),
        median_ms = median(times_ms),
        mean_ms = mean(times_ms),
        max_ms = maximum(times_ms),
        nsamples = length(times_ms),
    )
end

function write_result(path, m)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "{")
        @printf(io, "  \"label\": \"%s\",\n", LABEL)
        @printf(io, "  \"sha\": \"%s\",\n", SHA)
        @printf(io, "  \"repeat\": %d,\n", REPEAT)
        @printf(io, "  \"float_type\": \"Float32\",\n")
        @printf(io, "  \"ncol\": %d,\n", amip_ncol())
        @printf(io, "  \"domain_nlay\": %d,\n", amip_domain_nlay)
        @printf(io, "  \"min_ms\": %.6f,\n", m.min_ms)
        @printf(io, "  \"median_ms\": %.6f,\n", m.median_ms)
        @printf(io, "  \"mean_ms\": %.6f,\n", m.mean_ms)
        @printf(io, "  \"max_ms\": %.6f,\n", m.max_ms)
        @printf(io, "  \"nsamples\": %d,\n", m.nsamples)
        @printf(io, "  \"gpu\": %d,\n", m.gpu)
        @printf(io, "  \"gpu_name\": \"%s\",\n", m.name)
        @printf(io, "  \"julia\": \"%s\",\n", string(VERSION))
        @printf(io, "  \"measured_at\": \"%s\"\n", string(now()))
        println(io, "}")
    end
end

function main()
    m = measure()
    write_result(OUT, m)
    @printf(
        "%-10s r%d  min %8.3f ms  median %8.3f ms  (n=%d, GPU %d)\n",
        LABEL, REPEAT, m.min_ms, m.median_ms, m.nsamples, m.gpu
    )
    return nothing
end

main()
