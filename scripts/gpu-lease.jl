# Lease a GPU from SLURM for a REPL that is not inside a job.
#
# `clima` is one node, so the device SLURM hands to a placeholder job is
# reachable from this process even though the process is outside that job.
# That is the only reason this works, and the lease is what keeps it
# defensible: while the placeholder holds the gres, SLURM will not hand the
# same device to anyone else. Nothing else constrains us -- a login-node
# process sees all eight A100s -- so every path below refuses rather than
# guesses, because a wrong index drives a device somebody else was allocated.
#
#     include("scripts/gpu-lease.jl")
#     lease_gpu!(minutes = 120)
#     ...                             # GPU work, interactively
#     release_gpu!()
#
# or scoped, which releases even if the body throws:
#
#     with_gpu(minutes = 30) do
#         sim = CA.get_simulation(config)
#         CA.solve!(sim)
#         nothing
#     end
#
# What survives a release is this session's compiled code, which is most of
# what a cold start pays for. What does not is anything in device memory: a
# simulation built under one lease is invalid under the next, so build inside
# the lease and return nothing, as above.

import CUDA

# One lease per session. SLURM would hand out a second device happily, and a
# REPL driving two is a reservation nobody can account for.
const GPU_LEASE = Ref{Union{Nothing, NamedTuple}}(nothing)

# `--mpi=none` matches the reservation the rest of this repo takes.
const LEASE_SRUN_ARGS = ["--gpus=1", "--mpi=none"]

# Pool memory still in use at release that counts as a dirty handover.
const LEASE_DIRTY_BYTES = 64 * 1024^2

# Printed by the placeholder before it parks, then read back here. Passed as
# one argument so the shell sees it verbatim: a Julia command literal
# interpolates `$` outside single quotes, and this avoids the question.
const LEASE_PROBE = raw"""
printf '%s|%s|%s|%s\n' "${SLURM_STEP_GPUS-}" "${SLURM_JOB_GPUS-}" \
    "${CUDA_VISIBLE_DEVICES-}" "${SLURM_JOB_ID-}"
sleep infinity
"""

const LEASE_ATEXIT = Ref(false)

# The same reason scripts/gpu-guard.sh exports it: /tmp here is 40 GB shared
# by the whole cluster and GPUCompiler writes every kernel's PTX through
# tempname(), so a full /tmp fails a compile. A REPL outside SLURM never
# sources the guard, so it has to be set here.
function _lease_tmpdir!()
    startswith(get(ENV, "TMPDIR", ""), "/scratch") && return nothing
    want = "/scratch/$(get(ENV, "USER", "unknown"))/tmp"
    try
        mkpath(want)
        ENV["TMPDIR"] = want
        ENV["TMP"] = want
        ENV["TEMP"] = want
    catch e
        @warn "could not put TMPDIR on /scratch; a full /tmp will fail a compile" exception =
            e
    end
    return nothing
end

# SLURM's three GPU variables are all the global physical index on this
# cluster, which is what scripts/gpu-guard.sh relies on and what makes an
# index read inside the job usable out here. Under cgroup device constraint
# they would not be, and the job-local `0` would point this REPL at somebody
# else's GPU -- so disagreement is an error, not a preference order.
function _parse_assignment(line::AbstractString)
    parts = split(strip(line), '|')
    length(parts) == 4 ||
        error("could not read the GPU assignment from srun: $(repr(line))")
    step, job, vis, jobid = parts
    seen = filter(!isempty, [step, job, vis])
    isempty(seen) && error("""
        SLURM reported no GPU assignment: SLURM_STEP_GPUS, SLURM_JOB_GPUS and
        CUDA_VISIBLE_DEVICES were all empty in the placeholder job.
        """)
    allequal(seen) || error("""
        SLURM's GPU variables disagree -- SLURM_STEP_GPUS=$(repr(step)),
        SLURM_JOB_GPUS=$(repr(job)), CUDA_VISIBLE_DEVICES=$(repr(vis)).
        They agree here only because devices are not cgroup-constrained; one
        of these is now a job-local index and using it from outside the job
        would drive the wrong device. Refusing instead of picking.
        """)
    ids = split(first(seen), ',')
    length(ids) == 1 ||
        error("asked for one GPU, SLURM assigned $(length(ids)): $(first(seen))")
    return parse(Int, only(ids)), jobid
end

# The reservation can expire while the REPL sits at the prompt and nothing
# says so: CUDA calls keep working on a device SLURM has since given away.
# Watch the placeholder instead of trusting the clock.
function _watch_lease(lease::NamedTuple)
    Timer(30; interval = 30) do t
        held = GPU_LEASE[]
        if !(held isa NamedTuple) || held.jobid != lease.jobid
            close(t)
        elseif !process_running(lease.proc)
            GPU_LEASE[] = nothing
            close(t)
            @warn """The lease on GPU $(lease.gpu) has ended: SLURM job
                $(lease.jobid) is gone, so that device can be allocated to
                someone else now. Stop using it. lease_gpu!() takes another,
                and anything that lived in device memory has to be rebuilt."""
        end
    end
end

function _register_atexit()
    LEASE_ATEXIT[] && return nothing
    atexit() do
        # Exiting while holding a lease would leave `sleep infinity` sitting
        # on a GPU until its time limit. Killing the placeholder is all that
        # is needed here, since process teardown takes the CUDA context.
        lease = GPU_LEASE[]
        lease isa NamedTuple || return nothing
        GPU_LEASE[] = nothing
        kill(lease.proc)
        return nothing
    end
    LEASE_ATEXIT[] = true
    return nothing
end

"""
    lease_gpu!(; minutes = 60, extra_args = String[])

Hold one GPU through SLURM and point this process at it. Returns the global
device index. `minutes` is the reservation's time limit, and it is what bounds
an orphan if this session dies without releasing, so it is not optional.
"""
function lease_gpu!(; minutes::Integer = 60, extra_args = String[])
    lease = GPU_LEASE[]
    lease isa NamedTuple &&
        error("already holding GPU $(lease.gpu); release_gpu!() first")
    if haskey(ENV, "SLURM_JOB_ID")
        assigned = get(ENV, "SLURM_STEP_GPUS", get(ENV, "SLURM_JOB_GPUS", "?"))
        error("""
            Already inside SLURM job $(ENV["SLURM_JOB_ID"]), which holds
            GPU(s) [$assigned]. A lease is for a REPL started outside an
            allocation; use the GPU this job already has.
            """)
    end
    minutes > 0 || error("a lease needs a time limit; it is what bounds an orphan")
    _lease_tmpdir!()
    cmd = `srun $LEASE_SRUN_ARGS --time=$minutes $extra_args bash -c $LEASE_PROBE`
    out = Pipe()
    # srun's own "queued and waiting for resources" goes to stderr, so it is
    # passed through rather than swallowed: the read below blocks until the
    # allocation lands, which on a busy node is a wait with no other sign.
    proc = run(pipeline(cmd; stdout = out, stderr = stderr); wait = false)
    close(out.in)
    @info "asking SLURM for a GPU" minutes
    line = try
        readline(out)
    catch e
        kill(proc)
        rethrow()
    end
    if isempty(line)
        wait(proc)
        error("srun exited without an allocation (exit $(proc.exitcode))")
    end
    gpu, jobid = _parse_assignment(line)
    ndev = CUDA.ndevices()
    0 <= gpu < ndev ||
        error("SLURM assigned GPU $gpu but this process sees $ndev device(s)")
    CUDA.device!(gpu)
    got = CUDA.deviceid(CUDA.device())
    got == gpu || error("asked CUDA for GPU $gpu and got $got")
    lease = (; gpu, jobid, proc, since = time())
    GPU_LEASE[] = lease
    _register_atexit()
    _watch_lease(lease)
    @info "leased GPU $gpu" slurm_job = jobid time_limit_minutes = minutes
    return gpu
end

"""
    release_gpu!(; quiet = false)

Tear down this process's CUDA context and give the reservation back. Safe to
call with no lease held.
"""
function release_gpu!(; quiet::Bool = false)
    lease = GPU_LEASE[]
    lease isa NamedTuple || return nothing
    GPU_LEASE[] = nothing
    # Device memory goes first, while we still hold the device. device_reset!
    # releases the context but its own documentation says it does not free
    # everything, and anything still referenced from this session stays
    # allocated -- the next job on this GPU is otherwise the one who finds
    # out, so the amount is measured rather than assumed to be zero.
    GC.gc(true)
    reclaimed = CUDA.reclaim()
    in_use = try
        CUDA.used_memory()
    catch
        missing
    end
    if in_use isa Int && in_use > LEASE_DIRTY_BYTES
        @warn """Releasing GPU $(lease.gpu) with device memory still in use: a
            binding in this session is keeping it alive, so the next job on
            this device starts with less than it should. Drop it (a returned
            simulation counts) and call release_gpu!() again.""" still_in_use_MiB =
            in_use ÷ 1024^2
    end
    CUDA.device_reset!()
    kill(lease.proc)
    # The gres is held until srun exits, so waiting is the difference between
    # released and probably released.
    deadline = time() + 30
    while process_running(lease.proc) && time() < deadline
        sleep(0.2)
    end
    if process_running(lease.proc)
        kill(lease.proc, Base.SIGKILL)
        @warn "srun ignored SIGTERM; sent SIGKILL. Check `calkit sch q` that " *
              "job $(lease.jobid) is gone."
    end
    quiet || @info "released GPU $(lease.gpu)" slurm_job = lease.jobid held_minutes =
        round((time() - lease.since) / 60; digits = 1) reclaimed_MiB =
        reclaimed ÷ 1024^2
    return nothing
end

"""
    with_gpu(f; minutes = 60, extra_args = String[])

Run `f` holding one leased GPU, releasing it even if `f` throws. Return
`nothing` from `f` unless the value is free of device memory: a returned
`CuArray` keeps the released GPU occupied.
"""
function with_gpu(f; minutes::Integer = 60, extra_args = String[])
    lease_gpu!(; minutes, extra_args)
    try
        return f()
    finally
        release_gpu!()
    end
end

"""
    lease_status()

What is held, and whether the reservation behind it is still alive.
`srun_alive = false` means it expired and the GPU is no longer ours.
"""
function lease_status()
    lease = GPU_LEASE[]
    lease isa NamedTuple || return (; held = false)
    return (;
        held = true,
        gpu = lease.gpu,
        slurm_job = lease.jobid,
        held_minutes = (time() - lease.since) / 60,
        srun_alive = process_running(lease.proc),
    )
end
