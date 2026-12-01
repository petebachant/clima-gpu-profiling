#!/bin/bash
# Run one AMIP point of the RRTMGP PR-stack ladder and record its SYPD.
#
# The arm lives entirely under /scratch and is a worktree set pinned to the
# baseline arm's own commits -- ClimaCoupler, ClimaCore and ClimaAtmos never
# move. Only RRTMGP changes, and it changes by flipping a symlink, because the
# AMIP manifest devs its packages by relative path: so a point of the ladder is
# one symlink target and nothing else. The project's own submodules are never
# touched, which is the whole reason for the detour -- a run that died midway
# through a checkout swap inside RRTMGP.jl would leave the reference arm
# silently pointing at a PR.
#
# Usage (inside a reservation, from the repo root):
#   bash scripts/run-rrtmgp-stack-amip.sh <label>
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"

LABEL=${1:?usage: run-rrtmgp-stack-amip.sh <label>}
# The rung's name, which may differ from the stack point it runs: the closing
# null re-runs main as `main2`. Writing to the point's name instead overwrote
# the opening main's record before it could be kept, so the output is named
# for the rung and the point is resolved separately.
RUNG=${2:-$LABEL}
STACK=/scratch/${USER}/rrtmgp-stack
ARM=$STACK/arm
POINT=$STACK/$LABEL
RUNDIR=$STACK/run/$RUNG
OUT=$REPO/results/experiments/rrtmgp-stack/amip/${RUNG}.json

source "$REPO/scripts/gpu-guard.sh"
module purge
module load climacommon/2026_11_06-1.13.3
export CLIMACOMMS_DEVICE=CUDA

[ -d "$POINT" ] || { echo "no such stack point: $POINT" >&2; exit 1; }

# Point the arm at this rung, then check it took. A stale symlink would measure
# the previous point and say nothing.
ln -sfn "$POINT" "$ARM/RRTMGP.jl"
SHA=$(git -C "$ARM/RRTMGP.jl" rev-parse HEAD)
WANT=$(git -C "$POINT" rev-parse HEAD)
[ "$SHA" = "$WANT" ] || { echo "symlink resolves to $SHA, wanted $WANT" >&2; exit 1; }
echo "=== $LABEL: RRTMGP at ${SHA:0:9} ==="

AMIP=$ARM/ClimaCoupler.jl/experiments/AMIP
CONFIG=$ARM/ClimaCoupler.jl/config/benchmark_configs/amip_progedmf_1m_land_he16.yml
JOB_ID=gpu_amip_progedmf_1M_land_he16_stack_${LABEL}

mkdir -p "$RUNDIR" "$(dirname "$OUT")"
cd "$RUNDIR"

julia --project="$AMIP" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile(); using CUDA; CUDA.precompile_runtime()'

LOG=$RUNDIR/run.log
julia --project="$AMIP" "$AMIP/run_simulation.jl" \
    --config_file "$CONFIG" --job_id "$JOB_ID" 2>&1 | tee "$LOG"

# SYPD and per-step walltime are the two figures run_simulation.jl reports. Read
# them from the log rather than recomputing, so the record is what the run said.
python3 - "$RUNG" "$SHA" "$LOG" "$OUT" <<'PYEOF'
import json, re, sys, datetime, os
label, sha, log, out = sys.argv[1:5]
text = open(log, errors="replace").read()

def last(pattern):
    # re.M, or `^` anchors to the start of the whole file and every anchored
    # pattern below is dead code that silently falls through to a looser one.
    hits = re.findall(pattern, text, re.M)
    return float(hits[-1]) if hits else None

sypd = last(r"^\[ Info: SYPD: ([0-9.eE+-]+)", )
step = last(r"^\[ Info: Walltime per coupling step: ([0-9.eE+-]+)")
if sypd is None:
    sypd = last(r"SYPD: ([0-9.eE+-]+)")
if step is None:
    step = last(r"Walltime per coupling step: ([0-9.eE+-]+)")
if sypd is None:
    sys.exit("no SYPD in %s -- the run did not report one" % log)

gpus = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS") or ""
rec = {
    "label": label,
    "sha": sha,
    "sypd": sypd,
    "step_s": step,
    "gpu": gpus,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    "measured_at": datetime.datetime.now().isoformat(timespec="seconds"),
}
with open(out, "w") as f:
    json.dump(rec, f, indent=2)
    f.write("\n")
print("wrote %s: SYPD %.6f, step %.6f s" % (out, sypd, step if step else float("nan")))
PYEOF
