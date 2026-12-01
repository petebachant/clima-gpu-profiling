#!/usr/bin/env bash
# A GPU reservation holding a resident Julia REPL on the hottest kernel.
#
# Run it inside tmux. The reservation lasts hours and the setup costs ~19
# minutes, so a dropped SSH connection must not take it with it:
#
#   tmux new -s kernel
#   bash scripts/kernel-repl.sh
#
# Reattach later with `tmux attach -t kernel`.
#
# KERNEL_REPL_LEASE=1 starts the REPL with no reservation of its own, so the
# session outlives one: `lease_gpu!()` takes a GPU when there is work and
# `release_gpu!()` gives it back, with the model built inside the lease rather
# than at load. Nothing in device memory survives a release, so what carries
# across leases is this session's compiled code -- which is most of what the
# ~19 minutes buys. See scripts/gpu-lease.jl.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${TMUX:-}" ]; then
    echo "Not inside tmux. A dropped connection would kill a ~19 minute setup."
    echo "Run: tmux new -s kernel && bash scripts/kernel-repl.sh"
    exit 1
fi

# The same guard the pipeline's stages source, which also sets TMPDIR to
# /scratch -- a full /tmp kills a job during kernel compilation.
source scripts/gpu-guard.sh

# The AMIP environment keeps a toolchain-versioned manifest, and the default
# modules here give Julia 1.11, which reads the unversioned one instead: the
# REPL would resolve registry packages with none of our changes dev'd in. Load
# the toolchain the stages load, and check it, because a module rename would
# otherwise fail silently 19 minutes in.
module purge
module load climacommon/2026_11_06-1.13.3
if ! julia --version | grep -q ' 1\.13\.'; then
    echo "Expected Julia 1.13 after the module load, got: $(julia --version)" >&2
    echo "The AMIP manifest is Manifest-v1.13.toml; 1.11 would read a" \
         "different file and dev nothing." >&2
    exit 1
fi

PROJECT=${KERNEL_REPL_PROJECT:-ClimaCoupler.jl-mod/experiments/AMIP}
TIME=${KERNEL_REPL_TIME:-240}

# Stack the default environment behind the AMIP project so a globally
# installed Revise is importable. Adding Revise to the AMIP project instead
# would rewrite Manifest-v1.13.toml, an input of every profiling stage.
export JULIA_LOAD_PATH="@:@v#.#:@stdlib"

# Lease mode deliberately takes no reservation here: a REPL inside one dies
# with it, which is the thing this mode exists to avoid.
if [ "${KERNEL_REPL_LEASE:-0}" = 1 ]; then
    exec julia --project="$PROJECT" -i -e 'include("scripts/gpu-lease.jl")'
fi

exec srun --gpus=1 --mpi=none --time="$TIME" --pty \
    julia --project="$PROJECT" -i -e 'include("scripts/kernel-repl.jl")'
