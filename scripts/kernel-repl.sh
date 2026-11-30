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

PROJECT=${KERNEL_REPL_PROJECT:-ClimaCoupler.jl-mod/experiments/AMIP}
TIME=${KERNEL_REPL_TIME:-240}

# Stack the default environment behind the AMIP project so a globally
# installed Revise is importable. Adding Revise to the AMIP project instead
# would rewrite Manifest-v1.13.toml, an input of every profiling stage.
export JULIA_LOAD_PATH="@:@v#.#:@stdlib"

exec srun --gpus=1 --mpi=none --time="$TIME" --pty \
    julia --project="$PROJECT" -i -e 'include("scripts/kernel-repl.jl")'
