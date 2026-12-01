#!/bin/bash
# Materialize the RRTMGP PR stack, and the arm that runs it, under /scratch.
#
# Two things live here. The four stack points are worktrees of RRTMGP.jl, each
# carrying one copy of the #642 solver benchmark -- the instrument is portable
# across all four checkouts even though the PRs are not portable across each
# other, which is what makes a ladder possible. The arm is a worktree set
# pinned to the baseline arm's own commits, where RRTMGP.jl is a symlink the
# AMIP runner flips: the manifest devs by relative path, so a rung of the
# ladder is one symlink target.
#
# Nothing here touches the project's own submodules. Pinning is by SHA, not by
# branch name, because all three of Dennis's branches have been force-pushed
# and a branch name is not a measurement's identity.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

STACK=/scratch/${USER}/rrtmgp-stack
ARM=$STACK/arm
INSTRUMENT_REF=origin/pb/amip-solver-benchmark
INSTRUMENT=test/amip_solver_gpu_benchmark.jl

mkdir -p "$STACK" "$ARM"

echo "=== fetching the stack ==="
git -C RRTMGP.jl fetch origin main dy/i32_indexing dy/climacore_fusion \
    dy/band_optics pb/amip-solver-benchmark

echo
echo "=== stack points ==="
for spec in "main:origin/main" \
            "pr643:origin/dy/i32_indexing" \
            "pr644:origin/dy/climacore_fusion" \
            "pr646:origin/dy/band_optics"; do
    label=${spec%%:*}
    sha=$(git -C RRTMGP.jl rev-parse "${spec#*:}")
    want=$(git -C "$STACK/$label" rev-parse HEAD 2>/dev/null || echo none)
    if [ "$want" != "$sha" ]; then
        git -C RRTMGP.jl worktree remove --force "$STACK/$label" 2>/dev/null || true
        git -C RRTMGP.jl worktree prune
        git -C RRTMGP.jl worktree add --detach "$STACK/$label" "$sha" >/dev/null
    fi
    # One instrument, four subjects: the same file in every checkout.
    git -C RRTMGP.jl show "$INSTRUMENT_REF:$INSTRUMENT" > "$STACK/$label/$INSTRUMENT"
    printf '  %-7s %s  instrument md5 %s\n' "$label" "${sha:0:9}" \
        "$(md5sum "$STACK/$label/$INSTRUMENT" | cut -c1-10)"
done

echo
echo "=== arm (baseline-arm commits; only RRTMGP varies) ==="
# The baseline arm is the upstream-like one -- ClimaCore at main, ClimaAtmos at
# a main commit -- which is the context a PR reviewer needs. Its commits are
# read from the superproject rather than written down here.
for d in ClimaCoupler.jl ClimaCore.jl ClimaAtmos.jl; do
    sha=$(git -C "$d" rev-parse HEAD)
    have=$(git -C "$ARM/$d" rev-parse HEAD 2>/dev/null || echo none)
    if [ "$have" != "$sha" ]; then
        git -C "$d" worktree remove --force "$ARM/$d" 2>/dev/null || true
        git -C "$d" worktree prune
        git -C "$d" worktree add --detach "$ARM/$d" "$sha" >/dev/null
    fi
    printf '  %-18s %s\n' "$d" "${sha:0:9}"
done
ln -sfn "$STACK/main" "$ARM/RRTMGP.jl"

echo
echo "=== relative dev paths, as the AMIP manifest reads them ==="
cd "$ARM/ClimaCoupler.jl/experiments/AMIP"
for p in ../../../ClimaCore.jl ../../../ClimaAtmos.jl ../../../RRTMGP.jl ../..; do
    target=$(readlink -f "$p" 2>/dev/null || echo MISSING)
    printf '  %-26s -> %s\n' "$p" "$target"
    [ "$target" = MISSING ] && { echo "dev path does not resolve" >&2; exit 1; }
done
echo
echo "setup complete"
