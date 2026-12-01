#!/bin/bash
# Walk the RRTMGP PR-stack ladder at full AMIP, one reservation per rung.
#
# Order is main, #643, #644, #646, main again. The repeat of main is not
# padding: with one run per rung there is nothing to average, so the only
# honest error bar is a same-session null, and main-vs-main measured across the
# session is exactly that. Borrowing results/null-census.json's 1.869% instead
# would be quoting a floor from a different benchmark window, which this repo
# has already been burned by -- and both of its nulls have the same sign, so it
# is a confound that repeating does not shrink.
#
# One rung at a time, each released before the next is queued, so this never
# holds more than one GPU on a shared node.
#
# Usage, from the repo root:
#   nohup bash scripts/measure-rrtmgp-stack-amip.sh > amip-ladder.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."

RUNGS=${*:-"main pr643 pr644 pr646 main2"}

for rung in $RUNGS; do
    point=$rung
    [ "$rung" = "main2" ] && point=main   # the closing null re-runs main
    echo
    echo "################ $rung (RRTMGP point: $point) $(date -Is) ################"
    # Inside a calkit scheduler job the allocation is already held, and a
    # nested srun would only re-request the gres we have. From a login shell
    # each rung takes and releases its own reservation, so a shared node is
    # never held for the whole ladder.
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        runner=(bash scripts/run-rrtmgp-stack-amip.sh "$point")
    else
        runner=(srun --gpus=1 --mpi=none --time=120
                bash scripts/run-rrtmgp-stack-amip.sh "$point")
    fi
    if "${runner[@]}"; then
        # The runner writes results/.../amip/<point>.json; keep the rung's own
        # copy so the closing null does not overwrite the opening one.
        src=results/experiments/rrtmgp-stack/amip/${point}.json
        dst=results/experiments/rrtmgp-stack/amip/${rung}.json
        [ "$src" = "$dst" ] || cp "$src" "$dst"
        echo "$rung OK -> $dst"
    else
        echo "$rung FAILED (exit $?); continuing to the next rung" >&2
    fi
done

echo
echo "################ ladder done $(date -Is) ################"
ls -la results/experiments/rrtmgp-stack/amip/ 2>/dev/null
