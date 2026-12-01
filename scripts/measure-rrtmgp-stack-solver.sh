#!/bin/bash
# Time the AMIP solver call at every point of the RRTMGP PR stack, inside one
# GPU reservation.
#
# The stack is main <- #643 <- #644 <- #646, each PR based on the one below it.
# #644 and #646 do not apply to main on their own (5 and 7 hot-path conflicts),
# so a "PR alone" arm would be code that exists in no PR. What is measurable is
# the ladder: each point's cost, and so each PR's marginal contribution given
# the ones beneath it, which is the order a reviewer reads them in anyway.
#
# Repeats run round-robin rather than grouped by point, so a machine that
# drifts over the reservation spreads that drift across all four points instead
# of charging it to whichever ran last.
#
# Usage, from the repo root and inside a reservation:
#   srun --gpus=1 --mpi=none --time=150 bash scripts/measure-rrtmgp-stack-solver.sh [repeats]
set -euo pipefail
cd "$(dirname "$0")/.."

source scripts/gpu-guard.sh
module purge
module load climacommon/2026_11_06-1.13.3
export CLIMACOMMS_DEVICE=CUDA

REPEATS=${1:-3}
WT=/scratch/${USER}/rrtmgp-stack
OUTDIR=results/experiments/rrtmgp-stack/solver
LABELS=(main pr643 pr644 pr646)

mkdir -p "$OUTDIR"

echo "=== instantiating each checkout's test environment ==="
for label in "${LABELS[@]}"; do
    [ -d "$WT/$label" ] || { echo "missing worktree $WT/$label" >&2; exit 1; }
    echo "--- $label ($(git -C "$WT/$label" rev-parse --short HEAD)) ---"
    julia --project="$WT/$label/test" -e "
        using Pkg
        Pkg.develop(path = raw\"$WT/$label\")
        Pkg.instantiate()
        Pkg.precompile()
    "
done

echo
echo "=== dependency agreement across the four checkouts ==="
# A ladder is only a ladder if every rung resolved the same dependencies. The
# four Project.tomls are identical, so they should; this says so rather than
# assuming it, because a differing dep version would be charged to a PR.
python3 - "${LABELS[@]}" <<'PYEOF'
import re, sys, hashlib, os
wt = "/scratch/%s/rrtmgp-stack" % os.environ["USER"]
digests = {}
for label in sys.argv[1:]:
    path = os.path.join(wt, label, "test", "Manifest.toml")
    deps = {}
    name = None
    for line in open(path):
        m = re.match(r'^\[\[deps\.([A-Za-z0-9_]+)\]\]', line)
        if m:
            name = m.group(1)
            continue
        m = re.match(r'^version = "(.*)"', line)
        if m and name:
            deps[name] = m.group(1)
    deps.pop("RRTMGP", None)  # the subject, dev'd by path
    blob = "\n".join(f"{k}={v}" for k, v in sorted(deps.items()))
    digests[label] = (hashlib.sha256(blob.encode()).hexdigest()[:12], len(deps))
for label, (d, n) in digests.items():
    print(f"  {label:<8} {n:>3} deps  digest {d}")
uniq = {d for d, _ in digests.values()}
if len(uniq) != 1:
    sys.exit("FATAL: the four checkouts resolved different dependencies; "
             "a version difference would be charged to a PR")
print("  all four agree -- every rung resolved the same dependency versions")
PYEOF

echo
echo "=== measuring (round-robin, ${REPEATS} repeats) ==="
for r in $(seq 1 "$REPEATS"); do
    for label in "${LABELS[@]}"; do
        sha=$(git -C "$WT/$label" rev-parse HEAD)
        julia --project="$WT/$label/test" scripts/measure-rrtmgp-solver.jl \
            --test-dir "$WT/$label/test" \
            --out "$OUTDIR/${label}-r${r}.json" \
            --label "$label" --sha "$sha" --repeat "$r"
    done
done

echo
echo "=== done; $(ls -1 "$OUTDIR"/*.json 2>/dev/null | wc -l) measurements in $OUTDIR ==="
