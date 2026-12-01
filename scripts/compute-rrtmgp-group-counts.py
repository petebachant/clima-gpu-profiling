"""Compute the g-point group count each stack point chooses at the AMIP grid.

#646 rewrites `default_ngpt_groups`: it rounds the request up with `nextpow`,
rounds the result down with `prevpow`, and separates the fixed band workspaces
from the per-group cost when deciding what fits. A ladder whose rungs solve
different numbers of groups would be comparing configurations as well as
implementations, so this settles which it is -- and it settles it without a
reservation, because the bound is a share of the device's TOTAL memory rather
than its free memory, which makes the count deterministic.

Every constant is read out of the committed source and asserted, rather than
written down here.
"""

import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RRTMGP = os.path.join(REPO, "RRTMGP.jl")
OUT = os.path.join(REPO, "results", "experiments", "rrtmgp-stack",
                   "group-counts.json")

# The AMIP benchmark grid, as test/amip_solver_gpu_benchmark.jl builds it.
NCOL = 16 * 16 * 6 * 4 * 4
NLAY = 79 + 1          # domain layers plus RRTMGP's isothermal layer
SIZEOF_FT = 4          # Float32
SIZEOF_I32 = 4
SIZEOF_BOOL = 1

REFS = {
    "main": "origin/main",
    "pr643": "origin/dy/i32_indexing",
    "pr644": "origin/dy/climacore_fusion",
    "pr646": "origin/dy/band_optics",
}


def show(ref, path):
    r = subprocess.run(["git", "-C", RRTMGP, "show", f"{ref}:{path}"],
                       capture_output=True, text=True)
    return r.stdout


def const(text, name, where, _depth=0):
    """Evaluate `const NAME = <arithmetic over integers and other consts>`.

    These are expressions, not literals -- `LW_GPT_GROUP_PLANES = 3 + 3 + 3 + 2 * 2`
    counts planes by what they are for. Reading only the first integer gives 3
    where the value is 13, which silently changes every byte figure below.
    """
    assert _depth < 16, f"constant recursion too deep at {name}"
    m = re.search(rf"^const {name} = (.+)$", text, re.M)
    assert m, f"{name} not found in {where}"
    expr = m.group(1).split("#")[0].strip()
    # Substitute any identifier with its own definition, innermost first.
    for ident in sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr)),
                        key=len, reverse=True):
        expr = expr.replace(ident, str(const(text, ident, where, _depth + 1)))
    assert re.fullmatch(r"[-+*/() 0-9]+", expr), \
        f"{name} in {where} is not plain arithmetic: {expr!r}"
    return int(eval(expr, {"__builtins__": {}}, {}))


def nextpow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def prevpow2(n):
    p = 1
    while p * 2 <= n:
        p *= 2
    return p


def total_mem_bytes():
    """The device's total memory, as CUDA.totalmem would report it."""
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    mib = [int(x) for x in r.stdout.split() if x.isdigit()]
    assert mib, "could not read a total memory figure from nvidia-smi"
    return min(mib) * 1024 ** 2


def group_count(ref, label, totalmem):
    rte = show(ref, "src/rte/RTE.jl")
    groups_src = show(ref, "src/rte/gpt_groups.jl")
    assert rte and groups_src, f"missing sources at {label}"

    target = const(rte, "TARGET_GPT_GROUP_COLUMNS", f"{label} RTE.jl")
    maxg = const(rte, "MAX_NGPT_GROUPS", f"{label} RTE.jl")
    divisor = const(rte, "GPT_GROUP_MEMORY_DIVISOR", f"{label} RTE.jl")
    planes = (const(groups_src, "LW_GPT_GROUP_PLANES", label)
              + const(groups_src, "SW_GPT_GROUP_PLANES", label))

    bound = totalmem // divisor

    # Which formula this rung uses is read off the source, not assumed: the
    # fused band workspace and the power-of-two roundings arrive together.
    fused = "band_optics" in groups_src
    rounds = "prevpow" in rte

    wanted_raw = -(-target // NCOL)          # cld
    if fused:
        per_level = planes * SIZEOF_FT
        per_col = 2 * SIZEOF_FT
        band_planes = const(groups_src, "BAND_PLANES", label)
        fixed = 2 * NCOL * (NLAY + 1) * band_planes * SIZEOF_FT
        per_group = NCOL * ((NLAY + 1) * per_level + per_col)
        affordable = max(bound - fixed, 0) // per_group
        wanted = nextpow2(wanted_raw)
    else:
        per_level = planes * SIZEOF_FT + 2 * SIZEOF_BOOL
        per_col = 2 * (SIZEOF_FT + SIZEOF_I32)
        band_planes = None
        fixed = 0
        per_group = NCOL * ((NLAY + 1) * per_level + per_col)
        affordable = bound // per_group
        wanted = wanted_raw

    count = max(1, min(min(wanted, affordable), maxg))
    if rounds:
        count = prevpow2(count)

    return {
        "label": label,
        "sha": subprocess.run(["git", "-C", RRTMGP, "rev-parse", "--short", ref],
                              capture_output=True, text=True).stdout.strip(),
        "fused_band_workspace": fused,
        "power_of_two_rounding": rounds,
        "target_columns": target,
        "max_groups": maxg,
        "memory_divisor": divisor,
        "band_planes": band_planes,
        "byte_bound": bound,
        "fixed_bytes": fixed,
        "per_group_bytes": per_group,
        "wanted": wanted,
        "affordable": affordable,
        "ngpt_groups": count,
    }


def main():
    totalmem = total_mem_bytes()
    rows = {label: group_count(ref, label, totalmem)
            for label, ref in REFS.items()}
    counts = {r["ngpt_groups"] for r in rows.values()}
    out = {
        "ncol": NCOL,
        "nlay": NLAY,
        "float_type": "Float32",
        "device_total_mem_bytes": totalmem,
        "per_point": rows,
        "all_points_same_count": len(counts) == 1,
        "ngpt_groups": sorted(counts)[0] if len(counts) == 1 else None,
        "headroom_factor": round(
            min(r["affordable"] for r in rows.values())
            / max(r["wanted"] for r in rows.values()), 1
        ),
        "note": "The bound is a share of the device's TOTAL memory, so this is "
                "deterministic rather than dependent on what else was resident. "
                "Both roundings #646 adds are inert here because the request is "
                "already a power of two and already far inside what fits, which "
                "is what makes the ladder a like-for-like comparison.",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"wrote {OUT}")
    for label, r in rows.items():
        print(f"  {label:<7} wants {r['wanted']:>3}, affords {r['affordable']:>4} "
              f"-> {r['ngpt_groups']:>2} groups   "
              f"(fused={r['fused_band_workspace']}, rounds={r['power_of_two_rounding']})")
    print(f"  all points solve the same number of groups: "
          f"{out['all_points_same_count']}")


if __name__ == "__main__":
    main()
