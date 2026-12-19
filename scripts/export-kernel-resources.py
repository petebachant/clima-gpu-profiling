"""Export per-kernel register/spill/occupancy stats from the Nsight Compute reports.

The nsys-derived table (results/top-kernels.csv) carries timings and registers
per thread, but not spilling -- nsys does not collect it. Spilling is the
mechanism behind this project's headline result, so it is only visible here.

The omission was starkest at the fusion-only stage: the hot microphysics kernel
sat at the 255-register cap in BOTH arms and at the same 12.4% occupancy, so the
nsys table showed an unchanged number while the kernel ran 28.6% faster. All of
the difference was spill traffic.

The `_baseline` and `_mod` columns are only a real comparison if both ncu
stages ran at the same revision. They did not between 2026-08-20 and 2026-08-23,
when the stages were frozen independently, and the table silently presented two
unrelated runs as one. The rule that prevents it is in AGENTS.md: freeze and
unfreeze the two ncu stages TOGETHER. This script prints each arm's revision and
treatment when it runs, so the stage log records which state the table
describes.

Arms are paired by Nsight Compute's launch ID rather than by kernel name. The
name embeds the source line of the broadcast, which moves whenever code is added
above it: on 2026-10-21 every line had shifted by four, so all twelve rows came
out half empty, one arm each, and nothing in the file said the comparison had
gone missing.

Reads the `*-details.csv` files Nsight Compute exports, so it needs no GPU and
no ncu install.
"""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

RESULTS = Path("results/ncu")
OUT = Path("results/kernel-resources.csv")

# (section, metric name) in the ncu export -> column name here. The section
# is needed because "Memory Throughput" appears twice, as % and as GB/s.
SOL = "GPU Speed Of Light Throughput"
US_PER = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0,
          "ms": 1e3, "msecond": 1e3, "s": 1e6, "second": 1e6}
METRICS = {
    ("Launch Statistics", "Registers Per Thread"): "registers",
    ("Memory Workload Analysis", "Local Memory Spilling Requests"): "spill_requests",
    ("Memory Workload Analysis", "Local Memory Spilling Request Overhead"): "spill_overhead_pct",
    ("Launch Statistics", "Stack Size"): "stack_bytes",
    ("Occupancy", "Block Limit Registers"): "block_limit_registers",
    ("Occupancy", "Achieved Occupancy"): "achieved_occupancy_pct",
    ("Occupancy", "Theoretical Occupancy"): "theoretical_occupancy_pct",
    (SOL, "Duration"): "duration_us",
    (SOL, "Compute (SM) Throughput"): "sm_throughput_pct",
    (SOL, "Memory Throughput"): "memory_throughput_pct",
    (SOL, "DRAM Throughput"): "dram_throughput_pct",
    ("Compute Workload Analysis", "Executed Ipc Active"): "ipc_active",
    ("Compute Workload Analysis", "Issue Slots Busy"): "issue_slots_busy_pct",
    ("Scheduler Statistics", "No Eligible"): "no_eligible_pct",
    ("Warp State Statistics", "Warp Cycles Per Issued Instruction"): "cycles_per_issue",
    ("Warp State Statistics", "Avg. Active Threads Per Warp"): "active_threads_per_warp",
    ("Instruction Statistics", "Executed Instructions"): "executed_instructions",
    ("Memory Workload Analysis", "L1/TEX Hit Rate"): "l1_hit_pct",
    ("Memory Workload Analysis", "L2 Hit Rate"): "l2_hit_pct",
}


def load(tag):
    """Collapse the long-format ncu export into one record per profiled launch."""
    path = RESULTS / f"{tag}-details.csv"
    if not path.exists():
        sys.exit(f"missing {path}; run the ncu stages first")
    out = {}
    for row in csv.DictReader(path.open()):
        # A kernel launched from a closure has no function name, so its name
        # starts at `_FILE_` with no `__FILE_` separator to split on.
        name = row["Kernel Name"]
        if name.startswith("_FILE_"):
            fn, src = "", name[len("_FILE_"):]
        else:
            fn, _, src = name.partition("__FILE_")
        line = re.search(r"_L(\d+)$", src)
        rec = out.setdefault(
            int(row["ID"]),
            {
                "fn": fn,
                # The path differs between arms only by the `-mod` suffix on the
                # package directory; the line number is held separately because
                # it legitimately differs and so cannot identify the kernel.
                "file": re.sub(r"_L\d+$", "", src).replace("_jl_mod_", "_jl_"),
                "line": line.group(1) if line else "",
                "grid": row["Grid Size"],
                "block": row["Block Size"],
            },
        )
        metric = METRICS.get((row["Section Name"], row["Metric Name"]))
        if metric is not None:
            rec[metric] = row["Metric Value"]
            # Nsight Compute picks a duration unit per launch, us or ms.
            if metric == "duration_us":
                scale = US_PER[row["Metric Unit"]]
                rec[metric] = f"{num(row['Metric Value']) * scale:.3f}"
    return out


def num(x):
    """Parse a metric value, tolerating thousands separators.

    Nsight Compute is not consistent about these: the same metric exported as
    `25484544` from one run came back as `25,075,872` from the next. Without the
    strip, float() raises, the spill summary silently reports zero spilling
    kernels, and the one number this table exists to surface goes missing.
    """
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


def provenance(tag):
    """Which project state does this arm's ncu export actually describe?

    The two ncu stages are frozen independently and are expensive, so in
    practice they get refreshed at different times -- on 2026-08-20 and
    2026-08-23 respectively, three days and one experiment apart. The table then
    puts `_baseline` and `_mod` side by side as though they were one comparison
    when they were two unrelated runs, and a copy shared outside this repo
    carries no way to notice. So stamp each arm with the commit that last wrote
    its export and the treatment recorded there.
    """
    path = RESULTS / f"{tag}-details.csv"

    def git(*args):
        return subprocess.run(
            ["git", *args], capture_output=True, text=True
        ).stdout.strip()

    # A freshly regenerated export is not committed yet, so `git log` on it
    # reports whichever OLD commit last touched it -- stamping new data with a
    # stale revision, which is worse than no stamp at all. Check dirtiness
    # first and read the live treatment.json in that case.
    dirty = bool(git("status", "--porcelain", "--", str(path)))
    if dirty:
        sha = "UNCOMMITTED (working tree)"
        treat = Path("results/treatment.json").read_text() if Path(
            "results/treatment.json"
        ).exists() else ""
    else:
        sha = git("log", "-1", "--format=%h %cs", "--", str(path)) or "unknown"
        treat = git("show", f"{sha.split()[0]}:results/treatment.json")

    differs, subs = "unknown", {}
    try:
        t = json.loads(treat)
        differs = t.get("arms_differ_in")
        differs = (
            "null test (arms identical)" if differs == []
            else ", ".join(differs or []) or "unrecorded"
        )
        subs = {k: v.get("sha", "")[:9] for k, v in (t.get("submodules") or {}).items()}
    except Exception:
        pass
    return sha, differs, subs


def main():
    base, mod = load("baseline"), load("mod")
    cols = list(METRICS.values())

    # Nsight Compute numbers the launches it profiles in execution order and both
    # arms run the same config, so launch i is the same broadcast in both. The
    # guard is that its function and file agree, and its grid too unless the
    # register count differs, since ClimaCore sizes block and grid from it.
    if set(base) != set(mod):
        sys.exit(
            f"arms profiled different launches: baseline {sorted(base)},"
            f" mod {sorted(mod)}; the table cannot be paired"
        )
    for i in sorted(base):
        fields = ["fn", "file"]
        if base[i].get("registers") == mod[i].get("registers"):
            fields.append("grid")
        for field in fields:
            if base[i][field] != mod[i][field]:
                sys.exit(
                    f"launch {i} is not the same kernel in both arms:"
                    f" {field} {base[i][field]!r} vs {mod[i][field]!r};"
                    " the table cannot be paired"
                )

    rows = []
    for i in sorted(base):
        b, m = base[i], mod[i]
        rec = {
            "launch": i,
            "kernel": f"{b['fn']}__FILE_{b['file']}",
            "line_baseline": b["line"],
            "line_mod": m["line"],
        }
        for c in cols:
            rec[f"{c}_baseline"] = b.get(c, "")
            rec[f"{c}_mod"] = m.get(c, "")
        rows.append(rec)

    # Rank by baseline register pressure: the kernels at the cap are the ones
    # where spilling is even possible, so they belong at the top.
    rows.sort(key=lambda r: num(r["registers_baseline"]) or -1, reverse=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pb, pm = provenance("baseline"), provenance("mod")
    # Provenance is reported to stdout (and so into the stage log), not written
    # into the CSV: a commented header makes the file awkward to load in tools
    # that do not skip `#`. The structural guard against a mismatched comparison
    # is the freeze rule in AGENTS.md -- the two ncu stages are frozen and
    # unfrozen together, so the arms cannot drift apart in the first place.
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "launch", "kernel", "line_baseline", "line_mod",
        ] + [
            f"{c}_{case}" for c in cols for case in ("baseline", "mod")
        ])
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {OUT} ({len(rows)} kernels)")
    print(f"  baseline arm from {pb[0]}  [{pb[1]}]")
    print(f"  mod arm      from {pm[0]}  [{pm[1]}]")
    if pb[0] != pm[0] and "UNCOMMITTED" not in pb[0] + pm[0]:
        print("  WARNING: arms exported by different commits; the side-by-side"
              " comparison in this file is not a single run")
    spillers = [
        r for r in rows
        if (num(r["spill_requests_baseline"]) or 0) > 0
        or (num(r["spill_requests_mod"]) or 0) > 0
    ]
    print(f"kernels spilling in either case: {len(spillers)}")
    for r in spillers:
        short = r["kernel"].split("__FILE_")[0][:48]
        print(
            f"  {short:<50}"
            f" regs {r['registers_baseline']:>4} -> {r['registers_mod']:<4}"
            f" spill {r['spill_overhead_pct_baseline']:>6}%"
            f" -> {r['spill_overhead_pct_mod']:>6}%"
        )


if __name__ == "__main__":
    main()
