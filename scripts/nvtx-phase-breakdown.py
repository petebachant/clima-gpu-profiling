"""Attribute each arm's device time to the NVTX ranges that launched it.

A kernel counts toward every distinct range name on the host stack that was
open when it was launched, so phases nest: `ldiv!` sits inside `solve_newton!`.
Range names drop their argument lists and source paths, which carry line
numbers that move between stacks and would split one phase across two names.
"""

import argparse
import collections
import json
import sqlite3


def phase_times(path):
    con = sqlite3.connect(path)
    names = dict(con.execute("select id, value from StringIds"))
    ranges = collections.defaultdict(list)
    # 59/60 are push/pop and start/end ranges; marks have no end.
    for start, end, tid, text, text_id in con.execute(
        """select start, end, globalTid, text, textId from NVTX_EVENTS
           where end is not null and eventType in (59, 60)
           order by globalTid, start"""
    ):
        label = (text or names.get(text_id, "?")).split("(")[0].strip()
        ranges[tid].append((start, end, label))
    launches = collections.defaultdict(list)
    for tid, start, dur in con.execute(
        """select r.globalTid, r.start, k.end - k.start
           from CUPTI_ACTIVITY_KIND_RUNTIME r
           join CUPTI_ACTIVITY_KIND_KERNEL k on k.correlationId = r.correlationId
           order by r.globalTid, r.start"""
    ):
        launches[tid].append((start, dur))
    span_s = con.execute(
        "select (max(end) - min(start)) / 1e9 from CUPTI_ACTIVITY_KIND_KERNEL"
    ).fetchone()[0]

    ms = collections.Counter()
    count = collections.Counter()
    total_ns = 0
    n_launches = 0
    for tid, ls in launches.items():
        rs = ranges.get(tid, [])
        stack = []
        i = 0
        for start, dur in ls:
            while i < len(rs) and rs[i][0] <= start:
                stack.append(rs[i])
                i += 1
            stack = [r for r in stack if r[1] >= start]
            total_ns += dur
            n_launches += 1
            for label in {r[2] for r in stack}:
                ms[label] += dur / 1e6
                count[label] += 1
    assert n_launches > 0, f"{path}: no kernels"
    return {
        "device_ms": total_ns / 1e6,
        "launches": n_launches,
        "kernel_span_s": span_s,
        "phases": {k: {"ms": ms[k], "launches": count[k]} for k in ms},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="results/nsys/baseline.sqlite")
    ap.add_argument("--mod", default="results/nsys/mod.sqlite")
    ap.add_argument("--out", default="results/nvtx-phases.json")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    base = phase_times(args.baseline)
    mod = phase_times(args.mod)
    # A truncated trace reads as a huge saving; the two arms profile the same
    # number of steps, so their spans must be the same order of magnitude.
    ratio = mod["kernel_span_s"] / base["kernel_span_s"]
    assert 0.3 < ratio < 3, f"kernel spans differ {ratio:.2f}x; a trace may be truncated"

    labels = set(base["phases"]) | set(mod["phases"])
    zero = {"ms": 0.0, "launches": 0}
    rows = []
    for label in labels:
        b = base["phases"].get(label, zero)
        m = mod["phases"].get(label, zero)
        rows.append(
            {
                "phase": label,
                "baseline_ms": round(b["ms"], 1),
                "mod_ms": round(m["ms"], 1),
                "change_ms": round(m["ms"] - b["ms"], 1),
                "baseline_launches": b["launches"],
                "mod_launches": m["launches"],
                "baseline_pct_of_device": round(100 * b["ms"] / base["device_ms"], 2),
            }
        )
    rows.sort(key=lambda r: -abs(r["change_ms"]))

    out = {
        "baseline": {k: base[k] for k in ("device_ms", "launches", "kernel_span_s")},
        "mod": {k: mod[k] for k in ("device_ms", "launches", "kernel_span_s")},
        "device_change_pct": round(100 * (mod["device_ms"] / base["device_ms"] - 1), 2),
        "phases": rows[: args.top],
        # Keyed by name so documents and answers can cite one phase directly.
        "by_phase": {r["phase"]: r for r in rows[: args.top]},
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"device {base['device_ms']:.0f} -> {mod['device_ms']:.0f} ms "
          f"({out['device_change_pct']:+.2f}%)")
    for r in rows[:10]:
        print(f"{r['change_ms']:+9.0f} ms  {r['baseline_ms']:8.0f} -> {r['mod_ms']:8.0f}  {r['phase'][:70]}")


if __name__ == "__main__":
    main()
