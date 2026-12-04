"""Compare the two AMIP arms' diagnostics, field by field and day by day.

The files carry the superproject commit as an attribute, so their bytes differ
even when every value agrees; this compares the data variables instead.

A difference is scaled by the baseline field's own spatial standard deviation
on that day, so fields with different units share one axis. One chaotic run
seeded by a rounding difference grows roughly exponentially from day to day,
while a systematic change is already large on the first day, so the growth
curve says more than any single day does.
"""

import argparse
import hashlib
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ZONAL_FIELDS = ["ta", "hus", "ua", "wa", "cl", "clw", "cli", "husra", "hussn", "tke"]
SURFACE_FIELDS = ["pr", "rlut", "rsut", "tas", "hfls", "hfss", "clwvi", "clivi"]


def run_dir(log_path):
    """The directory an AMIP run wrote, as its own log names it."""
    text = pathlib.Path(log_path).read_text(errors="replace")
    found = re.findall(r"Output directories (\S+)", text)
    assert len(found) == 1, f"{log_path}: {len(found)} output directories named"
    path = pathlib.Path(found[0])
    assert path.is_dir(), f"{path}, named by {log_path}, is gone; re-run that arm"
    return path


def data_vars(ds):
    return [v for v in ds.data_vars if "time" in ds[v].dims and v != "time_bnds"]


def weights(da):
    w = np.cos(np.deg2rad(da["lat"].values.astype(np.float64)))
    return w / w.sum()


def global_mean(a, w):
    """Area-weighted mean over lat and lon of an array laid out (..., lat, lon)."""
    return np.einsum("...ij,i->...", a, w) / a.shape[-1]


def compare(base, mod):
    """Statistics for one variable; arrays are (time, [z,] lat, lon)."""
    w = weights(base)
    b = base.transpose("time", ...).values.astype(np.float64)
    m = mod.transpose("time", ...).values.astype(np.float64)
    assert b.shape == m.shape, f"{base.name}: shapes {b.shape} vs {m.shape}"
    nan_b, nan_m = np.isnan(b), np.isnan(m)
    identical = bool(np.array_equal(nan_b, nan_m) and np.array_equal(b[~nan_b], m[~nan_m]))
    days = []
    for t in range(b.shape[0]):
        bt, mt = b[t], m[t]
        ok = ~(np.isnan(bt) | np.isnan(mt))
        d = np.where(ok, mt - bt, 0.0)
        scale = float(np.nanstd(bt))
        rms = float(np.sqrt((d[ok] ** 2).mean())) if ok.any() else 0.0
        gm_b = float(np.nanmean(global_mean(np.where(ok, bt, 0.0), w)))
        gm_d = float(np.mean(global_mean(d, w)))
        days.append(
            {
                "max_abs": float(np.abs(d).max()),
                "rms": rms,
                "rms_over_std": rms / scale if scale > 0 else 0.0,
                "n_differ": int((d != 0).sum()),
                "global_mean_baseline": gm_b,
                "global_mean_change": gm_d,
                "global_mean_change_over_std": gm_d / scale if scale > 0 else 0.0,
            }
        )
    return {
        "identical": identical,
        "units": str(base.attrs.get("units", "")),
        "shape": list(b.shape),
        "days": days,
    }


def zonal(da, t):
    """Zonal mean on day t, as (z, lat)."""
    return da.isel(time=t).mean("lon").transpose("z_reference", "lat")


def plot_growth(stats, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ranked = sorted(stats, key=lambda k: -stats[k]["days"][0]["rms_over_std"])
    top = set(ranked[:8])
    for name, s in stats.items():
        y = [max(d["rms_over_std"], 1e-12) for d in s["days"]]
        x = range(1, len(y) + 1)
        if name in top:
            ax.plot(x, y, marker="o", lw=1.6, label=name)
        else:
            ax.plot(x, y, color="0.75", lw=0.8, zorder=0)
    ax.set_yscale("log")
    ax.set_xlabel("day of the run (daily mean)")
    ax.set_ylabel("RMS difference / baseline spatial std")
    ax.set_title("Divergence of mod from baseline, every diagnostic")
    ax.legend(fontsize=8, ncol=2, title="largest on day 1", title_fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_zonal(pairs, path):
    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(10, 2.6 * n), squeeze=False)
    for row, (name, b, m) in enumerate(pairs):
        nt = b.sizes["time"]
        for col, t in enumerate([0, nt - 1]):
            ax = axes[row, col]
            zb = zonal(b, t)
            dz = zonal(m, t) - zb
            lim = float(np.nanmax(np.abs(dz.values))) or 1.0
            z_km = zb["z_reference"].values / 1e3
            pc = ax.pcolormesh(zb["lat"], z_km, dz, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
            ax.contour(zb["lat"], z_km, zb, colors="k", linewidths=0.4, levels=8)
            ax.set_ylim(0, 20)
            ax.set_title(f"{name}: mod - baseline, day {t + 1}", fontsize=9)
            if col == 0:
                ax.set_ylabel("z (km)")
            fig.colorbar(pc, ax=ax, label=b.attrs.get("units", ""))
    for ax in axes[-1]:
        ax.set_xlabel("latitude")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_profiles(pairs, path):
    n = len(pairs)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 4.5), squeeze=False)
    for ax, (name, b, m) in zip(axes[0], pairs):
        w = xr.DataArray(weights(b), dims="lat", coords={"lat": b["lat"]})
        z_km = b["z_reference"].values / 1e3
        for t in range(b.sizes["time"]):
            d = (m.isel(time=t) - b.isel(time=t)).weighted(w).mean(("lat", "lon"))
            ax.plot(d, z_km, label=f"day {t + 1}")
        ax.axvline(0, color="k", lw=0.5)
        ax.set_ylim(0, 20)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel(f"global-mean change ({b.attrs.get('units', '')})", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel("z (km)")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_maps(pairs, path):
    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(11, 2.6 * n), squeeze=False)
    for row, (name, b, m) in enumerate(pairs):
        t = b.sizes["time"] - 1
        bt = b.isel(time=t).transpose("lat", "lon")
        dt = m.isel(time=t).transpose("lat", "lon") - bt
        pc = axes[row, 0].pcolormesh(b["lon"], b["lat"], bt, shading="auto")
        fig.colorbar(pc, ax=axes[row, 0], label=b.attrs.get("units", ""))
        axes[row, 0].set_title(f"{name}: baseline, day {t + 1}", fontsize=9)
        lim = float(np.nanmax(np.abs(dt.values))) or 1.0
        pc = axes[row, 1].pcolormesh(b["lon"], b["lat"], dt, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        fig.colorbar(pc, ax=axes[row, 1], label=b.attrs.get("units", ""))
        axes[row, 1].set_title(f"{name}: mod - baseline, day {t + 1}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-log", help="the baseline AMIP stage's scheduler log")
    ap.add_argument("--mod-log", help="the mod AMIP stage's scheduler log")
    # For a pair whose logs a later run has overwritten.
    ap.add_argument("--baseline-dir", help="a baseline run directory, instead of a log")
    ap.add_argument("--mod-dir", help="a mod run directory, instead of a log")
    ap.add_argument("--out", default="results/amip-answer-diff.json")
    ap.add_argument("--fig-dir", default="results/amip-answer-diff")
    args = ap.parse_args()

    for log, d in ((args.baseline_log, args.baseline_dir), (args.mod_log, args.mod_dir)):
        assert (log is None) != (d is None), "give each arm a log or a directory, not both"
    base_dir = run_dir(args.baseline_log) if args.baseline_log else pathlib.Path(args.baseline_dir)
    mod_dir = run_dir(args.mod_log) if args.mod_log else pathlib.Path(args.mod_dir)
    assert base_dir.is_dir() and mod_dir.is_dir(), (base_dir, mod_dir)
    assert base_dir.resolve() != mod_dir.resolve(), "both logs name one directory"
    # One digest per arm over every variable's values, so passes can be
    # compared for answer changes without keeping the runs.
    digests = {"baseline": hashlib.sha256(), "mod": hashlib.sha256()}
    rel = lambda d: {p.relative_to(d).as_posix() for p in d.rglob("*.nc")}
    base_files, mod_files = rel(base_dir), rel(mod_dir)
    common = sorted(base_files & mod_files)
    # An empty or truncated run would read as two identical arms.
    assert len(common) > 20, f"only {len(common)} diagnostics in common"

    stats, nc_meta = {}, {}
    keep = {}
    for f in common:
        with xr.open_dataset(base_dir / f) as db, xr.open_dataset(mod_dir / f) as dm:
            nc_meta[f] = {
                "baseline_commit": db.attrs.get("commit_hash"),
                "mod_commit": dm.attrs.get("commit_hash"),
            }
            for v in data_vars(db):
                assert v in dm, f"{f}: {v} missing from mod"
                key = f"{pathlib.Path(f).parent.name}/{v}" + ("" if "average" in f else f" ({pathlib.Path(f).stem})")
                b, m = db[v].load(), dm[v].load()
                for arm, da in (("baseline", b), ("mod", m)):
                    digests[arm].update(key.encode())
                    digests[arm].update(np.ascontiguousarray(da.values).tobytes())
                stats[key] = compare(b, m)
                if v in ZONAL_FIELDS + SURFACE_FIELDS and "average" in f:
                    keep[v] = (b, m)

    fig_dir = pathlib.Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_growth(stats, fig_dir / "growth.png")
    zonal_pairs = [(v, *keep[v]) for v in ZONAL_FIELDS if v in keep]
    surface_pairs = [(v, *keep[v]) for v in SURFACE_FIELDS if v in keep]
    plot_zonal(zonal_pairs, fig_dir / "zonal-means.png")
    plot_profiles(zonal_pairs, fig_dir / "global-mean-profiles.png")
    plot_maps(surface_pairs, fig_dir / "surface-maps.png")

    n_identical = sum(s["identical"] for s in stats.values())
    day1 = sorted(stats, key=lambda k: -stats[k]["days"][0]["rms_over_std"])
    last = sorted(stats, key=lambda k: -stats[k]["days"][-1]["rms_over_std"])
    out = {
        "baseline_dir": base_dir.as_posix(),
        "mod_dir": mod_dir.as_posix(),
        "answer_digest": {arm: h.hexdigest()[:16] for arm, h in digests.items()},
        "files_compared": len(common),
        "files_only_in_baseline": sorted(base_files - mod_files),
        "files_only_in_mod": sorted(mod_files - base_files),
        "commits": sorted({(m["baseline_commit"], m["mod_commit"]) for m in nc_meta.values()}, key=str),
        "n_variables": len(stats),
        "n_identical": n_identical,
        "bitwise_identical": n_identical == len(stats),
        "largest_day1": [
            {"variable": k, "rms_over_std": round(stats[k]["days"][0]["rms_over_std"], 8)} for k in day1[:10]
        ],
        "largest_last_day": [
            {"variable": k, "rms_over_std": round(stats[k]["days"][-1]["rms_over_std"], 8)} for k in last[:10]
        ],
        # Single-instant fields (orography, land fraction) only reach day 1.
        "max_rms_over_std_by_day": [
            max(s["days"][t]["rms_over_std"] for s in stats.values() if len(s["days"]) > t)
            for t in range(max(len(s["days"]) for s in stats.values()))
        ],
        "variables": stats,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"{len(common)} files, {len(stats)} variables, {n_identical} bitwise identical")
    print("max RMS/std by day:", " ".join(f"{x:.3g}" for x in out["max_rms_over_std_by_day"]))
    for r in out["largest_day1"][:5]:
        print(f"  day 1 {r['rms_over_std']:.3g}  {r['variable']}")


if __name__ == "__main__":
    main()
