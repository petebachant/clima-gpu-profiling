"""Score AMIP runs for stability, against ERA5, and against each other.

Each run is named by its scheduler log, which names the directory the run
wrote; a run that died is recorded as such instead of failing the stage, since
for a stability probe that is the result.

Against ERA5, each run's daily means are scored by area-weighted RMSE and bias
per day, with ERA5's own initial state held fixed (persistence) as the floor a
forecast has to beat. Upper-air fields are put on pressure levels by
interpolating each daily mean in log pressure using the daily mean pressure,
which is not the daily mean on the level; the approximation is the same for
every run, so it moves the scores rather than their differences.

Between runs, the RMS difference of the same fields is scaled by the baseline
field's spatial standard deviation, so a pair whose distance is near the
roundoff-perturbed pair's is indistinguishable from chaos, and a pair well
above it is a systematic change.
"""

import argparse
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

G = 9.80665
LEVELS = [850, 500, 250]
UPPER = {
    "ta": "temperature",
    "hus": "specific_humidity",
    "ua": "u_component_of_wind",
    "va": "v_component_of_wind",
    "zg": "geopotential",
}
SURFACE = {
    "tas": "2m_temperature",
    "pr": "total_precipitation_6hr",
    "prw": "total_column_water_vapour",
    "clt": "total_cloud_cover",
    "hfls": "mean_surface_latent_heat_flux",
    "hfss": "mean_surface_sensible_heat_flux",
}
# Mass fractions and paths that a stable run keeps non-negative.
NON_NEGATIVE = ["hus", "clw", "cli", "husra", "hussn", "prw", "clwvi", "clivi"]
HEADLINE = ["zg500", "ta850", "ua250", "hus850", "tas", "pr"]
UNITS = {"ta": "K", "hus": "g/kg", "ua": "m/s", "va": "m/s", "zg": "m", "tas": "K",
         "pr": "mm/day", "prw": "kg/m2", "clt": "%", "hfls": "W/m2", "hfss": "W/m2"}


def sig(x):
    """Six significant figures, so small-valued fields keep their resolution."""
    return float(f"{float(x):.6g}")


def units(key):
    return UNITS[key.rstrip("0123456789")]


def read_log(log_path):
    """The directory a run wrote (None if its log names none) and its figures."""
    text = pathlib.Path(log_path).read_text(errors="replace")
    found = re.findall(r"Output directories (\S+)", text)
    assert len(found) <= 1, f"{log_path}: {len(found)} output directories named"
    status = re.findall(r"stability-probe exit status: (\d+)", text)
    sypd = re.findall(r"Info: SYPD: ([\d.eE+-]+)", text)
    step = re.findall(r"Walltime per coupling step: ([\d.eE+-]+)", text)
    rec = {
        "exit_status": int(status[-1]) if status else None,
        "sypd": float(sypd[-1]) if sypd else None,
        "walltime_per_step_s": float(step[-1]) if step else None,
    }
    if not found:
        return None, rec
    path = pathlib.Path(found[0])
    assert path.is_dir(), f"{path}, named by {log_path}, is gone; re-run that run"
    return path, rec


def open_var(directory, name):
    path = directory / "clima_atmos" / f"{name}_1d_average.nc"
    if not path.exists():
        return None
    da = xr.open_dataset(path)[name]
    # The grid repeats longitude 180 as -180; drop the duplicate column so it
    # is not counted twice in an area mean.
    lon = da["lon"].values
    if np.isclose(lon[-1] - lon[0], 360):
        da = da.isel(lon=slice(0, -1))
    return da.transpose("time", ..., "lat", "lon").load()


def area_weights(lat):
    w = np.cos(np.deg2rad(np.asarray(lat, dtype=np.float64)))
    return w / w.sum()


def weighted_rms(a, w):
    """RMS over (lat, lon) of (..., lat, lon), ignoring NaNs; returns (...)."""
    ok = np.isfinite(a)
    ww = np.broadcast_to(w[:, None], a.shape[-2:]) * ok
    return np.sqrt(np.nansum(np.where(ok, a, 0) ** 2 * ww, axis=(-2, -1)) / ww.sum(axis=(-2, -1)))


def weighted_mean(a, w):
    ok = np.isfinite(a)
    ww = np.broadcast_to(w[:, None], a.shape[-2:]) * ok
    return np.nansum(np.where(ok, a, 0) * ww, axis=(-2, -1)) / ww.sum(axis=(-2, -1))


def to_pressure(x, p, targets_pa):
    """Interpolate (time, z, lat, lon) to pressure levels in log pressure."""
    x = np.moveaxis(x, 1, -1)
    p = np.moveaxis(p, 1, -1)
    assert np.all(np.diff(p, axis=-1) < 0), "pressure must fall with height"
    out = []
    nz = p.shape[-1]
    for pt in targets_pa:
        k = (p > pt).sum(axis=-1)
        valid = (k >= 1) & (k <= nz - 1)
        kk = np.clip(k, 1, nz - 1)
        p0 = np.take_along_axis(p, (kk - 1)[..., None], -1)[..., 0]
        p1 = np.take_along_axis(p, kk[..., None], -1)[..., 0]
        x0 = np.take_along_axis(x, (kk - 1)[..., None], -1)[..., 0]
        x1 = np.take_along_axis(x, kk[..., None], -1)[..., 0]
        f = (np.log(pt) - np.log(p0)) / (np.log(p1) - np.log(p0))
        out.append(np.where(valid, x0 + f * (x1 - x0), np.nan))
    return np.stack(out, axis=1)


def model_fields(directory):
    """Daily-mean fields as {name: (day, lat, lon)} on ERA5's conventions."""
    fields = {}
    p = open_var(directory, "pfull")
    if p is None:
        return fields, None
    lat, lon = p["lat"].values, p["lon"].values
    for name in UPPER:
        da = open_var(directory, name)
        on_p = to_pressure(da.values.astype(np.float64), p.values.astype(np.float64),
                           [lev * 100.0 for lev in LEVELS])
        for i, lev in enumerate(LEVELS):
            fields[f"{name}{lev}"] = on_p[:, i] * (1000 if name == "hus" else 1)
    for name in SURFACE:
        da = open_var(directory, name)
        a = da.values.astype(np.float64)
        if name == "pr":
            # ClimaAtmos reports the precipitation flux as negative downward.
            assert np.nanmean(a) < 0, "pr is no longer negative; check its sign convention"
            a = -a * 86400
        if name == "clt":
            assert da.attrs.get("units") == "%", da.attrs.get("units")
        fields[name] = a
    return fields, (lat, lon)


def era5_daily(path, lat, lon, n_days):
    """ERA5 daily means on the model grid, as {name: (day, lat, lon)}."""
    ds = xr.open_dataset(path).sortby("latitude")
    # Pad longitude so the model's columns west of 0 interpolate across 360.
    ds = xr.concat([ds, ds.isel(longitude=[0]).assign_coords(longitude=[360.0])], "longitude")
    ds = ds.interp(latitude=lat, longitude=np.mod(lon, 360), method="linear")
    t0 = ds["time"].values[0]
    out = {}

    def daily(da, accumulated=False):
        days = []
        for d in range(n_days):
            start = t0 + np.timedelta64(24 * d, "h")
            sel = da.sel(time=slice(start, start + np.timedelta64(24, "h"))).values
            assert sel.shape[0] == 5, f"day {d}: {sel.shape[0]} 6-hourly times"
            if accumulated:
                # Each value is the accumulation over the 6 h ending at its time.
                days.append(sel[1:].sum(axis=0))
            else:
                # Trapezoid over the day, both ends at half weight.
                days.append((0.5 * sel[0] + sel[1:4].sum(axis=0) + 0.5 * sel[4]) / 4)
        return np.stack(days)

    for name, src in UPPER.items():
        for lev in LEVELS:
            a = daily(ds[src].sel(level=lev))
            out[f"{name}{lev}"] = a / G if name == "zg" else a * 1000 if name == "hus" else a
    out["tas"] = daily(ds["2m_temperature"])
    # Meters of water per day are 1000 mm per day.
    out["pr"] = daily(ds["total_precipitation_6hr"], accumulated=True) * 1000
    out["prw"] = daily(ds["total_column_water_vapour"])
    out["clt"] = daily(ds["total_cloud_cover"]) * 100
    # ERA5's turbulent fluxes are positive downward; the model's are upward.
    out["hfls"] = -daily(ds["mean_surface_latent_heat_flux"])
    out["hfss"] = -daily(ds["mean_surface_sensible_heat_flux"])
    persistence = {}
    for name, src in UPPER.items():
        for lev in LEVELS:
            a = ds[src].sel(level=lev).isel(time=0).values
            persistence[f"{name}{lev}"] = a / G if name == "zg" else a * 1000 if name == "hus" else a
    persistence["tas"] = ds["2m_temperature"].isel(time=0).values
    persistence["prw"] = ds["total_column_water_vapour"].isel(time=0).values
    return out, persistence


def stability(directory):
    out = {"non_finite": 0, "negative_fraction": {}, "minimum": {}}
    for path in sorted((directory / "clima_atmos").glob("*_1d_average.nc")):
        name = path.name.removesuffix("_1d_average.nc")
        a = xr.open_dataset(path)[name].values
        out["non_finite"] += int((~np.isfinite(a)).sum())
        if name in NON_NEGATIVE:
            finite = a[np.isfinite(a)]
            out["negative_fraction"][name] = float((finite < 0).mean())
            out["minimum"][name] = float(finite.min())
    ta = open_var(directory, "ta").values
    wa = open_var(directory, "wa").values
    out["ta_range_k"] = [float(np.nanmin(ta)), float(np.nanmax(ta))]
    out["max_abs_wa_m_s"] = float(np.nanmax(np.abs(wa)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=SCHEDULER_LOG")
    ap.add_argument("--pair", action="append", default=[], help="LABEL=A,B: distance of A from B")
    ap.add_argument("--reference", required=True, help="run whose spread scales the distances")
    ap.add_argument("--era5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig-dir", required=True)
    args = ap.parse_args()
    fig_dir = pathlib.Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs, fields, grid = {}, {}, None
    for spec in args.run:
        name, log = spec.split("=", 1)
        directory, rec = read_log(log)
        rec["log"] = log
        if directory is not None:
            f, g = model_fields(directory)
            rec["dir"] = str(directory)
            rec["days"] = int(next(iter(f.values())).shape[0]) if f else 0
            rec["stability"] = stability(directory) if f else None
            if f:
                fields[name] = f
                grid = grid or g
        else:
            rec["days"] = 0
        rec["completed"] = rec["days"] == 4 and rec["exit_status"] in (None, 0)
        runs[name] = rec
    assert args.reference in fields, f"reference run {args.reference} has no output"
    lat, lon = grid
    w = area_weights(lat)
    n_days = fields[args.reference]["ta850"].shape[0]

    era5, persistence = era5_daily(args.era5, lat, lon, n_days)
    out = {"units": UNITS, "levels_hpa": LEVELS, "runs": runs, "era5": {}, "persistence": {}, "pairs": {}}
    out["era5_source"] = dict(xr.open_dataset(args.era5).attrs)
    for name, f in fields.items():
        scores = {}
        for key, truth in era5.items():
            nd = f[key].shape[0]
            err = f[key] - truth[:nd]
            scores[key] = {
                "rmse": [sig(x) for x in weighted_rms(err, w)],
                "bias": [sig(x) for x in weighted_mean(err, w)],
            }
        out["era5"][name] = scores
    for key, init in persistence.items():
        err = init[None] - era5[key]
        out["persistence"][key] = {"rmse": [sig(x) for x in weighted_rms(err, w)]}

    ref = fields[args.reference]
    for spec in args.pair:
        label, ab = spec.split("=", 1)
        a, b = ab.split(",")
        if a not in fields or b not in fields:
            out["pairs"][label] = {"a": a, "b": b, "available": False}
            continue
        nd = min(fields[a]["ta850"].shape[0], fields[b]["ta850"].shape[0])
        rec = {"a": a, "b": b, "available": True, "fields": {}}
        for key in era5:
            d = fields[a][key][:nd] - fields[b][key][:nd]
            std = np.sqrt(weighted_mean((ref[key][:nd] - weighted_mean(ref[key][:nd], w)[:, None, None]) ** 2, w))
            rec["fields"][key] = {
                "rms": [sig(x) for x in weighted_rms(d, w)],
                "rms_over_std": [sig(x) for x in weighted_rms(d, w) / std],
            }
        # One number per day: the median over fields of the scaled distance.
        scaled = np.array([v["rms_over_std"] for v in rec["fields"].values()])
        rec["median_rms_over_std"] = [sig(x) for x in np.median(scaled, axis=0)]
        out["pairs"][label] = rec

    days = np.arange(1, n_days + 1)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, key in zip(axes.flat, HEADLINE):
        for name in fields:
            r = out["era5"][name][key]["rmse"]
            ax.plot(days[: len(r)], r, marker="o", label=name)
        if key in out["persistence"]:
            ax.plot(days, out["persistence"][key]["rmse"], "k--", label="persistence")
        ax.set_title(f"{key} RMSE against ERA5 ({units(key)})")
        ax.set_xlabel("day")
        ax.set_xticks(days)
    axes.flat[0].legend(fontsize=7)
    fig.savefig(fig_dir / "era5-rmse.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for label, rec in out["pairs"].items():
        if rec["available"]:
            ax.semilogy(days[: len(rec["median_rms_over_std"])], rec["median_rms_over_std"],
                        marker="o", label=label)
    ax.set_xlabel("day")
    ax.set_xticks(days)
    ax.set_ylabel("median over fields of RMS difference / spatial std")
    ax.legend(fontsize=7)
    fig.savefig(fig_dir / "pair-distances.png", dpi=110)
    plt.close(fig)

    pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}: {len(fields)} runs scored, {len(out['pairs'])} pairs")


if __name__ == "__main__":
    main()
