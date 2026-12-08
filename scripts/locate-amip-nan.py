"""Locate where an AMIP run first goes to NaN, from per-step instantaneous snapshots.

Reads the `*_2m_inst.nc` diagnostics of an unchecked run that was stopped just
past its first NaN, and of a NaN-checked run of the same config, and writes
when and where the NaN starts, how fast it spreads, whether the two runs agree
before it, and how the failing columns compared with their neighbors on the
steps before they failed.
"""

import argparse
import json
import pathlib

import numpy as np
import xarray as xr

# Cells within this many degrees of the failing cells' bounding box are their
# neighbors.
NEIGHBOR_DEG = 10.0
# Steps before the first NaN whose state is compared with the neighbors'.
PRIOR_STEPS = 5


def snapshot_dir(job_id):
    # output_active is a link to the newest numbered directory.
    dirs = sorted(pathlib.Path("output", job_id).glob("output_[0-9]*"))
    assert dirs, f"no output for {job_id}"
    return dirs[-1] / "clima_atmos"


def field(d, name):
    da = xr.open_dataset(d / f"{name}_2m_inst.nc")[name]
    if "z_reference" in da.dims:
        return da.transpose("time", "z_reference", "lat", "lon")
    return da.transpose("time", "lat", "lon")


def column_max(da):
    return da.max("z_reference") if "z_reference" in da.dims else da


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unchecked", required=True, help="job id of the unchecked run")
    parser.add_argument("--checked", required=True, help="job id of the NaN-checked run")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    d = snapshot_dir(args.unchecked)
    ta = field(d, "ta")
    times = ta.time.values
    dt_s = float((times[1] - times[0]) / np.timedelta64(1, "s"))

    nan_cells = ta.isnull().any("z_reference").values  # (time, lat, lon)
    counts = nan_cells.sum(axis=(1, 2))
    assert counts.any(), "the run never went to NaN"
    first = int(np.argmax(counts > 0))
    assert first >= PRIOR_STEPS, first
    failing = nan_cells[first]

    lat2, lon2 = np.meshgrid(ta.lat.values, ta.lon.values, indexing="ij")
    f_lat, f_lon = lat2[failing], lon2[failing]

    levels_nan = ta.isel(time=first).isnull().sum("z_reference").values[failing]
    surface = {}
    for name in ("pr", "hfls", "hfss", "ts"):
        values = field(d, name).isel(time=first).values[failing]
        surface[name] = {"nan_fraction": float(np.isnan(values).mean())}

    box = (
        (lat2 >= f_lat.min() - NEIGHBOR_DEG)
        & (lat2 <= f_lat.max() + NEIGHBOR_DEG)
        & (lon2 >= f_lon.min() - NEIGHBOR_DEG)
        & (lon2 <= f_lon.max() + NEIGHBOR_DEG)
    )
    neighbors = box & ~failing & ~nan_cells[first - 1]

    # Precipitation in mm/h, positive downward (pr is written as an upward
    # flux); the rest in their own units, columns reduced to their maximum.
    specs = {
        "hfls": ("hfls", 1.0),
        "ts": ("ts", 1.0),
        "precip_mm_h": ("pr", -3600.0),
        "arup_column_max": ("arup", 1.0),
        "tke_column_max": ("tke", 1.0),
    }
    window = slice(first - PRIOR_STEPS, first)
    prior = {}
    for key, (name, scale) in specs.items():
        values = scale * column_max(field(d, name).isel(time=window)).values
        f_vals = values[:, failing]
        n_vals = values[:, neighbors]
        assert np.isfinite(f_vals).all() and np.isfinite(n_vals).all(), key
        last = values[-1]
        prior[key] = {
            "failing_min": float(f_vals.min()),
            "failing_max": float(f_vals.max()),
            "neighbor_min": float(n_vals.min()),
            "neighbor_max": float(n_vals.max()),
            "inside_neighbor_range": bool(
                f_vals.min() >= n_vals.min() and f_vals.max() <= n_vals.max()
            ),
            # Share of all cells on the globe whose value on the last finite
            # step exceeds the largest among the failing cells.
            "global_pct_above_failing_max": float(
                100 * (last > f_vals[-1].max()).mean()
            ),
        }

    # The checked run stops at its first NaN, so compare what it wrote before.
    c = snapshot_dir(args.checked)
    identical = {}
    for name in ("ta", "hus", "wa", "tke"):
        a = field(d, name).isel(time=slice(0, first)).values
        b = field(c, name)
        assert b.sizes["time"] >= first, (name, b.sizes["time"])
        b = b.isel(time=slice(0, first)).values
        identical[name] = bool(np.array_equal(a, b, equal_nan=True))

    out = {
        "unchecked_dir": str(d.parent),
        "checked_dir": str(c.parent),
        "dt_s": dt_s,
        "first_nan_step": first,
        "first_nan_time_s": float((times[first] - times[0]) / np.timedelta64(1, "s")),
        "first_nan_time": str(np.datetime_as_string(times[first], unit="m")),
        "steps_written": int(len(times)),
        "nan_cells_by_step": {str(i): int(counts[i]) for i in range(first, len(times))},
        "nan_cells_before_first": int(counts[:first].sum()),
        "total_cells": int(failing.size),
        "failing": {
            "n_cells": int(failing.sum()),
            "lat_min": float(f_lat.min()),
            "lat_max": float(f_lat.max()),
            "lon_min": float(f_lon.min()),
            "lon_max": float(f_lon.max()),
            "levels": int(ta.sizes["z_reference"]),
            "levels_nan_min": int(levels_nan.min()),
            "surface": surface,
        },
        "neighbors": {"deg": NEIGHBOR_DEG, "n_cells": int(neighbors.sum())},
        "prior_steps": PRIOR_STEPS,
        "prior": prior,
        "checked_identical_before_nan": identical,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
