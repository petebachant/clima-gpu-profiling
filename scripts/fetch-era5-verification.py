"""Fetch the ERA5 fields that the AMIP benchmark window can be verified against.

The benchmark starts from the ERA5 analysis at 2010-01-01 00Z and runs four
days, so ERA5 over the same days is a truth case for its daily means. The
source is WeatherBench2's public copy of ERA5 on Google Cloud, conservatively
regridded to 1.5 degrees, which is close to the 1.875 degree grid that the
diagnostics are written on. It is read anonymously over HTTPS.

The digest of the dataset's consolidated metadata is recorded with the fields,
so a change to the bucket shows up as a different file rather than silently.
"""

import argparse
import hashlib
import urllib.request

import numpy as np
import xarray as xr

DATASET = (
    "https://storage.googleapis.com/weatherbench2/datasets/era5/"
    "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
)
LEVEL_FIELDS = [
    "temperature",
    "specific_humidity",
    "u_component_of_wind",
    "v_component_of_wind",
    "geopotential",
]
SURFACE_FIELDS = [
    "2m_temperature",
    "mean_sea_level_pressure",
    "surface_pressure",
    "total_precipitation_6hr",
    "total_column_water_vapour",
    "total_cloud_cover",
    # The radiative fluxes of this dataset are NaN throughout 2010.
    "mean_surface_latent_heat_flux",
    "mean_surface_sensible_heat_flux",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--start", default="2010-01-01T00")
    # The 6-hourly precipitation is accumulated up to each time, so the last
    # day of the run needs the time that closes it.
    ap.add_argument("--end", default="2010-01-05T00")
    ap.add_argument("--levels", type=int, nargs="+", default=[1000, 850, 700, 500, 250])
    ap.add_argument("--out", default="data/era5/era5-wb2-1p5deg-20100101-20100105.nc")
    args = ap.parse_args()

    with urllib.request.urlopen(args.dataset + "/.zmetadata", timeout=120) as r:
        metadata_digest = hashlib.sha256(r.read()).hexdigest()

    ds = xr.open_zarr(args.dataset, consolidated=True, chunks=None)
    window = ds[LEVEL_FIELDS + SURFACE_FIELDS].sel(
        time=slice(args.start, args.end), level=args.levels
    )
    expected = np.arange(
        np.datetime64(args.start), np.datetime64(args.end) + np.timedelta64(6, "h"),
        np.timedelta64(6, "h"),
    )
    assert np.array_equal(window.time.values.astype("datetime64[h]"), expected), (
        f"times {window.time.values} are not every 6 h from {args.start} to {args.end}"
    )
    assert list(window.level.values) == args.levels, window.level.values
    window = window.load().transpose("time", "level", "latitude", "longitude")
    for name, da in window.data_vars.items():
        assert np.isfinite(da.values).all(), f"{name} has non-finite values"

    window.attrs = {
        "source": args.dataset,
        "source_metadata_sha256": metadata_digest,
        "description": "ERA5 from WeatherBench2, 6-hourly, conservatively regridded to 1.5 deg",
    }
    encoding = {v: {"zlib": True, "complevel": 4} for v in window.data_vars}
    window.to_netcdf(args.out, encoding=encoding)
    print(f"wrote {args.out}: {window.sizes['time']} times, {len(window.data_vars)} fields, "
          f"metadata {metadata_digest[:16]}")


if __name__ == "__main__":
    main()
