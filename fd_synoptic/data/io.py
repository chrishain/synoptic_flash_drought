"""Reading ERA5 / ERA5-Land files and normalizing coordinates.

Every ERA5 file goes through :func:`normalize` so downstream code can rely on:

* dims named ``time``, ``level`` (hPa), ``lat``, ``lon``
* latitude ascending, longitude in the configured convention (default 0-360), sorted
* CDS bookkeeping coords (``number``, ``expver``) dropped

Handles both the legacy CDS netCDF layout (``time``, ``level``, ``latitude``) and the
current one (``valid_time``, ``pressure_level``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import xarray as xr

from fd_synoptic.config import get_config

_RENAMES = {
    "valid_time": "time",
    "pressure_level": "level",
    "isobaricInhPa": "level",
    "latitude": "lat",
    "longitude": "lon",
}
_DROP = ("number", "expver", "step", "surface", "heightAboveGround")


def convert_lon(obj: xr.Dataset | xr.DataArray, convention: str = "0_360"):
    """Convert longitudes to ``"0_360"`` or ``"-180_180"`` and sort."""
    lon = obj["lon"]
    if convention == "0_360":
        new = lon % 360
    elif convention == "-180_180":
        new = ((lon + 180) % 360) - 180
    else:
        raise ValueError(f"unknown lon convention {convention!r}")
    return obj.assign_coords(lon=new).sortby("lon")


def normalize(obj: xr.Dataset | xr.DataArray, cfg=None):
    """Rename dims/coords to the pipeline convention and sort lat/lon."""
    cfg = cfg or get_config()
    names = set(obj.dims) | set(obj.coords)
    obj = obj.rename({k: v for k, v in _RENAMES.items() if k in names and v not in names})
    obj = obj.drop_vars([v for v in _DROP if v in obj.coords], errors="ignore")
    if "lon" in obj.coords:
        obj = convert_lon(obj, cfg.grid.lon_convention)
    if "lat" in obj.coords:
        obj = obj.sortby("lat", ascending=bool(cfg.grid.lat_ascending))
    if "level" in obj.coords:
        obj["level"].attrs.setdefault("units", "hPa")
    return obj


def open_era5(
    paths: str | Path | Iterable[str | Path],
    variables: Iterable[str] | None = None,
    chunks: dict | None = None,
    cfg=None,
) -> xr.Dataset:
    """Open one or many ERA5 netCDF files lazily and normalize them."""
    cfg = cfg or get_config()
    if isinstance(paths, (str, Path)):
        paths = sorted(Path().glob(str(paths))) if any(c in str(paths) for c in "*?[") else [paths]
    paths = [str(p) for p in paths]
    if not paths:
        raise FileNotFoundError("no files matched")
    ds = xr.open_mfdataset(
        paths, combine="by_coords", chunks=chunks or {}, parallel=False,
        data_vars="minimal", coords="minimal", compat="override",
    )
    ds = normalize(ds, cfg)
    if variables is not None:
        ds = ds[list(variables)]
    return ds


def select_box(obj, box: dict):
    """Subset to ``{"lat": [s, n], "lon": [w, e]}``; lon boxes may wrap past 360/0."""
    if "lat" in box:
        s, n = box["lat"]
        lat = obj["lat"]
        obj = obj.sel(lat=slice(s, n) if lat[0] < lat[-1] else slice(n, s))
    if "lon" in box:
        w, e = (x % 360 for x in box["lon"]) if obj["lon"].max() > 180 else box["lon"]
        if (w, e) == (0, 0) or box["lon"][1] - box["lon"][0] >= 360:
            return obj
        if w <= e:
            obj = obj.sel(lon=slice(w, e))
        else:  # wraps across the seam
            obj = xr.concat([obj.sel(lon=slice(w, None)), obj.sel(lon=slice(None, e))], dim="lon")
    return obj
