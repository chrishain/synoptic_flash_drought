"""Hourly ERA5 single levels -> daily files (``era5_sl_daily``).

Instantaneous fields: mean of 00..23 UTC.
Accumulated fields (config ``accumulated_variables``): ERA5 stamps each hourly
accumulation at the end of its hour, so day D is 01 UTC of D through 00 UTC of D+1.
Dec 31 therefore needs the first hour of the next year's January file; without it Dec 31
is NaN. Likewise the last day of any month whose following month is missing is NaN
(e.g. 30 June when only the June file exists). Partial years are fine: the yearly output
file holds whichever months exist.

Accumulated daily values are stored as the **mean per-hour accumulation** (daily total /
24, same units as the hourly field). That matches the CDS daily-statistics convention, so
``units.hourly_accum_to_flux`` and ``units.hourly_accum_to_mm_per_day`` work on both.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from fd_synoptic.config import get_config
from fd_synoptic.data import catalog
from fd_synoptic.data.io import normalize


def _open(paths: list[Path], var: str, cfg) -> xr.DataArray:
    ds = xr.open_mfdataset([str(p) for p in paths], combine="by_coords",
                           data_vars="minimal", coords="minimal", compat="override")
    ds = normalize(ds, cfg)
    if var not in ds and len(ds.data_vars) == 1:
        ds = ds.rename({next(iter(ds.data_vars)): var})
    return ds[var]


def hourly_to_daily(da: xr.DataArray, accumulated: bool) -> xr.DataArray:
    """Daily values from hourly ERA5 single-level data (see module docstring)."""
    if accumulated:
        shifted = da.assign_coords(time=da.time.values - np.timedelta64(1, "h"))
        out = shifted.resample(time="1D").sum(min_count=24) / 24.0
        how = "mean per-hour accumulation over 01 UTC..00 UTC(+1)"
    else:
        out = da.resample(time="1D").mean()
        counts = da.resample(time="1D").count()
        out = out.where(counts == 24)
        how = "mean of 00..23 UTC"
    out.attrs.update(da.attrs, daily_aggregation=how)
    return out


def surface_to_daily(var: str, year: int, overwrite: bool = False, cfg=None) -> Path:
    """Write the daily file for one variable-year; returns its path."""
    cfg = cfg or get_config()
    out_path = catalog.path_for("era5_sl_daily", var, year, cfg=cfg)
    if out_path.exists() and not overwrite:
        return out_path
    accumulated = var in cfg.accumulated_variables
    paths = [p for p in catalog.files("era5_sl_hourly", var, [year], must_exist=False, cfg=cfg)
             if p.exists()]
    if not paths:
        raise FileNotFoundError(f"no hourly {var} files for {year} under {catalog.data_root(cfg)}")
    if accumulated:
        nxt = catalog.path_for("era5_sl_hourly", var, year + 1, 1, cfg=cfg)
        if nxt.exists():
            paths.append(nxt)
    da = _open(paths, var, cfg)
    if accumulated:
        da = da.sel(time=slice(f"{year}-01-01T01:00", f"{year + 1}-01-01T00:00"))
    first_day = da.time.values[0].astype("datetime64[D]")
    daily = hourly_to_daily(da, accumulated).sel(time=str(year))
    daily = daily.sel(time=slice(first_day, None))   # drop the stub day before the first file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".nc.tmp")
    daily.to_dataset(name=var).to_netcdf(
        tmp, encoding={var: {"dtype": "float32", "zlib": True, "complevel": 4}})
    tmp.replace(out_path)
    return out_path


def pl_vorticity_divergence(year: int, levels=None, overwrite: bool = False,
                            method: str | None = None, cfg=None) -> list[Path]:
    """Compute vo and d from daily u, v and write ``era5_pl_daily_derived`` files.

    Reads whichever monthly u/v files exist for ``year``; the output is one yearly file.

    The inputs are 00 UTC snapshots, so vo and d are 00 UTC snapshots too (same time stamps).
    ``method`` defaults to config ``derived.kinematics_method`` (auto: spectral on global grids).
    """
    from fd_synoptic.derived.kinematics import vorticity_divergence

    cfg = cfg or get_config()
    levels = list(cfg.levels.vort_div if levels is None else levels)
    outs = {v: catalog.path_for("era5_pl_daily_derived", v, year, cfg=cfg) for v in ("vo", "d")}
    if all(p.exists() for p in outs.values()) and not overwrite:
        return list(outs.values())
    u = catalog.open_variable("era5_pl_daily", "u", [year], cfg=cfg).sel(level=levels)
    v = catalog.open_variable("era5_pl_daily", "v", [year], cfg=cfg).sel(level=levels)
    ds = vorticity_divergence(u, v, method=method)
    fields = {"vo": ds["vo"], "d": ds["d"]}
    for name, da in fields.items():
        out_path = outs[name]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".nc.tmp")
        da.to_dataset(name=name).to_netcdf(
            tmp, encoding={name: {"dtype": "float32", "zlib": True, "complevel": 4}})
        tmp.replace(out_path)
    return list(outs.values())


def surface_to_daily_all(variables, years, overwrite: bool = False, cfg=None) -> list[Path]:
    """Loop over variables x years."""
    return [surface_to_daily(v, y, overwrite, cfg) for v in variables for y in years]
