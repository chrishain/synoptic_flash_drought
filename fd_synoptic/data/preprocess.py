"""Hourly ERA5 single levels -> daily files (``era5_sl_daily``).

Instantaneous fields: mean of 00..23 UTC.
Accumulated fields (config ``accumulated_variables``): each hourly accumulation is stamped
at the end of its hour, so day D is 01 UTC of D through 00 UTC of D+1.

Monthly files need not start at 00 UTC on the 1st. NCAR RDA forecast files run 06 UTC to
06 UTC and are flattened to hourly valid time on reading (``forecast_layout``). To build a
year, the previous December and next January files are read too if they exist, and **only
complete days (all 24 hours present) are written**. A day missing hours at the ends of the
available data is left out rather than written as NaN: with only the June file, CDS-style
data give 1-29 June for accumulations (30 June needs 1 July 00 UTC), and RDA-style data give
2-30 June (1 June needs 01-06 UTC from the May file).

Accumulated daily values are stored as the **mean per-hour accumulation** (daily total /
24, same units as the hourly field). That matches the CDS daily-statistics convention, so
``units.hourly_accum_to_flux`` and ``units.hourly_accum_to_mm_per_day`` work on both.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fd_synoptic.config import get_config
from fd_synoptic.data import catalog


def _day_labels(time: np.ndarray, accumulated: bool) -> pd.DatetimeIndex:
    t = pd.DatetimeIndex(time)
    if accumulated:
        t = t - pd.Timedelta("1h")
    return t.floor("D")


def hourly_to_daily(da: xr.DataArray, accumulated: bool) -> xr.DataArray:
    """Daily values from hourly data; only days with all 24 hourly time stamps are kept.

    A missing value at a grid point within a complete day gives NaN at that point.
    """
    t = pd.DatetimeIndex(da.time.values)
    if not (t == t.floor("h")).all():
        raise ValueError("hourly data must be stamped on the hour")
    days = _day_labels(da.time.values, accumulated)
    counts = pd.Series(1, index=days).groupby(level=0).size()
    complete = counts.index[counts == 24]
    if accumulated:
        shifted = da.assign_coords(time=da.time.values - np.timedelta64(1, "h"))
        out = shifted.resample(time="1D").sum(skipna=False) / 24.0
        how = "mean per-hour accumulation over 01 UTC..00 UTC(+1)"
    else:
        out = da.resample(time="1D").mean(skipna=False)
        how = "mean of 00..23 UTC"
    out = out.sel(time=out.time.isin(complete.values))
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
    before = catalog.path_for("era5_sl_hourly", var, year - 1, 12, cfg=cfg)
    after = catalog.path_for("era5_sl_hourly", var, year + 1, 1, cfg=cfg)
    paths = ([before] if before.exists() else []) + paths + ([after] if after.exists() else [])
    da = catalog.open_files(paths, var, cfg=cfg)
    da = da.sel(time=slice(f"{year}-01-01T00:00", f"{year + 1}-01-01T00:00"))
    daily = hourly_to_daily(da, accumulated).sel(time=str(year))
    if daily.sizes["time"] == 0:
        raise ValueError(f"no complete days of {var} in {year}")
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
