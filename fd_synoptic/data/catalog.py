"""Resolve data files from the layout in config ``data_layout``.

Code never builds a data path by hand: it asks the catalog for (product, var, years).
The data root comes from ``FD_DATA_ROOT`` or ``paths.data_root`` (see config.py).

>>> paths = files("era5_pl_daily", "z", years=[2012], months=[6, 7])
>>> da = open_variable("era5_sl_hourly", "t2m", years=[2012], months=[6, 7])
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import xarray as xr

from fd_synoptic.config import get_config
from fd_synoptic.data import forecast_layout
from fd_synoptic.data.io import normalize


def data_root(cfg=None) -> Path:
    cfg = cfg or get_config()
    return Path(cfg.paths.data_root)


def _layout(product: str, cfg) -> dict:
    try:
        return cfg.data_layout[product]
    except KeyError as err:
        raise KeyError(f"unknown product {product!r}; known: {sorted(cfg.data_layout)}") from err


def path_for(product: str, var: str | None = None, year: int | None = None,
             month: int | None = None, cfg=None) -> Path:
    """Path of one file (whether or not it exists)."""
    cfg = cfg or get_config()
    lay = _layout(product, cfg)
    fields = {"var": var or "", "yyyy": f"{year:04d}" if year is not None else "",
              "mm": f"{month:02d}" if month is not None else ""}
    period = lay.get("file_period", "none")
    if period in ("year", "month") and year is None:
        raise ValueError(f"{product} files are per {period}: give year")
    if period == "month" and month is None:
        raise ValueError(f"{product} files are per month: give month")
    return data_root(cfg) / lay["template"].format(**fields)


def files(product: str, var: str | None = None, years: Iterable[int] | None = None,
          months: Iterable[int] | None = None, must_exist: bool = True, cfg=None) -> list[Path]:
    """All file paths for a variable over the given years (and months for monthly files)."""
    cfg = cfg or get_config()
    period = _layout(product, cfg).get("file_period", "none")
    if period == "none":
        out = [path_for(product, var, cfg=cfg)]
    else:
        if years is None:
            raise ValueError("give years")
        months = list(months) if months is not None else list(range(1, 13))
        if period == "year":
            out = [path_for(product, var, y, cfg=cfg) for y in years]
        else:
            out = [path_for(product, var, y, m, cfg=cfg) for y in years for m in months]
    if must_exist:
        missing = [p for p in out if not p.exists()]
        if missing:
            shown = "\n  ".join(str(p) for p in missing[:5])
            more = f"\n  ... and {len(missing) - 5} more" if len(missing) > 5 else ""
            raise FileNotFoundError(f"{len(missing)} missing file(s):\n  {shown}{more}")
    return out


def available(product: str, var: str, cfg=None) -> list[Path]:
    """Files for ``var`` that exist on this machine (any year/month)."""
    cfg = cfg or get_config()
    tmpl = _layout(product, cfg)["template"].format(var=var, yyyy="*", mm="*")
    tmpl = tmpl.replace("**", "*")
    return sorted(data_root(cfg).glob(tmpl))


def open_variable(product: str, var: str, years: Iterable[int] | None = None,
                  months: Iterable[int] | None = None, chunks: dict | None = None,
                  cfg=None) -> xr.DataArray:
    """Open one variable lazily as a normalized DataArray.

    For yearly files, ``months`` subsets after opening; for monthly files it limits which
    files are read. With monthly files and ``months=None``, whichever months exist for the
    given years are used (so a partial year works); naming months explicitly requires all
    of them.
    """
    cfg = cfg or get_config()
    period = _layout(product, cfg).get("file_period", "none")
    if period == "month" and months is None:
        paths = [p for p in files(product, var, years, must_exist=False, cfg=cfg) if p.exists()]
        if not paths:
            raise FileNotFoundError(f"no {product} files for {var!r} in years {list(years)} "
                                    f"under {data_root(cfg)}")
    else:
        file_months = months if period == "month" else None
        paths = files(product, var, years, file_months, cfg=cfg)
    da = open_files(paths, var, chunks=chunks, cfg=cfg)
    if months is not None and period == "year":
        da = da.sel(time=da.time.dt.month.isin(list(months)))
    return da


def _pick(ds: xr.Dataset, var: str, path) -> xr.DataArray:
    """The data variable for ``var``: by name, case-insensitively, or the only gridded one."""
    if var in ds:
        return ds[var]
    lower = {str(k).lower(): k for k in ds.data_vars}
    if var.lower() in lower:
        return ds[lower[var.lower()]].rename(var)
    gridded = [k for k, v in ds.data_vars.items() if "lat" in v.dims and "lon" in v.dims]
    if len(gridded) != 1:
        raise KeyError(f"{var!r} not in {path}; variables present: {list(ds.data_vars)}")
    return ds[gridded[0]].rename(var)


def open_files(paths: Iterable[Path], var: str, chunks: dict | None = None,
               cfg=None) -> xr.DataArray:
    """Open files of one variable, each normalized on its own, and join them along time.

    Each file may be in the usual layout or in forecast layout (NCAR RDA, see
    ``forecast_layout``); the latter is flattened to hourly valid time per file. Times that
    appear in two files (e.g. a month's last hour repeated as the next month's first) are kept
    once, and the result is sorted by time.
    """
    cfg = cfg or get_config()
    parts = []
    for p in paths:
        ds = normalize(xr.open_dataset(p, chunks=chunks or {}), cfg)
        if forecast_layout.is_forecast_layout(ds):
            ds = forecast_layout.flatten(ds, var, cfg)
        parts.append(_pick(ds, var, p))
    if not parts:
        raise FileNotFoundError(f"no files given for {var!r}")
    if len(parts) == 1 or "time" not in parts[0].dims:
        da = parts[0]
    else:
        da = xr.concat(parts, dim="time", coords="minimal",
                       compat="override", join="override", combine_attrs="drop_conflicts")
    if "time" in da.dims:
        da = da.drop_duplicates("time", keep="first").sortby("time")
    return da
