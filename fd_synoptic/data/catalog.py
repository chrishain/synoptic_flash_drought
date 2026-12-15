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
    ds = xr.open_mfdataset([str(p) for p in paths], combine="by_coords", chunks=chunks or {},
                           data_vars="minimal", coords="minimal", compat="override")
    ds = normalize(ds, cfg)
    if var not in ds:
        names = [v for v in ds.data_vars]
        if len(names) != 1:
            raise KeyError(f"{var!r} not in files; variables present: {names}")
        ds = ds.rename({names[0]: var})
    da = ds[var]
    if months is not None and period == "year":
        da = da.sel(time=da.time.dt.month.isin(list(months)))
    return da
