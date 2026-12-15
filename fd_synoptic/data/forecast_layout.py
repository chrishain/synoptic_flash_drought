"""Files in forecast layout (NCAR RDA ds633.0 ``e5.oper.fc.sfc.*``) -> one hourly time axis.

RDA serves ERA5 forecast fields (accumulations, mean rates) as short forecasts:
dims ``forecast_initial_time`` (06 and 18 UTC) x ``forecast_hour`` (1..12), so a monthly
file runs from 06 UTC on the 1st to 06 UTC on the 1st of the next month. The value at
(init, h) is valid at ``init + h``.

Accumulations in that layout are either

* ``hourly``     - each value is the accumulation over the hour ending at ``init + h``
  (same meaning as the CDS hourly product), or
* ``since_init`` - each value is the running total from ``init`` to ``init + h``
  (the MARS convention); hourly amounts are then x(h) - x(h-1), with x(1) as the first.

Which one a file uses is set in config ``forecast_layout.accumulation`` (per variable
or globally) or, with ``auto``, detected from the data: in hourly form the last hour of one
forecast and the first hour of the next are adjacent one-hour amounts (ratio ~1); as running
totals the first is a 12-hour total (ratio ~12). Detection reads only a few forecasts on a
thinned grid.

Files not in this layout pass through unchanged, so variables from different sources
(and different conventions) can be mixed freely.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from fd_synoptic.config import get_config

INIT, LEAD = "forecast_initial_time", "forecast_hour"


def is_forecast_layout(obj: xr.Dataset | xr.DataArray) -> bool:
    return INIT in obj.dims and LEAD in obj.dims


def _leads(obj) -> np.ndarray:
    """Lead times as timedelta64[ns] (RDA stores integer hours; xarray may decode them)."""
    fh = obj[LEAD].values
    if np.issubdtype(fh.dtype, np.timedelta64):
        return fh.astype("timedelta64[ns]")
    return (np.asarray(fh).astype("int64") * np.timedelta64(1, "h")).astype("timedelta64[ns]")


def _check_leads(leads: np.ndarray) -> None:
    hour = np.timedelta64(1, "h")
    expected = np.arange(1, leads.size + 1) * hour
    if not np.array_equal(leads, expected):
        raise ValueError(f"{LEAD} must run 1, 2, ..., n hours; got {leads / hour}")


def accumulation_ratio(da: xr.DataArray, cfg=None) -> float:
    """sum|last hour of forecast k| / sum|first hour of forecast k+1| over a few forecasts."""
    cfg = cfg or get_config()
    fl = cfg.forecast_layout
    leads = _leads(da)
    init = da[INIT].values
    span = leads[-1]
    pairs = [k for k in range(init.size - 1) if init[k + 1] - init[k] == span]
    if not pairs:
        raise ValueError("cannot detect accumulation: no back-to-back forecasts in the file")
    pairs = pairs[: int(fl.detect_pairs)]
    spatial = [d for d in da.dims if d not in (INIT, LEAD)]
    thin = {d: slice(None, None, max(1, da.sizes[d] // int(fl.detect_points_per_dim)))
            for d in spatial}
    sub = da.isel(thin)
    last = abs(sub.isel({INIT: pairs, LEAD: -1})).sum().values
    first = abs(sub.isel({INIT: [k + 1 for k in pairs], LEAD: 0})).sum().values
    last, first = float(last), float(first)
    if first == 0.0:
        return np.inf if last > 0 else 1.0
    return last / first


def accumulation_mode(da: xr.DataArray, var: str | None = None, cfg=None) -> str:
    """``hourly`` or ``since_init`` for one variable, from config or detected."""
    cfg = cfg or get_config()
    fl = cfg.forecast_layout
    per_var = fl.get("per_variable") or {}
    for key in (var, da.name, str(da.name).lower() if da.name is not None else None):
        if key is not None and key in per_var:
            return _valid(per_var[key])
    mode = fl.accumulation
    if mode != "auto":
        return _valid(mode)
    r = accumulation_ratio(da, cfg)
    if r <= fl.detect_ratio_hourly_max:
        return "hourly"
    if r >= fl.detect_ratio_running_min:
        return "since_init"
    raise ValueError(
        f"cannot tell whether {var or da.name} holds hourly or since-init accumulations "
        f"(ratio {r:.2f}); set forecast_layout.per_variable.{var or da.name} in config")


def _valid(mode: str) -> str:
    if mode not in ("hourly", "since_init"):
        raise ValueError(f"forecast_layout accumulation must be hourly or since_init, not {mode!r}")
    return mode


def to_hourly(da: xr.DataArray, mode: str) -> xr.DataArray:
    """Flatten (init, lead) to ``time`` = init + lead, de-accumulating if ``since_init``."""
    leads = _leads(da)
    _check_leads(leads)
    da = da.transpose(INIT, LEAD, ...)
    if mode == "since_init":
        first = da.isel({LEAD: [0]})
        step = da.diff(LEAD, label="upper")
        da = xr.concat([first, step], dim=LEAD).transpose(INIT, LEAD, ...)
    valid = (da[INIT].values[:, None].astype("datetime64[ns]") + leads[None, :]).ravel()
    rest = da.dims[2:]
    data = da.data.reshape((-1,) + tuple(da.sizes[d] for d in rest))
    coords = {k: v for k, v in da.coords.items() if set(v.dims) <= set(rest)}
    coords["time"] = valid
    out = xr.DataArray(data, dims=("time",) + rest, coords=coords, name=da.name,
                       attrs=dict(da.attrs))
    out.attrs.update(source_layout="forecast (init x lead), flattened to valid time",
                     forecast_accumulation=mode)
    return out


def flatten(ds: xr.Dataset, var: str | None = None, cfg=None) -> xr.Dataset:
    """Convert every forecast-layout data variable of ``ds``; drop RDA bookkeeping vars."""
    cfg = cfg or get_config()
    out = {}
    for name, da in ds.data_vars.items():
        if INIT in da.dims and LEAD in da.dims:
            hint = var if len([v for v in ds.data_vars.values() if LEAD in v.dims]) == 1 else name
            out[name] = to_hourly(da, accumulation_mode(da, hint, cfg))
    if not out:
        raise ValueError("forecast-layout file has no variable with both forecast dims")
    return xr.Dataset(out, attrs=ds.attrs)
