"""Smoothed daily climatology, anomalies, detrending and running basic states.

The smoothed climatology is a least-squares fit of a mean plus the first N annual
harmonics to every value in the climatology period, using the fraction of the year as
phase. For a complete, gap-free record this matches fitting harmonics to the calendar-day
mean, but it handles leap years and sub-daily data without a 366-day lookup table and
stays linear (so it works lazily with dask).
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from fd_synoptic.config import get_config


def year_fraction(time: xr.DataArray) -> xr.DataArray:
    """Phase in [0, 1) through the calendar year, leap-year aware."""
    days_in_year = 365 + time.dt.is_leap_year.astype(int)
    hours = time.dt.hour + time.dt.minute / 60.0
    return (time.dt.dayofyear - 1 + hours / 24.0) / days_in_year


def harmonic_design(time: xr.DataArray, n_harmonics: int) -> xr.DataArray:
    """Design matrix (time, harmonic): [1, cos(2πkφ), sin(2πkφ), ...]."""
    phase = 2 * np.pi * year_fraction(time)
    cols = [xr.ones_like(phase, dtype=float)]
    labels = ["mean"]
    for k in range(1, n_harmonics + 1):
        cols += [np.cos(k * phase), np.sin(k * phase)]
        labels += [f"cos{k}", f"sin{k}"]
    return xr.concat(cols, dim="harmonic").assign_coords(harmonic=labels).transpose(
        time.dims[0], "harmonic")


def fit_harmonic_climatology(
    da: xr.DataArray,
    n_harmonics: int | None = None,
    period: tuple[str, str] | None = None,
    time_dim: str = "time",
) -> xr.DataArray:
    """Fit mean + N harmonics over ``period``; returns coefficients (harmonic, ...)."""
    cfg = get_config()
    n_harmonics = cfg.climatology.n_harmonics if n_harmonics is None else n_harmonics
    period = tuple(cfg.periods.climatology) if period is None else period
    sub = da.sel({time_dim: slice(*period)})
    if sub.sizes[time_dim] == 0:
        raise ValueError(f"no data in climatology period {period}")
    G = harmonic_design(sub[time_dim], n_harmonics)
    pinv = xr.DataArray(
        np.linalg.pinv(G.values), dims=("harmonic", time_dim),
        coords={"harmonic": G.harmonic, time_dim: sub[time_dim]},
    )
    coefs = xr.dot(pinv, sub, dim=time_dim)
    coefs.attrs.update(da.attrs, climatology_period=f"{period[0]}/{period[1]}",
                       n_harmonics=n_harmonics)
    return coefs


def evaluate_climatology(coefs: xr.DataArray, time: xr.DataArray) -> xr.DataArray:
    """Smoothed climatology at the given times."""
    n = (coefs.sizes["harmonic"] - 1) // 2
    G = harmonic_design(time, n)
    clim = xr.dot(G, coefs, dim="harmonic")
    clim.attrs.update(coefs.attrs)
    return clim


def linear_trend(
    da: xr.DataArray, time_dim: str = "time", ref_period: tuple[str, str] | None = None,
) -> xr.DataArray:
    """Linear trend anchored to be zero at the middle of ``ref_period``.

    Removing this changes only the slope, so anomalies stay centred on the climatology
    period instead of being re-centred on the full record.
    """
    ref_period = tuple(get_config().periods.climatology) if ref_period is None else ref_period
    t = da[time_dim]
    days = (t - t[0]).astype("timedelta64[s]").astype(float) / 86400.0
    slope = da.assign_coords(_days=(time_dim, days.values)).polyfit(
        "_days", deg=1, skipna=True).polyfit_coefficients.sel(degree=1, drop=True)
    t_ref = np.datetime64(ref_period[0]) + (
        np.datetime64(ref_period[1]) - np.datetime64(ref_period[0])) / 2
    ref_days = (t_ref - t.values[0]).astype("timedelta64[s]").astype(float) / 86400.0
    return slope * (days - ref_days)


def anomalies(
    da: xr.DataArray,
    coefs: xr.DataArray | None = None,
    detrend: bool | None = None,
    time_dim: str = "time",
    **fit_kwargs,
) -> xr.DataArray:
    """Anomaly from the smoothed climatology, optionally linearly detrended."""
    cfg = get_config()
    detrend = cfg.climatology.detrend if detrend is None else detrend
    if coefs is None:
        coefs = fit_harmonic_climatology(da, time_dim=time_dim, **fit_kwargs)
    anom = da - evaluate_climatology(coefs, da[time_dim])
    if detrend:
        anom = anom - linear_trend(anom, time_dim=time_dim,
                                   ref_period=fit_kwargs.get("period"))
    anom.attrs.update(da.attrs, anomaly="smoothed harmonic climatology removed",
                      detrended=int(bool(detrend)))
    return anom


def noleap_dayofyear(time: xr.DataArray) -> xr.DataArray:
    """Day of year on a 365-day calendar; Feb 29 maps to Feb 28 (day 59)."""
    doy = time.dt.dayofyear
    shift = (time.dt.is_leap_year & (doy >= 60)).astype(int)
    return (doy - shift).rename("dayofyear")


def running_daily_climatology(
    da: xr.DataArray,
    window: int | None = None,
    period: tuple[str, str] | None = None,
    time_dim: str = "time",
) -> xr.DataArray:
    """Calendar-day mean smoothed by a centred, circular running mean (dayofyear 1-365).

    Used as the slowly varying basic state (e.g. 31-day for Takaya-Nakamura flux).
    """
    cfg = get_config()
    window = cfg.climatology.basic_state_window if window is None else window
    period = tuple(cfg.periods.climatology) if period is None else period
    sub = da.sel({time_dim: slice(*period)})
    daily = sub.groupby(noleap_dayofyear(sub[time_dim])).mean(time_dim)
    half = window // 2
    padded = xr.concat(
        [daily.isel(dayofyear=slice(-half, None)), daily, daily.isel(dayofyear=slice(0, half))],
        dim="dayofyear")
    smooth = padded.rolling(dayofyear=window, center=True).mean().isel(
        dayofyear=slice(half, half + daily.sizes["dayofyear"]))
    smooth = smooth.assign_coords(dayofyear=daily.dayofyear)
    smooth.attrs.update(da.attrs, running_window_days=window,
                        climatology_period=f"{period[0]}/{period[1]}")
    return smooth


def climatology_at(clim_doy: xr.DataArray, time: xr.DataArray) -> xr.DataArray:
    """Expand a dayofyear climatology onto a time axis."""
    out = clim_doy.sel(dayofyear=noleap_dayofyear(time))
    return out.drop_vars("dayofyear", errors="ignore")
