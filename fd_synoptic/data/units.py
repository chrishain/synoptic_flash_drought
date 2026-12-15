"""Unit and sign handling for ERA5 accumulated fields.

ERA5 (single levels, hourly): accumulated fields are accumulations over the *preceding
hour*, in J m-2 (fluxes) or m of water (tp, e). Vertical fluxes are positive downward,
so evaporation and upward turbulent fluxes are negative.

Daily single-level files (``era5_sl_daily``, made by ``data.preprocess`` from the hourly
downloads): accumulated fields are stored as the mean per-hour accumulation, so they are
still "per hour" (multiply by 24 for a daily total, divide by 3600 for a mean rate).

ERA5-Land (hourly): accumulations run from 00 UTC and grow through the day; the value at
00 UTC is the total of the *previous* day. Do not sum or average ERA5-Land hourly
accumulations.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

SECONDS_PER_HOUR = 3600.0
HOURS_PER_DAY = 24.0


def _with(da: xr.DataArray, units: str, **attrs) -> xr.DataArray:
    out = da.copy()
    out.attrs.update(da.attrs)
    out.attrs.update(units=units, **attrs)
    return out


def hourly_accum_to_flux(da: xr.DataArray) -> xr.DataArray:
    """J m-2 accumulated over 1 hour (ERA5 hourly or daily-mean-of-hourly) -> W m-2."""
    return _with(da / SECONDS_PER_HOUR, "W m-2")


def hourly_accum_to_mm_per_day(da: xr.DataArray) -> xr.DataArray:
    """m of water per hour (tp, e) -> mm day-1 (same sign as input)."""
    return _with(da * 1000.0 * HOURS_PER_DAY, "mm day-1")


def olr_from_ttr(ttr: xr.DataArray) -> xr.DataArray:
    """OLR (W m-2, positive upward) from ERA5 top net thermal radiation (J m-2 per hour)."""
    return _with(-ttr / SECONDS_PER_HOUR, "W m-2", long_name="outgoing longwave radiation")


def to_upward_positive(da: xr.DataArray) -> xr.DataArray:
    """Flip ERA5's downward-positive vertical-flux convention (slhf, sshf, e)."""
    return _with(-da, da.attrs.get("units", ""), sign_convention="upward positive")


def era5land_daily_total(da: xr.DataArray, time_dim: str = "time") -> xr.DataArray:
    """Daily totals from ERA5-Land hourly accumulations.

    The 00 UTC value of day D+1 is the accumulation over day D. Returns one value per
    calendar day, labelled at 00 UTC of day D. The last day in the file is dropped if
    the following 00 UTC is missing.
    """
    t = da[time_dim]
    at_00 = da.isel({time_dim: (t.dt.hour == 0).values})
    out = at_00.assign_coords({time_dim: at_00[time_dim].values - np.timedelta64(1, "D")})
    first_day = t.dt.floor("D").values[0]
    return out.isel({time_dim: (out[time_dim].values >= first_day)})


def daily_mean(da: xr.DataArray, time_dim: str = "time") -> xr.DataArray:
    """Hourly -> daily mean (instantaneous fields, or ERA5 hourly accumulations as a mean
    per-hour value)."""
    out = da.resample({time_dim: "1D"}).mean()
    out.attrs.update(da.attrs)
    return out


def daily_sum(da: xr.DataArray, time_dim: str = "time") -> xr.DataArray:
    """Hourly ERA5 (not ERA5-Land) accumulations -> daily totals.

    ERA5 hourly accumulations are stamped at the end of the hour, so the 00 UTC value
    belongs to the previous day; shift back one hour before grouping.
    """

    shifted = da.assign_coords({time_dim: da[time_dim] - np.timedelta64(1, "h")})
    out = shifted.resample({time_dim: "1D"}).sum(min_count=24)
    out.attrs.update(da.attrs)
    return out
