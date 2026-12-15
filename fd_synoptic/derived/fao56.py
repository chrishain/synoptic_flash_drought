"""FAO-56 Penman-Monteith reference ET (evaporative demand). Do not use ERA5 pev."""

from __future__ import annotations

import xarray as xr


def wind_2m(u10: xr.DataArray, v10: xr.DataArray):
    """Log-profile reduction of 10-m wind speed to 2 m (FAO-56 eq. 47)."""
    raise NotImplementedError


def reference_et(t2m, d2m, u10, v10, ssr, str_, sp):
    """Daily FAO-56 E0 (mm day-1). Net radiation from ssr + str (W m-2, converted to MJ m-2 day-1),
    psychrometric constant from sp, G = 0 for daily steps. Constants from config.constants.fao56."""
    raise NotImplementedError
