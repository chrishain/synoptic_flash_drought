"""Column moisture budget."""

from __future__ import annotations

import xarray as xr


def moisture_budget(tcwv: xr.DataArray, viwvd: xr.DataArray, tp: xr.DataArray, e: xr.DataArray):
    """d(tcwv)/dt = -viwvd + E - P (kg m-2 day-1), with a residual term. ERA5 sign conventions handled."""
    raise NotImplementedError
