"""TC steering flow."""

from __future__ import annotations

import xarray as xr


def layer_mean_wind(u: xr.DataArray, v: xr.DataArray, sp: xr.DataArray | None = None, levels: tuple[float, float] | None = None):
    """Pressure-weighted 850-200 hPa mean wind, masked below ground."""
    raise NotImplementedError
