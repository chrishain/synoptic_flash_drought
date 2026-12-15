"""Hovmoller of 250-hPa meridional wind and ridge phase speed."""

from __future__ import annotations

import xarray as xr


def hovmoller(v: xr.DataArray, lat_band: tuple[float, float] | None = None):
    """cos(lat)-weighted band mean (default domains.hovmoller_band) -> (time, lon)."""
    raise NotImplementedError


def ridge_axis_drift(hov: xr.DataArray, lon_window: tuple[float, float], days: int):
    """Track the ridge axis (max of the field in lon_window) and return drift in deg lon per day
    (compare with waves.ridge_drift_max_deg_per_day). Radon-transform version to follow."""
    raise NotImplementedError
