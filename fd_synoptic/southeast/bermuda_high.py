"""Bermuda (North Atlantic Subtropical) High indices."""

from __future__ import annotations

import xarray as xr


def western_ridge_longitude(z850: xr.DataArray, contour_gpm: float | None = None):
    """Westernmost longitude of the 850-hPa contour (Li et al. 2011) per time; z in m2 s-2."""
    raise NotImplementedError


def bermuda_high_msl_index(msl: xr.DataArray):
    """MSL-based Bermuda High index (definition to confirm)."""
    raise NotImplementedError
