"""Thermodynamic derived fields."""

from __future__ import annotations

import xarray as xr


def thickness(z: xr.DataArray, bottom: float | None = None, top: float | None = None):
    """Geopotential thickness (m) between two levels (default config levels.thickness); z in m2 s-2."""
    raise NotImplementedError


def potential_temperature(t: xr.DataArray):
    """theta = T (p0/p)^kappa, constants from config."""
    raise NotImplementedError


def static_stability(t: xr.DataArray):
    """sigma = -(R T / p) d ln(theta)/dp (J kg-1 Pa-2) on pressure levels."""
    raise NotImplementedError


def vapor_pressure_deficit(t2m: xr.DataArray, d2m: xr.DataArray):
    """VPD (kPa) = es(T) - es(Td), FAO-56 Tetens form."""
    raise NotImplementedError
