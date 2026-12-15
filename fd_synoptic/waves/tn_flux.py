"""Takaya-Nakamura (2001) wave-activity flux for quasi-stationary waves."""

from __future__ import annotations

import xarray as xr


def tn_flux_horizontal(psi_anom: xr.DataArray, u_basic: xr.DataArray, v_basic: xr.DataArray, level: float):
    """Horizontal W (m2 s-2) at one level from QG streamfunction anomaly and a zonally varying
    basic state (31-day running climatology). Spherical form with cos(lat) and p/1000 factors;
    mask where basic-state speed is small. Returns Dataset(wx, wy)."""
    raise NotImplementedError


def tn_flux_3d(psi_anom: xr.DataArray, u_basic: xr.DataArray, v_basic: xr.DataArray, t_basic: xr.DataArray):
    """Adds the vertical component using static stability of the basic state."""
    raise NotImplementedError


def flux_divergence(wx: xr.DataArray, wy: xr.DataArray):
    """Spherical divergence of the horizontal flux."""
    raise NotImplementedError
