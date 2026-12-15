"""Stationary wavenumber and waveguides."""

from __future__ import annotations

import xarray as xr


def beta_star(u: xr.DataArray):
    """Mercator beta* = 2 Omega cos^2(phi)/a - d/dy[ (1/cos^2 phi) d/dy (U cos^2 phi) ]."""
    raise NotImplementedError


def stationary_wavenumber(u: xr.DataArray):
    """Ks = a sqrt(beta*/U_M) (non-dimensional zonal wavenumber), NaN where U <= waves.ks_mask_u_min
    or beta* < 0. Input: 30-day mean U250."""
    raise NotImplementedError


def waveguides(ks: xr.DataArray):
    """Flag local Ks maxima in latitude (waveguide axes) per longitude."""
    raise NotImplementedError
