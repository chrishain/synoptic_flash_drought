"""Transient-eddy feedback on the ridge."""

from __future__ import annotations

import xarray as xr


def e_vectors(u_hp: xr.DataArray, v_hp: xr.DataArray):
    """Hoskins E = (v'^2 - u'^2, -u'v') from high-pass (<8 d) winds, time-mean over a window."""
    raise NotImplementedError


def eddy_vorticity_flux_convergence(u_hp: xr.DataArray, v_hp: xr.DataArray, vo_hp: xr.DataArray):
    """-div(V' zeta') and the implied geopotential tendency."""
    raise NotImplementedError
