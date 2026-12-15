"""Rossby wave source (Sardeshmukh & Hoskins 1988)."""

from __future__ import annotations

import xarray as xr


def rossby_wave_source(vo: xr.DataArray, d: xr.DataArray, u_chi: xr.DataArray, v_chi: xr.DataArray):
    """S = -(f + zeta) D - v_chi . grad(f + zeta), on the sphere; optionally split into
    vortex-stretching and advection terms. vo and d come from derived.kinematics (computed
    from u, v; not downloaded)."""
    raise NotImplementedError
