"""Vertical wind shear."""

from __future__ import annotations

import xarray as xr


def vertical_shear(u: xr.DataArray, v: xr.DataArray, levels: tuple[float, float] | None = None):
    """|V200 - V850| (m s-1); MDR mean via domains.mdr."""
    raise NotImplementedError
