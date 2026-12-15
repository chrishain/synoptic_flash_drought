"""Column moisture transport."""

from __future__ import annotations

import xarray as xr


def ivt(viwve: xr.DataArray, viwvn: xr.DataArray):
    """Integrated vapour transport magnitude (kg m-1 s-1) and direction; returns a Dataset."""
    raise NotImplementedError
