"""SOM / k-means typing of psi250 anomalies."""

from __future__ import annotations

import xarray as xr


def type_circulation(psi_anom: xr.DataArray, method: str = "kmeans", n_types: int = 6):
    """cos(lat)-weighted (sqrt) field on the typing domain -> labels per time + type composites."""
    raise NotImplementedError
