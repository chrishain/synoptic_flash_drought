"""Projection of event psi250 anomalies onto phase composites."""

from __future__ import annotations

import xarray as xr


def project_onto_pattern(field: xr.DataArray, pattern: xr.DataArray, box: dict | None = None):
    """Area-weighted projection coefficient, projected part and residual over the typing domain."""
    raise NotImplementedError
