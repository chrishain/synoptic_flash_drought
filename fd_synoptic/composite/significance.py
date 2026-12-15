"""Resampling significance and field significance."""

from __future__ import annotations

import xarray as xr


def bootstrap_null(field: xr.DataArray, n_events: int, months, n_resamples: int = 1000, block_days: int = 30):
    """Null distribution of composite means from random same-season dates (block resampling)."""
    raise NotImplementedError


def fdr_mask(p_values: xr.DataArray, alpha: float = 0.1):
    """Benjamini-Hochberg field significance (Wilks 2016, alpha_FDR = 2 alpha_global)."""
    raise NotImplementedError
