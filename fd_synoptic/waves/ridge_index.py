"""Ridge-persistence / blocking index and episodes."""

from __future__ import annotations

import xarray as xr


def ridge_index(z_anom: xr.DataArray, box: dict | None = None):
    """Area-weighted Z500 anomaly over waves.ridge_index.box, standardized by its warm-season SD."""
    raise NotImplementedError


def ridge_episodes(index: xr.DataArray, threshold_sd: float | None = None, min_duration_days: int | None = None):
    """Runs above threshold for at least min_duration -> DataFrame(start, end, peak, duration).
    Also the episode list for reverse compositing."""
    raise NotImplementedError
