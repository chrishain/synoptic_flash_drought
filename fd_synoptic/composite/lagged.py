"""Generic lagged composite engine."""

from __future__ import annotations

import pandas as pd  # noqa: F401
import xarray as xr


def lagged_composite(field: xr.DataArray, day0: "pd.Series | list", lags: tuple[int, int] | None = None, groups=None):
    """Stack field at day0 + lag for each event -> Dataset(mean, count, n_events) on (lag, ...),
    optionally grouped by an event attribute. Works with a hand-set day 0 or ridge episodes."""
    raise NotImplementedError
