"""Lanczos time filters (Duchon 1979).

The low-pass uses a symmetric window of ``window`` weights; the first and last
``(window - 1) // 2`` time steps come out NaN. High-pass is the input minus its low-pass.
Cut-offs are given as periods in days and the input must be on a regular daily grid
(set ``dt_days`` otherwise).
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from fd_synoptic.config import get_config


def lanczos_lowpass_weights(window: int, cutoff_freq: float) -> np.ndarray:
    """Low-pass Lanczos weights.

    Parameters
    ----------
    window : odd number of weights
    cutoff_freq : cut-off frequency in cycles per time step (e.g. 1/10 for 10 days)
    """
    if window % 2 != 1 or window < 3:
        raise ValueError("window must be an odd integer >= 3")
    if not 0 < cutoff_freq < 0.5:
        raise ValueError("cutoff_freq must be in (0, 0.5) cycles per step")
    n = (window - 1) // 2
    k = np.arange(1, n + 1)
    sigma = np.sinc(k / (n + 1))                      # sin(πk/(n+1)) / (πk/(n+1))
    side = np.sin(2 * np.pi * cutoff_freq * k) / (np.pi * k) * sigma
    w = np.concatenate([side[::-1], [2 * cutoff_freq], side])
    return w / w.sum()


def _apply(da: xr.DataArray, weights: np.ndarray, time_dim: str) -> xr.DataArray:
    w = xr.DataArray(weights, dims="_window")
    out = da.rolling({time_dim: len(weights)}, center=True).construct("_window").dot(w)
    return out.transpose(*da.dims)


def lowpass(
    da: xr.DataArray,
    cutoff_days: float | None = None,
    window: int | None = None,
    dt_days: float = 1.0,
    time_dim: str = "time",
) -> xr.DataArray:
    """Keep periods longer than ``cutoff_days`` (default: config lowpass_cutoff_days)."""
    cfg = get_config().filters
    cutoff_days = cfg.lowpass_cutoff_days if cutoff_days is None else cutoff_days
    window = cfg.lanczos_window if window is None else window
    out = _apply(da, lanczos_lowpass_weights(window, dt_days / cutoff_days), time_dim)
    out.attrs.update(da.attrs, filter=f"Lanczos low-pass >{cutoff_days} d, {window} weights")
    return out


def highpass(
    da: xr.DataArray,
    cutoff_days: float | None = None,
    window: int | None = None,
    dt_days: float = 1.0,
    time_dim: str = "time",
) -> xr.DataArray:
    """Keep periods shorter than ``cutoff_days`` (default: config highpass_cutoff_days)."""
    cfg = get_config().filters
    cutoff_days = cfg.highpass_cutoff_days if cutoff_days is None else cutoff_days
    window = cfg.lanczos_window if window is None else window
    low = _apply(da, lanczos_lowpass_weights(window, dt_days / cutoff_days), time_dim)
    out = da - low
    out.attrs.update(da.attrs, filter=f"Lanczos high-pass <{cutoff_days} d, {window} weights")
    return out


def response(weights: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Amplitude response of symmetric weights at frequencies (cycles per step)."""
    n = (len(weights) - 1) // 2
    k = np.arange(-n, n + 1)
    return np.array([np.sum(weights * np.cos(2 * np.pi * f * k)) for f in np.atleast_1d(freqs)])
