"""Rossby wave packet envelope (Zimin et al. 2003)."""

from __future__ import annotations

import xarray as xr


def rwp_envelope(v: xr.DataArray, wavenumbers: tuple[int, int] | None = None):
    """Hilbert transform of v along each latitude circle, restricted to zonal wavenumbers k1..k2:
    FFT in lon, zero negative and out-of-band k, inverse FFT, envelope = 2|result|."""
    raise NotImplementedError
