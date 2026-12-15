"""Readers for external daily indices (BSISO1/2, OMI, RMM, Nino3.4, PNA, NAO)."""

from __future__ import annotations

import xarray as xr


def read_bsiso(path):
    """Daily BSISO1/2 PCs, amplitude and phase -> Dataset indexed by time."""
    raise NotImplementedError


def read_omi(path):
    """Daily OMI PCs, amplitude and phase."""
    raise NotImplementedError
