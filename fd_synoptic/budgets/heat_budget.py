"""Lower-troposphere (1000-500 hPa) heat budget with Q1 residual."""

from __future__ import annotations

import xarray as xr


def heat_budget(t: xr.DataArray, u: xr.DataArray, v: xr.DataArray, w: xr.DataArray, sp: xr.DataArray):
    """dT/dt = -V.grad T + omega (S_p) + Q1/cp, S_p = kappa T/p - dT/dp, from DAILY-MEAN
    pressure-level fields on the budget subdomain, mass-weighted over 1000-500 hPa above ground.
    Tendency by centred difference of daily means. Returns Dataset of terms with Q1 as residual.
    With daily means the residual also contains the sub-daily eddy terms (-<V'.grad T'>,
    <omega' S_p'>) and the diurnal cycle, besides analysis increments: check against daily sshf/blh."""
    raise NotImplementedError
