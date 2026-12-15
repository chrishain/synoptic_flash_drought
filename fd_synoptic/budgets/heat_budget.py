"""Lower-troposphere (1000-500 hPa) heat budget with Q1 residual."""

from __future__ import annotations

import xarray as xr


def heat_budget(t: xr.DataArray, u: xr.DataArray, v: xr.DataArray, w: xr.DataArray, sp: xr.DataArray):
    """dT/dt = -V.grad T + omega (S_p) + Q1/cp, S_p = kappa T/p - dT/dp, from 00 UTC SNAPSHOT
    pressure-level fields (one per day) on the budget subdomain, mass-weighted over 1000-500 hPa
    above ground. Returns Dataset of terms with Q1 as residual.

    Tendency: centred 48-h difference of 00 UTC snapshots (or 24-h forward), so it is the
    day-to-day change, not an instantaneous rate. Advection and adiabatic terms are the
    00 UTC values (about 7 pm CDT over the central US), so they are an evening sample, not a
    daily mean: boundary-layer collapse and Plains evening convection project onto them.
    The residual therefore holds diabatic heating, analysis increments, and the mismatch
    between 00 UTC terms and the daily-mean tendency. Compare Q1 with daily-mean sshf/blh only
    as a consistency check, and with 00 UTC-matched values where possible."""
    raise NotImplementedError
