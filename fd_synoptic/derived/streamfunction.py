"""Streamfunction, velocity potential and the Helmholtz wind split (windspharm).

Global grids only: inverting the Laplacian is a global problem. psi and chi are defined
up to a constant; windspharm sets their global means to zero.

    u = -1/a dpsi/dphi + 1/(a cos phi) dchi/dlambda
    v =  1/(a cos phi) dpsi/dlambda + 1/a dchi/dphi
"""

from __future__ import annotations

import xarray as xr

from fd_synoptic.config import get_config
from fd_synoptic.derived import spharm


def _truncation(truncation):
    if truncation is not None:
        return truncation
    return get_config().get("derived", {}).get("spectral_truncation")


def _attrs(da: xr.DataArray, name: str, units: str, long_name: str, trunc) -> xr.DataArray:
    da = da.rename(name)
    da.attrs = {"units": units, "long_name": long_name,
                "method": "spherical harmonics (windspharm)",
                "truncation": "none" if trunc is None else f"T{trunc}"}
    return da


def streamfunction_velocity_potential(u: xr.DataArray, v: xr.DataArray,
                                      truncation: int | None = None,
                                      radius: float | None = None) -> xr.Dataset:
    """psi and chi (m2 s-1) from u, v (m s-1) on a complete global grid."""
    trunc = _truncation(truncation)

    def f(vw):
        psi, chi = vw.sfvp(truncation=trunc)
        return {"psi": psi, "chi": chi}

    out = spharm.apply_vectorwind(u, v, f, radius)
    return xr.Dataset({
        "psi": _attrs(out["psi"], "psi", "m2 s-1", "streamfunction", trunc),
        "chi": _attrs(out["chi"], "chi", "m2 s-1", "velocity potential", trunc),
    })


def rotational_divergent_wind(u: xr.DataArray, v: xr.DataArray,
                              truncation: int | None = None,
                              radius: float | None = None) -> xr.Dataset:
    """Helmholtz split -> Dataset(u_psi, v_psi, u_chi, v_chi) in m s-1.

    The divergent wind (u_chi, v_chi) feeds the Rossby wave source.
    """
    trunc = _truncation(truncation)

    def f(vw):
        u_chi, v_chi, u_psi, v_psi = vw.helmholtz(truncation=trunc)   # windspharm order
        return {"u_psi": u_psi, "v_psi": v_psi, "u_chi": u_chi, "v_chi": v_chi}

    out = spharm.apply_vectorwind(u, v, f, radius)
    names = {"u_psi": "rotational (non-divergent) zonal wind",
             "v_psi": "rotational (non-divergent) meridional wind",
             "u_chi": "divergent (irrotational) zonal wind",
             "v_chi": "divergent (irrotational) meridional wind"}
    return xr.Dataset({k: _attrs(out[k], k, "m s-1", ln, trunc) for k, ln in names.items()})
