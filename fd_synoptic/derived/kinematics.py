"""Horizontal derivatives on the sphere, relative vorticity and divergence.

Finite differences on a regular lat-lon grid (second-order centred; second-order one-sided
at open edges). Longitude is treated as periodic when the grid spans the full
circle, so global and regional grids both work. Points at the poles (cos(lat) = 0) are NaN.

    zeta = 1/(a cos(phi)) * [ dv/dlambda - d(u cos(phi))/dphi ]
    D    = 1/(a cos(phi)) * [ du/dlambda + d(v cos(phi))/dphi ]

Method selection (``method`` argument, default from config ``derived.kinematics_method``):

* ``"spectral"``: spherical harmonics via windspharm (global grids only). Closest to ERA5's
  own spectral vo/d and much less noisy for divergence.
* ``"fd"``: the finite differences above (any grid, regional included).
* ``"auto"``: spectral when the grid is complete and global and windspharm is installed,
  otherwise fd.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from fd_synoptic.config import get_config, get_constants
from fd_synoptic.derived import spharm

_POLE_TOL = 1e-6


def _is_periodic(lon: xr.DataArray) -> bool:
    lon = np.asarray(lon, dtype=float)
    if lon.size < 3:
        return False
    dlon = np.median(np.diff(lon))
    return abs((lon[-1] - lon[0] + dlon) - 360.0) < 0.5 * abs(dlon)


def _single_chunk(da: xr.DataArray, dim: str) -> xr.DataArray:
    """Derivatives need the whole axis in one dask chunk."""
    if da.chunks is not None and len(da.chunksizes.get(dim, ())) > 1:
        return da.chunk({dim: -1})
    return da


def _d_dlambda(da: xr.DataArray, lon_dim: str = "lon") -> xr.DataArray:
    """Derivative with respect to longitude in radians (lazy with dask)."""
    da = _single_chunk(da, lon_dim)
    if _is_periodic(da[lon_dim]):
        dlam = np.deg2rad(float(np.median(np.diff(da[lon_dim].values))))
        fwd = da.roll({lon_dim: -1}, roll_coords=False)
        bwd = da.roll({lon_dim: 1}, roll_coords=False)
        return (fwd - bwd) / (2 * dlam)
    return da.differentiate(lon_dim, edge_order=2) * (180.0 / np.pi)


def _d_dphi(da: xr.DataArray, lat_dim: str = "lat") -> xr.DataArray:
    """Derivative with respect to latitude in radians (any lat order, lazy with dask)."""
    da = _single_chunk(da, lat_dim)
    return da.differentiate(lat_dim, edge_order=2) * (180.0 / np.pi)


def _inv_a_cos(da: xr.DataArray, a: float, lat_dim: str = "lat") -> xr.DataArray:
    cos = np.cos(np.deg2rad(da[lat_dim]))
    return xr.where(np.abs(cos) > _POLE_TOL, 1.0 / (a * cos), np.nan)


def ddx(da: xr.DataArray, radius: float | None = None) -> xr.DataArray:
    """Zonal derivative d/dx = 1/(a cos(phi)) d/dlambda (per metre)."""
    a = get_constants().earth_radius if radius is None else radius
    return _d_dlambda(da) * _inv_a_cos(da, a)


def ddy(da: xr.DataArray, radius: float | None = None) -> xr.DataArray:
    """Meridional derivative d/dy = 1/a d/dphi (per metre)."""
    a = get_constants().earth_radius if radius is None else radius
    return _d_dphi(da) / a


def resolve_method(u: xr.DataArray, method: str | None = None) -> str:
    """Turn "auto"/None into "spectral" or "fd" for this grid."""
    method = method or get_config().get("derived", {}).get("kinematics_method", "auto")
    if method == "auto":
        return "spectral" if spharm.available() and spharm.is_global_grid(u) else "fd"
    if method not in ("spectral", "fd"):
        raise ValueError(f"unknown method {method!r}; use auto, spectral or fd")
    return method


def _finish(out: xr.DataArray, name: str, long_name: str, method: str) -> xr.DataArray:
    out = out.rename(name)
    how = ("spherical harmonics (windspharm) from u, v" if method == "spectral"
           else "spherical finite differences from u, v")
    out.attrs = {"units": "s-1", "long_name": long_name, "method": how}
    return out


def vorticity(u: xr.DataArray, v: xr.DataArray, radius: float | None = None,
              method: str | None = None) -> xr.DataArray:
    """Relative vorticity (s-1) from u, v (m s-1) on a lat-lon grid."""
    method = resolve_method(u, method)
    if method == "spectral":
        out = spharm.apply_vectorwind(u, v, lambda vw: {"vo": vw.vorticity()}, radius)["vo"]
    else:
        a = get_constants().earth_radius if radius is None else radius
        cos = np.cos(np.deg2rad(u["lat"]))
        out = (_inv_a_cos(u, a) * (_d_dlambda(v) - _d_dphi(u * cos))).transpose(*u.dims)
    return _finish(out, "vo", "relative vorticity", method)


def divergence(u: xr.DataArray, v: xr.DataArray, radius: float | None = None,
               method: str | None = None) -> xr.DataArray:
    """Horizontal divergence (s-1) from u, v (m s-1) on a lat-lon grid."""
    method = resolve_method(u, method)
    if method == "spectral":
        out = spharm.apply_vectorwind(u, v, lambda vw: {"d": vw.divergence()}, radius)["d"]
    else:
        a = get_constants().earth_radius if radius is None else radius
        cos = np.cos(np.deg2rad(u["lat"]))
        out = (_inv_a_cos(u, a) * (_d_dlambda(u) + _d_dphi(v * cos))).transpose(*u.dims)
    return _finish(out, "d", "divergence", method)


def vorticity_divergence(u: xr.DataArray, v: xr.DataArray, radius: float | None = None,
                         method: str | None = None) -> xr.Dataset:
    """Both fields in one pass (one spectral transform when spectral)."""
    method = resolve_method(u, method)
    if method == "spectral":
        out = spharm.apply_vectorwind(
            u, v, lambda vw: {"vo": vw.vorticity(), "d": vw.divergence()}, radius)
        return xr.Dataset({"vo": _finish(out["vo"], "vo", "relative vorticity", method),
                           "d": _finish(out["d"], "d", "divergence", method)})
    return xr.Dataset({"vo": vorticity(u, v, radius, "fd"), "d": divergence(u, v, radius, "fd")})


def coriolis(lat: xr.DataArray, omega: float | None = None) -> xr.DataArray:
    """Coriolis parameter f = 2 Omega sin(phi) (s-1)."""
    omega = get_constants().omega if omega is None else omega
    f = 2 * omega * np.sin(np.deg2rad(lat))
    f.attrs = {"units": "s-1", "long_name": "Coriolis parameter"}
    return f.rename("f")


def absolute_vorticity(u: xr.DataArray, v: xr.DataArray, **kw) -> xr.DataArray:
    """f + zeta (s-1)."""
    out = vorticity(u, v, **kw) + coriolis(u["lat"])
    out.attrs = {"units": "s-1", "long_name": "absolute vorticity"}
    return out.rename("absvo")
