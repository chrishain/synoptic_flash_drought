"""Adapter between pipeline DataArrays and windspharm (spherical harmonics).

windspharm needs a complete global grid (regular grid including both poles, or Gaussian),
no missing values, and latitude north -> south. This module checks the grid, flips
latitude in and out, and restores the input's dimension order, so callers always get back
fields on the pipeline convention (lat ascending).

Spectral transforms load data into memory. Fields with a ``level`` dimension are
processed one level at a time.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import xarray as xr

from fd_synoptic.config import get_config, get_constants


def available() -> bool:
    try:
        import windspharm.xarray  # noqa: F401
    except ImportError:
        return False
    return True


def is_global_grid(da: xr.DataArray, lat_dim: str = "lat", lon_dim: str = "lon") -> bool:
    """True if longitudes span the full circle and latitudes reach both poles evenly."""
    if lat_dim not in da.dims or lon_dim not in da.dims:
        return False
    lon = np.asarray(da[lon_dim], dtype=float)
    lat = np.sort(np.asarray(da[lat_dim], dtype=float))
    if lon.size < 4 or lat.size < 4:
        return False
    dlon = np.diff(lon)
    if not np.allclose(dlon, dlon[0]) or abs(lon[-1] - lon[0] + dlon[0] - 360) > 1e-6 * 360:
        return False
    dlat = np.diff(lat)
    nlat = lat.size
    if np.allclose(dlat, dlat[0]):
        # windspharm's rule: odd nlat includes both poles, even nlat is offset by half a step
        if nlat % 2:
            ref = np.linspace(-90, 90, nlat)
        else:
            half = 90.0 / nlat
            ref = np.linspace(-90 + half, 90 - half, nlat)
        return bool(np.allclose(lat, ref, atol=1e-4))
    return bool(lat[0] > -90 and lat[-1] < 90 and np.allclose(lat, -lat[::-1]))  # Gaussian


def _require(da: xr.DataArray):
    if not available():
        raise ImportError("spectral method needs windspharm "
                          "(conda install --override-channels -c conda-forge windspharm)")
    if not is_global_grid(da):
        raise ValueError("spectral method needs a complete global lat-lon grid "
                         "(both poles, full longitude circle); use method='fd' for regional grids")


def _prep(da: xr.DataArray) -> xr.DataArray:
    out = da.sortby("lat", ascending=False).load()
    if bool(np.isnan(out).any()):
        raise ValueError(f"{da.name or 'field'} has missing values; spherical harmonics need a "
                         "complete field")
    out["lat"].attrs.update(units="degrees_north", standard_name="latitude")
    out["lon"].attrs.update(units="degrees_east", standard_name="longitude")
    return out


def _restore(out: xr.DataArray, like: xr.DataArray) -> xr.DataArray:
    out = out.rename({k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items()
                      if k in out.dims})
    out = out.sortby("lat", ascending=bool(like["lat"][0] < like["lat"][-1]))
    out = out.transpose(*like.dims)
    return out.assign_coords({c: like[c] for c in like.coords if c in out.dims})


def apply_vectorwind(u: xr.DataArray, v: xr.DataArray,
                     func: Callable, radius: float | None = None) -> dict[str, xr.DataArray]:
    """Build a VectorWind from (u, v) and return ``func(vw)`` (dict of DataArrays) on the
    input grid. Loops over ``level`` if present to bound memory."""
    from windspharm.xarray import VectorWind

    _require(u)
    a = get_constants().earth_radius if radius is None else radius
    legfunc = get_config().get("derived", {}).get("legfunc", "stored")

    def one(uu, vv):
        vw = VectorWind(_prep(uu), _prep(vv), rsphere=a, legfunc=legfunc)
        return {k: _restore(val, uu) for k, val in func(vw).items()}

    if "level" in u.dims and u.sizes["level"] > 1:
        parts = [one(u.isel(level=[i]), v.isel(level=[i])) for i in range(u.sizes["level"])]
        return {k: xr.concat([p[k] for p in parts], dim="level").transpose(*u.dims)
                for k in parts[0]}
    return one(u, v)
