"""Masks: pressure levels below ground and region boxes."""

from __future__ import annotations

import xarray as xr


def above_ground(level_hpa: xr.DataArray, sp_pa: xr.DataArray) -> xr.DataArray:
    """True where a pressure level lies above the surface (level <= surface pressure)."""
    return (level_hpa * 100.0) <= sp_pa


def mask_below_ground(da: xr.DataArray, sp_pa: xr.DataArray, level_dim: str = "level"):
    """Set values on levels below the surface to NaN."""
    return da.where(above_ground(da[level_dim], sp_pa))


def box_mask(lat: xr.DataArray, lon: xr.DataArray, box: dict) -> xr.DataArray:
    """Boolean (lat, lon) mask for ``{"lat": [s, n], "lon": [w, e]}``; lon may wrap."""
    s, n = box["lat"]
    m = (lat >= s) & (lat <= n)
    if "lon" in box:
        w, e = (x % 360 for x in box["lon"])
        lon360 = lon % 360
        if box["lon"][1] - box["lon"][0] >= 360:
            in_lon = xr.ones_like(lon360, dtype=bool)
        elif w <= e:
            in_lon = (lon360 >= w) & (lon360 <= e)
        else:
            in_lon = (lon360 >= w) | (lon360 <= e)
        m = m & in_lon
    return m


def area_weights(lat: xr.DataArray) -> xr.DataArray:
    """cos(latitude) weights for area means."""
    import numpy as np

    return np.cos(np.deg2rad(lat)).rename("area_weight")


def box_mean(da: xr.DataArray, box: dict) -> xr.DataArray:
    """Area-weighted mean over a box."""
    m = box_mask(da["lat"], da["lon"], box)
    return da.where(m).weighted(area_weights(da["lat"])).mean(("lat", "lon"))
