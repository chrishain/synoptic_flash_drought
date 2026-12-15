"""Finite-difference vorticity and divergence against analytic wind fields on the sphere."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fd_synoptic.config import load_config
from fd_synoptic.data import catalog, preprocess
from fd_synoptic.derived import kinematics as kin

A = 6.371e6


def grid(dlat=1.0, dlon=1.0, lat=(-90, 90), lon=(0, 360)):
    lats = np.arange(lat[0], lat[1] + dlat / 2, dlat)
    lons = np.arange(lon[0], lon[1] - (dlon / 2 if lon[1] - lon[0] == 360 else -dlon / 2), dlon)
    la = xr.DataArray(lats, dims="lat", coords={"lat": lats})
    lo = xr.DataArray(lons, dims="lon", coords={"lon": lons})
    return np.deg2rad(la), np.deg2rad(lo)


def rel_err(got, want, mask):
    return float(abs((got - want).where(mask)).max() / abs(want.where(mask)).max())


def test_solid_body_rotation():
    phi, lam = grid()
    U0 = 20.0
    u = (U0 * np.cos(phi) * xr.ones_like(lam)).transpose("lat", "lon")
    v = xr.zeros_like(u)
    zeta = kin.vorticity(u, v, radius=A, method="fd")
    want = (2 * U0 * np.sin(phi) / A) * xr.ones_like(lam)
    interior = abs(u.lat) < 89
    assert rel_err(zeta, want, interior) < 1e-3
    assert float(abs(kin.divergence(u, v, radius=A, method="fd").where(interior)).max()) < 1e-12
    assert np.isnan(zeta.sel(lat=90)).all()                     # pole


def test_mixed_field_global_periodic():
    # u = A sin(lam), v = B cos(phi) sin(lam)
    phi, lam = grid()
    Au, B = 10.0, 5.0
    u = (Au * np.sin(lam) * xr.ones_like(phi)).transpose("lat", "lon")
    v = (B * np.cos(phi) * np.sin(lam)).transpose("lat", "lon")
    want_zeta = (Au * np.sin(lam) * np.tan(phi) / A + B * np.cos(lam) / A).transpose("lat", "lon")
    want_div = (Au * np.cos(lam) / (A * np.cos(phi)) - 2 * B * np.sin(phi) * np.sin(lam) / A
                ).transpose("lat", "lon")
    m = abs(u.lat) <= 80
    assert rel_err(kin.vorticity(u, v, radius=A, method="fd"), want_zeta, m) < 2e-3
    assert rel_err(kin.divergence(u, v, radius=A, method="fd"), want_div, m) < 2e-3


def test_regional_grid_and_extra_dims():
    phi, lam = grid(dlat=0.5, dlon=0.5, lat=(20, 60), lon=(230, 300))
    B = 5.0
    u = xr.zeros_like(phi * lam).transpose("lat", "lon")
    v = (B * np.cos(phi) * np.sin(lam)).transpose("lat", "lon")
    # add time and level dims, data order (time, level, lat, lon)
    t = pd.date_range("2012-06-01", periods=2)
    u4 = u.expand_dims(time=t, level=[200.0, 250.0])
    v4 = v.expand_dims(time=t, level=[200.0, 250.0])
    zeta = kin.vorticity(u4, v4, radius=A, method="fd")
    assert zeta.dims == ("time", "level", "lat", "lon")
    want = (B * np.cos(lam) / A * xr.ones_like(phi)).transpose("lat", "lon")
    assert rel_err(zeta.isel(time=0, level=0), want, xr.ones_like(want, dtype=bool)) < 2e-3
    assert zeta.attrs["units"] == "s-1" and zeta.name == "vo"


def test_works_lazily_with_dask():
    phi, lam = grid(dlat=2, dlon=2)
    u = (20 * np.cos(phi) * xr.ones_like(lam)).transpose("lat", "lon").chunk({"lat": 30})
    zeta = kin.vorticity(u, xr.zeros_like(u), radius=A, method="fd")
    assert zeta.chunks is not None
    assert np.isfinite(zeta.sel(lat=slice(-80, 80)).compute()).all()


def test_coriolis_and_absolute_vorticity():
    lat = xr.DataArray([0.0, 30.0, 90.0], dims="lat", coords={"lat": [0.0, 30.0, 90.0]})
    f = kin.coriolis(lat, omega=7.292e-5)
    assert np.allclose(f.values, [0, 7.292e-5, 2 * 7.292e-5])


def test_preprocess_writes_vo_d(tmp_path):
    """Files in the new CDS layout (lat descending) -> vo/d files on configured levels."""
    cfg = load_config(use_local=False, overrides={"paths": {"data_root": str(tmp_path)}})
    lats = np.arange(90.0, -90.1, -2.0)                       # ERA5 order: north -> south
    lons = np.arange(0.0, 360.0, 2.0)
    t = pd.date_range("2012-06-01", periods=3)
    levels = [850.0, 250.0, 200.0]
    U0 = 20.0
    u = U0 * np.cos(np.deg2rad(lats))[None, None, :, None] * np.ones((t.size, len(levels), 1, lons.size))
    for name, data in {"u": u, "v": np.zeros_like(u)}.items():
        ds = xr.Dataset({name: (("valid_time", "pressure_level", "latitude", "longitude"), data)},
                        coords={"valid_time": t, "pressure_level": levels,
                                "latitude": lats, "longitude": lons})
        p = catalog.path_for("era5_pl_daily", name, 2012, 6, cfg=cfg)
        p.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(p)
    vo_path, d_path = preprocess.pl_vorticity_divergence(2012, method="fd", cfg=cfg)
    assert vo_path == tmp_path / "processed/era5/pl_daily/vo/era5_pl_daily_vo_2012.nc"
    vo = xr.open_dataset(vo_path)["vo"]
    d = xr.open_dataset(d_path)["d"]
    assert sorted(vo.level.values) == [200.0, 250.0] and vo.sizes["time"] == 3
    got = vo.isel(time=0, level=0).sel(lat=slice(-80, 80))
    want = 2 * U0 * np.sin(np.deg2rad(got.lat)) / cfg.constants.earth_radius
    assert float(abs(got - want).max() / abs(want).max()) < 2e-3
    assert float(abs(d.sel(lat=slice(-80, 80))).max()) < 1e-12
