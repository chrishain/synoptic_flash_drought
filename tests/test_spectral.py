"""Spectral (windspharm) vorticity/divergence, psi/chi and Helmholtz split.

Test fields are built from smooth scalar spherical harmonics (degree l = 2), so the exact
answers are known: zeta = -l(l+1) psi / a^2, D = -l(l+1) chi / a^2.
    psi = C sin(phi) cos(phi) cos(lam):  u = -(C/a) cos(2 phi) cos(lam),  v = -(C/a) sin(phi) sin(lam)
    chi = K sin(phi) cos(phi) sin(lam):  u =  (K/a) sin(phi) cos(lam),    v =  (K/a) cos(2 phi) sin(lam)
windspharm computes in float32, so tolerances are ~1e-4 relative.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("windspharm")

from fd_synoptic.config import load_config
from fd_synoptic.data import catalog, preprocess
from fd_synoptic.derived import kinematics as kin
from fd_synoptic.derived import spharm
from fd_synoptic.derived.streamfunction import (rotational_divergent_wind,
                                                streamfunction_velocity_potential)

A = 6.371e6
C = 1.0e7     # m2 s-1  -> winds ~ C/a ~ 1.6 m/s
K = 4.0e6
TOL = 1e-4


def global_grid(d=2.0):
    lats = np.arange(-90.0, 90.0 + d / 2, d)                  # pipeline order: ascending
    lons = np.arange(0.0, 360.0, d)
    phi = xr.DataArray(np.deg2rad(lats), dims="lat", coords={"lat": lats})
    lam = xr.DataArray(np.deg2rad(lons), dims="lon", coords={"lon": lons})
    return phi, lam


def fields(d=2.0):
    phi, lam = global_grid(d)
    t = lambda x: x.transpose("lat", "lon")
    psi = t(C * np.sin(phi) * np.cos(phi) * np.cos(lam))
    chi = t(K * np.sin(phi) * np.cos(phi) * np.sin(lam))
    u_psi = t(-(C / A) * np.cos(2 * phi) * np.cos(lam))
    v_psi = t(-(C / A) * np.sin(phi) * np.sin(lam))
    u_chi = t((K / A) * np.sin(phi) * np.cos(lam))
    v_chi = t((K / A) * np.cos(2 * phi) * np.sin(lam))
    return dict(psi=psi, chi=chi, u_psi=u_psi, v_psi=v_psi, u_chi=u_chi, v_chi=v_chi,
                u=u_psi + u_chi, v=v_psi + v_chi, vo=-6 * psi / A**2, d=-6 * chi / A**2)


def maxrel(got, want):
    return float(abs(got - want).max() / abs(want).max())


def test_grid_detection():
    phi, lam = global_grid(1.0)
    g = (phi * lam).transpose("lat", "lon")
    assert spharm.is_global_grid(g)
    assert not spharm.is_global_grid(g.sel(lat=slice(0, 60)))
    assert not spharm.is_global_grid(g.isel(lon=slice(0, 100)))
    assert kin.resolve_method(g, "auto") == "spectral"
    assert kin.resolve_method(g.sel(lat=slice(0, 60)), "auto") == "fd"
    for d in (0.25, 0.5, 1.0, 2.5):                           # ERA5 grids: odd nlat with poles
        assert spharm.is_global_grid(global_grid(d)[0] * global_grid(d)[1])
    assert not spharm.is_global_grid((global_grid(4.0)[0] * global_grid(4.0)[1]))  # 46 lats


def test_spectral_vorticity_divergence():
    f = fields()
    ds = kin.vorticity_divergence(f["u"], f["v"], radius=A, method="spectral")
    assert maxrel(ds.vo, f["vo"]) < TOL and maxrel(ds.d, f["d"]) < TOL
    assert ds.vo.dims == ("lat", "lon") and float(ds.lat[0]) == -90.0   # order restored
    assert "harmonics" in ds.vo.attrs["method"]


def test_spectral_beats_fd_and_agrees_in_midlatitudes():
    f = fields(d=2.0)
    sp = kin.divergence(f["u"], f["v"], radius=A, method="spectral")
    fd = kin.divergence(f["u"], f["v"], radius=A, method="fd")
    m = abs(f["u"].lat) <= 80
    err_fd = float(abs(fd - f["d"]).where(m).max())
    err_sp = float(abs(sp - f["d"]).where(m).max())
    assert err_sp < err_fd
    assert err_fd / float(abs(f["d"]).max()) < 1e-2          # 2nd-order FD on a 2-degree grid


def test_streamfunction_and_velocity_potential():
    f = fields()
    out = streamfunction_velocity_potential(f["u"], f["v"], radius=A)
    assert maxrel(out.psi, f["psi"]) < TOL and maxrel(out.chi, f["chi"]) < TOL
    assert out.psi.attrs["units"] == "m2 s-1" and out.psi.attrs["truncation"] == "none"


def test_helmholtz_split_assigns_components_correctly():
    f = fields()
    h = rotational_divergent_wind(f["u"], f["v"], radius=A)
    for k in ("u_psi", "v_psi", "u_chi", "v_chi"):
        assert maxrel(h[k], f[k]) < TOL, k
    assert maxrel(h.u_psi + h.u_chi, f["u"]) < TOL


def test_extra_dims_and_levels_loop():
    f = fields(d=2.5)
    t = pd.date_range("2012-06-01", periods=2)
    u = f["u"].expand_dims(time=t, level=[850.0, 250.0]).copy()
    v = f["v"].expand_dims(time=t, level=[850.0, 250.0]).copy()
    u.loc[dict(level=250.0)] *= 2
    v.loc[dict(level=250.0)] *= 2
    out = kin.vorticity(u, v, radius=A)                      # auto -> spectral
    assert out.dims == ("time", "level", "lat", "lon")
    assert "harmonics" in out.attrs["method"]
    assert maxrel(out.sel(level=850.0).isel(time=0), f["vo"]) < TOL
    assert maxrel(out.sel(level=250.0).isel(time=1), 2 * f["vo"]) < TOL


def test_spectral_rejects_regional_and_nan():
    f = fields()
    u, v = f["u"], f["v"]
    with pytest.raises(ValueError, match="global"):
        kin.vorticity(u.sel(lat=slice(0, 60)), v.sel(lat=slice(0, 60)), method="spectral")
    bad = u.copy(); bad[10, 10] = np.nan
    with pytest.raises(ValueError, match="missing"):
        kin.vorticity(bad, v, method="spectral")


def test_preprocess_spectral_default(tmp_path):
    """Files in ERA5 layout (lat descending, new CDS names) -> spectral vo/d by default."""
    cfg = load_config(use_local=False, overrides={"paths": {"data_root": str(tmp_path)}})
    f = fields(d=2.0)
    t = pd.date_range("2012-06-01", periods=2)
    levels = [850.0, 250.0, 200.0]
    for name in ("u", "v"):
        da = f[name].expand_dims(valid_time=t, pressure_level=levels).sortby("lat", ascending=False)
        da = da.rename(lat="latitude", lon="longitude").rename(name)
        p = catalog.path_for("era5_pl_daily", name, 2012, 6, cfg=cfg)
        p.parent.mkdir(parents=True, exist_ok=True)
        da.to_dataset().to_netcdf(p)
    vo_path, d_path = preprocess.pl_vorticity_divergence(2012, cfg=cfg)
    vo, d = xr.open_dataset(vo_path)["vo"], xr.open_dataset(d_path)["d"]
    assert "harmonics" in vo.attrs["method"]
    assert sorted(vo.level.values) == [200.0, 250.0]
    assert maxrel(vo.isel(time=0, level=0), f["vo"] * A**2 / cfg.constants.earth_radius**2) < TOL
    assert maxrel(d.isel(time=1, level=1), f["d"] * A**2 / cfg.constants.earth_radius**2) < TOL
