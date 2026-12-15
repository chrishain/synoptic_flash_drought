"""Catalog path resolution and hourly -> daily surface preprocessing on synthetic files."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fd_synoptic.config import load_config
from fd_synoptic.data import catalog, preprocess


@pytest.fixture
def cfg(tmp_path):
    return load_config(use_local=False, overrides={"paths": {"data_root": str(tmp_path)}})


def write_hourly(cfg, var, year, month, func, cds_names=True):
    """One monthly hourly file in the new CDS layout (valid_time, latitude desc, lon -180..180)."""
    start = pd.Timestamp(year=year, month=month, day=1)
    t = pd.date_range(start, start + pd.offsets.MonthBegin(1) - pd.Timedelta("1h"), freq="h")
    lat, lon = [40.0, 30.0], [-100.0, -90.0]
    data = np.broadcast_to(func(t)[:, None, None], (t.size, 2, 2)).astype("float32")
    ds = xr.Dataset({var: (("valid_time", "latitude", "longitude"), data)},
                    coords={"valid_time": t, "latitude": lat, "longitude": lon})
    p = catalog.path_for("era5_sl_hourly", var, year, month, cfg=cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(p)
    return p


def test_paths_follow_templates(cfg, tmp_path):
    p = catalog.path_for("era5_pl_daily", "z", 2012, 6, cfg=cfg)
    assert p == tmp_path / "era5/pl_daily/z/era5_pl_z_00z_201206.nc"
    p = catalog.path_for("era5_sl_hourly", "t2m", 2012, 6, cfg=cfg)
    assert p == tmp_path / "era5/sl_hourly/t2m/era5_sfc_t2m_all_201206.nc"
    assert catalog.path_for("era5_invariant", "lsm", cfg=cfg) == tmp_path / "era5/invariant/era5_invariant_lsm.nc"
    with pytest.raises(ValueError):
        catalog.path_for("era5_sl_hourly", "t2m", 2012, cfg=cfg)
    with pytest.raises(FileNotFoundError, match="missing"):
        catalog.files("era5_pl_daily", "z", [2012], [6], cfg=cfg)
    with pytest.raises(FileNotFoundError, match="no era5_pl_daily files"):
        catalog.open_variable("era5_pl_daily", "z", [2012], cfg=cfg)


def test_env_var_sets_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("FD_DATA_ROOT", str(tmp_path / "elsewhere"))
    cfg = load_config(use_local=False)
    assert catalog.data_root(cfg) == tmp_path / "elsewhere"


def test_open_variable_and_available(cfg):
    for m in (6, 7):
        write_hourly(cfg, "t2m", 2012, m, lambda t: np.full(t.size, 300.0))
    assert len(catalog.available("era5_sl_hourly", "t2m", cfg=cfg)) == 2
    da = catalog.open_variable("era5_sl_hourly", "t2m", [2012], [6, 7], cfg=cfg)
    assert da.sizes["time"] == (30 + 31) * 24
    assert list(da.lat.values) == [30.0, 40.0] and list(da.lon.values) == [260.0, 270.0]


def test_surface_to_daily_instantaneous(cfg):
    # value = hour of day -> daily mean 11.5
    for m in range(1, 13):
        write_hourly(cfg, "t2m", 2011, m, lambda t: t.hour.values.astype(float))
    out = preprocess.surface_to_daily("t2m", 2011, cfg=cfg)
    da = xr.open_dataset(out)["t2m"]
    assert da.sizes["time"] == 365
    assert np.allclose(da.values, 11.5)
    assert "mean of 00..23" in da.attrs["daily_aggregation"]


def test_surface_to_daily_accumulated_uses_next_january(cfg):
    # Each hour accumulates 1 unit, except hours ending at 00 UTC carry 100 -> daily sum 123.
    f = lambda t: np.where(t.hour.values == 0, 100.0, 1.0)
    for m in range(1, 13):
        write_hourly(cfg, "tp", 2011, m, f)
    write_hourly(cfg, "tp", 2012, 1, f)
    da = xr.open_dataset(preprocess.surface_to_daily("tp", 2011, cfg=cfg))["tp"]
    assert da.sizes["time"] == 365
    assert np.allclose(da.values, 123.0 / 24.0)          # mean per-hour accumulation


def test_surface_to_daily_accumulated_without_next_january(cfg):
    for m in range(1, 13):
        write_hourly(cfg, "tp", 2011, m, lambda t: np.ones(t.size))
    da = xr.open_dataset(preprocess.surface_to_daily("tp", 2011, cfg=cfg))["tp"]
    assert da.sizes["time"] == 364                          # 31 Dec needs 1 Jan 00 UTC: left out
    assert str(da.time.values[-1])[:10] == "2011-12-30"
    assert np.allclose(da, 1.0)


def test_surface_to_daily_single_month(cfg):
    write_hourly(cfg, "tp", 2012, 6, lambda t: np.ones(t.size))
    write_hourly(cfg, "t2m", 2012, 6, lambda t: np.full(t.size, 290.0))
    tp = xr.open_dataset(preprocess.surface_to_daily("tp", 2012, cfg=cfg))["tp"]
    t2m = xr.open_dataset(preprocess.surface_to_daily("t2m", 2012, cfg=cfg))["t2m"]
    assert str(tp.time.values[0])[:10] == "2012-06-01" and tp.sizes["time"] == 29
    assert str(tp.time.values[-1])[:10] == "2012-06-29"     # 30 June needs 1 July 00 UTC
    assert np.allclose(tp, 1.0)
    assert t2m.sizes["time"] == 30 and np.allclose(t2m, 290.0)


def test_inputs_make_dirs_and_report(cfg, tmp_path):
    from fd_synoptic.data import inputs
    made = inputs.make_dirs(cfg)
    assert (tmp_path / "era5/pl_daily/u").is_dir()
    assert (tmp_path / "era5/sl_hourly/ttr").is_dir()
    assert (tmp_path / "processed/era5/sl_daily/ttr").is_dir()
    assert (tmp_path / "indices").is_dir() and len(made) > 30
    write_hourly(cfg, "ttr", 2012, 6, lambda t: np.ones(t.size))
    text = inputs.report(cfg)
    assert "201206" in text and "MISSING" in text
