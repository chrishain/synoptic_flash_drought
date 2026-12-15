"""NCAR RDA forecast-layout files (init x lead, months 06 UTC -> 06 UTC), alone and mixed."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fd_synoptic.config import load_config
from fd_synoptic.data import catalog, forecast_layout, preprocess
from tests.test_catalog import write_hourly


@pytest.fixture
def cfg(tmp_path):
    return load_config(use_local=False, overrides={"paths": {"data_root": str(tmp_path)}})


def write_rda(cfg, var, year, month, hourly, mode="hourly", name=None):
    """Monthly RDA-style file: inits 06/18 UTC from the 1st, leads 1..12 h.

    ``hourly(valid_times)`` gives the one-hour amount ending at each valid time; with
    mode="since_init" the file stores running totals from each init.
    """
    start = pd.Timestamp(year=year, month=month, day=1, hour=6)
    end = start + pd.offsets.MonthBegin(1)
    init = pd.date_range(start, end - pd.Timedelta("12h"), freq="12h")
    lead = np.arange(1, 13)
    valid = init.values[:, None] + lead[None, :] * np.timedelta64(1, "h")
    amt = hourly(pd.DatetimeIndex(valid.ravel())).reshape(valid.shape)
    vals = np.cumsum(amt, axis=1) if mode == "since_init" else amt
    data = np.broadcast_to(vals[:, :, None, None], vals.shape + (2, 2)).astype("float32")
    name = name or var.upper()
    ds = xr.Dataset(
        {name: (("forecast_initial_time", "forecast_hour", "latitude", "longitude"), data),
         "utc_date": (("forecast_initial_time",), init.strftime("%Y%m%d%H").astype(int))},
        coords={"forecast_initial_time": init, "forecast_hour": lead,
                "latitude": [40.0, 30.0], "longitude": [260.0, 270.0]})
    ds["forecast_hour"].attrs["units"] = "hours"
    p = catalog.path_for("era5_sl_hourly", var, year, month, cfg=cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(p)
    return p


spike = lambda t: np.where(t.hour.values == 0, 100.0, 1.0)      # daily total 123
daytime = lambda t: np.maximum(0.0, np.sin(2 * np.pi * (t.hour.values - 6) / 24))


@pytest.mark.parametrize("mode", ["hourly", "since_init"])
def test_flattened_to_hourly_valid_time(cfg, mode):
    write_rda(cfg, "tp", 2012, 6, spike, mode)
    da = catalog.open_variable("era5_sl_hourly", "tp", [2012], cfg=cfg)
    assert da.name == "tp" and da.dims == ("time", "lat", "lon")
    t = pd.DatetimeIndex(da.time.values)
    assert t[0] == pd.Timestamp("2012-06-01T07") and t[-1] == pd.Timestamp("2012-07-01T06")
    assert (np.diff(t.values) == np.timedelta64(1, "h")).all()
    assert da.attrs["forecast_accumulation"] == mode           # detected
    np.testing.assert_allclose(da.isel(lat=0, lon=0), spike(t), rtol=1e-5)


@pytest.mark.parametrize("mode", ["hourly", "since_init"])
def test_detection_with_strong_diurnal_cycle(cfg, mode):
    write_rda(cfg, "ssr", 2012, 6, daytime, mode)
    da = catalog.open_variable("era5_sl_hourly", "ssr", [2012], cfg=cfg)
    assert da.attrs["forecast_accumulation"] == mode


@pytest.mark.parametrize("mode", ["hourly", "since_init"])
def test_full_year_daily(cfg, mode):
    write_rda(cfg, "tp", 2010, 12, spike, mode)
    for m in range(1, 13):
        write_rda(cfg, "tp", 2011, m, spike, mode)
    da = xr.open_dataset(preprocess.surface_to_daily("tp", 2011, cfg=cfg))["tp"]
    assert da.sizes["time"] == 365
    np.testing.assert_allclose(da, 123.0 / 24.0, rtol=1e-5)


def test_year_edges_without_neighbour_files(cfg):
    for m in range(1, 13):
        write_rda(cfg, "tp", 2011, m, spike)
    da = xr.open_dataset(preprocess.surface_to_daily("tp", 2011, cfg=cfg))["tp"]
    # 1 Jan lacks 01-06 UTC (in Dec 2010 file); 31 Dec is complete (Dec file runs to 1 Jan 06 UTC)
    assert str(da.time.values[0])[:10] == "2011-01-02" and str(da.time.values[-1])[:10] == "2011-12-31"
    assert da.sizes["time"] == 364


def test_mixed_sources_single_month(cfg):
    write_rda(cfg, "tp", 2012, 6, lambda t: np.ones(t.size), "since_init")
    write_hourly(cfg, "t2m", 2012, 6, lambda t: np.full(t.size, 290.0))
    tp = xr.open_dataset(preprocess.surface_to_daily("tp", 2012, cfg=cfg))["tp"]
    t2m = xr.open_dataset(preprocess.surface_to_daily("t2m", 2012, cfg=cfg))["t2m"]
    assert str(tp.time.values[0])[:10] == "2012-06-02" and tp.sizes["time"] == 29
    np.testing.assert_allclose(tp, 1.0, rtol=1e-5)
    assert t2m.sizes["time"] == 30 and np.allclose(t2m, 290.0)


def test_config_override_and_ambiguous(cfg, tmp_path):
    write_rda(cfg, "tp", 2012, 6, spike, "since_init")
    over = load_config(use_local=False, overrides={
        "paths": {"data_root": str(tmp_path)},
        "forecast_layout": {"per_variable": {"tp": "hourly"}}})
    da = catalog.open_variable("era5_sl_hourly", "tp", [2012], cfg=over)
    assert da.attrs["forecast_accumulation"] == "hourly"       # forced, no differencing
    # a 4x jump between forecasts is neither ~1 nor ~12 -> error asks for an override
    da = xr.open_dataset(catalog.path_for("era5_sl_hourly", "tp", 2012, 6, cfg=cfg))["TP"]
    odd = da.copy(data=np.where(da.forecast_hour.values[None, :, None, None] == 12, 4.0, 1.0)
                  * np.ones(da.shape, "float32"))
    with pytest.raises(ValueError, match="per_variable"):
        forecast_layout.accumulation_mode(odd, "tp", cfg)


def test_repeated_boundary_hour_kept_once(cfg):
    # June file also holds 1 July 00 UTC, which the July file has too
    write_hourly(cfg, "t2m", 2012, 7, lambda t: np.full(t.size, 290.0))
    t = pd.date_range("2012-06-01", "2012-07-01", freq="h")
    ds = xr.Dataset({"t2m": (("valid_time", "latitude", "longitude"),
                             np.full((t.size, 2, 2), 290.0, "float32"))},
                    coords={"valid_time": t, "latitude": [40.0, 30.0],
                            "longitude": [-100.0, -90.0]})
    ds.to_netcdf(catalog.path_for("era5_sl_hourly", "t2m", 2012, 6, cfg=cfg))
    da = catalog.open_variable("era5_sl_hourly", "t2m", [2012], cfg=cfg)
    assert da.sizes["time"] == (30 + 31) * 24
