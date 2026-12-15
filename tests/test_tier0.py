"""Synthetic tests for the Tier 0 data layer (config, io, units, climatology, filters, masks)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fd_synoptic.config import deep_merge, load_config
from fd_synoptic.data import climatology as clim
from fd_synoptic.data import filters, io, masking, units


def daily_series(start="1989-01-01", end="2022-12-31", values=None):
    t = pd.date_range(start, end, freq="D")
    return xr.DataArray(values if values is not None else np.zeros(t.size), dims="time",
                        coords={"time": t})


# ---------------------------------------------------------------- config
def test_config_loads_and_resolves_paths():
    cfg = load_config(use_local=False)
    assert cfg.filters.lanczos_window % 2 == 1
    assert cfg.constants.earth_radius == pytest.approx(6.371e6)
    assert cfg.paths.data_root.startswith("/")


def test_config_overrides_merge():
    cfg = load_config(use_local=False, overrides={"filters": {"lowpass_cutoff_days": 20}})
    assert cfg.filters.lowpass_cutoff_days == 20
    assert cfg.filters.highpass_cutoff_days == 8          # untouched sibling kept
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


# ---------------------------------------------------------------- io
def test_normalize_new_cds_layout():
    ds = xr.Dataset(
        {"u": (("valid_time", "pressure_level", "latitude", "longitude"), np.zeros((2, 2, 3, 4)))},
        coords={"valid_time": pd.date_range("2012-06-01", periods=2),
                "pressure_level": [250, 500], "latitude": [10.0, 0.0, -10.0],
                "longitude": [-90.0, 0.0, 90.0, 180.0], "number": 0, "expver": "0001"},
    )
    out = io.normalize(ds)
    assert set(out.dims) == {"time", "level", "lat", "lon"}
    assert list(out.lat.values) == [-10.0, 0.0, 10.0]
    assert list(out.lon.values) == [0.0, 90.0, 180.0, 270.0]
    assert "number" not in out.coords and "expver" not in out.coords


def test_select_box_wraps_dateline():
    da = xr.DataArray(np.arange(8.0), dims="lon", coords={"lon": np.arange(0, 360, 45.0)})
    da = da.expand_dims(lat=[40.0])
    sub = io.select_box(da, {"lat": [30, 50], "lon": [270, 45]})
    assert list(sub.lon.values) == [270.0, 315.0, 0.0, 45.0]


# ---------------------------------------------------------------- units
def test_flux_and_olr_conversion():
    ttr = xr.DataArray(-240.0 * 3600)
    assert float(units.olr_from_ttr(ttr)) == pytest.approx(240.0)
    assert float(units.hourly_accum_to_flux(xr.DataArray(-3600.0 * 100))) == pytest.approx(-100.0)
    assert float(units.hourly_accum_to_mm_per_day(xr.DataArray(1e-4))) == pytest.approx(2.4)
    assert float(units.to_upward_positive(xr.DataArray(-5.0))) == 5.0


def test_era5_daily_sum_assigns_00utc_to_previous_day():
    t = pd.date_range("2012-06-01 01:00", "2012-06-03 00:00", freq="h")   # two full days
    da = xr.DataArray(np.ones(t.size), dims="time", coords={"time": t})
    out = units.daily_sum(da)
    assert list(out.values) == [24.0, 24.0]
    assert str(out.time.values[0])[:10] == "2012-06-01"


def test_era5land_daily_total():
    # 1 mm per hour accumulating from 00 UTC; 00 UTC value holds the previous day's total.
    t = pd.date_range("2012-06-01 00:00", "2012-06-03 00:00", freq="h")
    hour = t.hour.values
    acc = np.where(hour == 0, 24.0, hour.astype(float))
    da = xr.DataArray(acc, dims="time", coords={"time": t})
    out = units.era5land_daily_total(da)
    assert [str(x)[:10] for x in out.time.values] == ["2012-06-01", "2012-06-02"]
    assert list(out.values) == [24.0, 24.0]


# ---------------------------------------------------------------- climatology
def test_harmonic_climatology_recovers_seasonal_cycle():
    da = daily_series()
    phi = 2 * np.pi * clim.year_fraction(da.time)
    truth = 280 + 10 * np.cos(phi) + 3 * np.sin(2 * phi)
    rng = np.random.default_rng(0)
    da = truth + rng.normal(0, 1, da.size)
    coefs = clim.fit_harmonic_climatology(da, n_harmonics=3, period=("1991-01-01", "2020-12-31"))
    fitted = clim.evaluate_climatology(coefs, da.time)
    assert float(abs(fitted - truth).max()) < 0.15
    assert float(coefs.sel(harmonic="mean")) == pytest.approx(280, abs=0.05)


def test_anomalies_detrend_keeps_clim_period_centred():
    da = daily_series()
    years = (da.time - da.time[0]).astype(float) / (86400e9 * 365.25)
    da = 5 * np.cos(2 * np.pi * clim.year_fraction(da.time)) + 0.1 * years
    anom = clim.anomalies(da, n_harmonics=2, detrend=True, period=("1991-01-01", "2020-12-31"))
    assert float(abs(anom).max()) < 0.2
    assert float(anom.sel(time=slice("1991", "2020")).mean()) == pytest.approx(0, abs=0.02)


def test_running_daily_climatology_and_noleap():
    da = daily_series("1991-01-01", "2020-12-31")
    doy = clim.noleap_dayofyear(da.time)
    da = da + doy.astype(float)
    rc = clim.running_daily_climatology(da, window=31, period=("1991-01-01", "2020-12-31"))
    assert rc.sizes["dayofyear"] == 365
    assert float(rc.sel(dayofyear=180)) == pytest.approx(180, abs=0.2)
    assert int(doy.sel(time="2012-02-29")) == 59 and int(doy.sel(time="2012-12-31")) == 365
    back = clim.climatology_at(rc, da.time.sel(time=slice("2012-06-01", "2012-06-03")))
    assert back.sizes["time"] == 3


# ---------------------------------------------------------------- filters
def test_lanczos_weights_and_response():
    w = filters.lanczos_lowpass_weights(61, 1 / 10)
    assert w.size == 61 and w.sum() == pytest.approx(1.0)
    assert np.allclose(w, w[::-1])
    r = filters.response(w, np.array([1 / 30, 1 / 3]))
    assert r[0] > 0.95 and abs(r[1]) < 0.05


def test_lowpass_and_highpass_separate_periods():
    t = np.arange(400)
    slow, fast = np.sin(2 * np.pi * t / 30), np.sin(2 * np.pi * t / 3)
    da = xr.DataArray(slow + fast, dims="time",
                      coords={"time": pd.date_range("2012-01-01", periods=400)})
    lo = filters.lowpass(da, cutoff_days=10, window=61)
    hi = filters.highpass(da, cutoff_days=10, window=61)
    core = slice(40, 360)
    assert np.isnan(lo.values[:30]).all() and np.isnan(lo.values[-30:]).all()
    assert np.abs(lo.values[core] - slow[core]).max() < 0.08
    assert np.abs(hi.values[core] - fast[core]).max() < 0.08


# ---------------------------------------------------------------- masks
def test_below_ground_and_box_mean():
    level = xr.DataArray([1000.0, 850.0, 500.0], dims="level", coords={"level": [1000.0, 850.0, 500.0]})
    sp = xr.DataArray(90000.0)
    da = xr.ones_like(level)
    assert np.isnan(masking.mask_below_ground(da, sp).sel(level=1000.0))
    assert masking.mask_below_ground(da, sp).sel(level=850.0) == 1

    lat = np.arange(20.0, 61.0, 1.0)
    lon = np.arange(240.0, 300.0, 1.0)
    field = xr.DataArray(np.ones((lat.size, lon.size)), dims=("lat", "lon"),
                         coords={"lat": lat, "lon": lon})
    assert float(masking.box_mean(field, {"lat": [35, 50], "lon": [-100, -80]})) == pytest.approx(1.0)
    m = masking.box_mask(field.lat, field.lon, {"lat": [35, 50], "lon": [-100, -80]})
    assert int(m.sum()) == 16 * 21


def test_all_config_numbers_parse_as_numbers():
    """Guard against YAML 1.1 reading e.g. 6.371e6 as a string."""
    def walk(obj, path="constants"):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}")
        else:
            assert isinstance(obj, (int, float)), f"{path} = {obj!r} is not numeric"
    walk(load_config(use_local=False).constants)
