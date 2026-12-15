"""Grid check on synthetic files with mixed domains, resolutions and levels."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fd_synoptic import config as config_mod
from fd_synoptic.config import load_config
from fd_synoptic.data import catalog, gridcheck, inputs

PL_ALL = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]


@pytest.fixture
def cfg(tmp_path):
    return load_config(use_local=False, overrides={"paths": {"data_root": str(tmp_path)}})


def write(cfg, product, var, lat, lon, levels=None, year=2012, month=6):
    """Tiny file in the new CDS layout (lat descending, lon as given)."""
    t = pd.date_range(f"{year}-{month:02d}-01", periods=1)
    dims, coords = ["valid_time"], {"valid_time": t}
    if levels is not None:
        dims.append("pressure_level"); coords["pressure_level"] = levels
    dims += ["latitude", "longitude"]
    coords.update(latitude=np.sort(lat)[::-1], longitude=lon)
    shape = [len(coords[d]) for d in dims]
    ds = xr.Dataset({var: (dims, np.zeros(shape, dtype="float32"))}, coords=coords)
    period = cfg.data_layout[product].get("file_period")
    p = (catalog.path_for(product, var, year, month, cfg=cfg) if period == "month"
         else catalog.path_for(product, var, year, cfg=cfg) if period == "year"
         else catalog.path_for(product, var, cfg=cfg))
    p.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(p)
    return p


def g(lat0, lat1, d, lon0=0.0, lon1=360.0):
    return np.arange(lat0, lat1 + d / 2, d), np.arange(lon0, lon1 - d / 2, d)


def by_var(checks):
    return {(c.product, c.var): c for c in checks}


def test_clean_inputs_pass(cfg):
    glat, glon = g(-90, 90, 1.0)
    nlat, nlon = g(-10, 90, 1.0)
    write(cfg, "era5_pl_daily", "u", glat, glon, PL_ALL)
    write(cfg, "era5_pl_daily", "v", glat, glon, PL_ALL)
    write(cfg, "era5_pl_daily", "z", nlat, nlon, PL_ALL)          # NH is fine for z
    write(cfg, "era5_sl_hourly", "t2m", nlat, nlon)
    text, n_err, n_warn = gridcheck.grid_report(gridcheck.check_grids(cfg))
    assert n_err == 0 and n_warn == 0, text
    assert "global" in text and "regional" in text


def test_problems_are_flagged(cfg):
    glat, glon = g(-90, 90, 1.0)
    nlat, nlon = g(0, 90, 1.0)
    write(cfg, "era5_pl_daily", "u", glat, glon, PL_ALL)
    write(cfg, "era5_pl_daily", "v", nlat, nlon, PL_ALL)                  # NH-only v
    write(cfg, "era5_pl_daily", "z", *g(-10, 90, 1.0), [500, 250])        # few levels
    write(cfg, "era5_pl_daily", "t", *g(-10, 90, 2.0), PL_ALL)            # 2-degree
    write(cfg, "era5_sl_hourly", "ttr", *g(-10, 90, 1.0))                 # wants -30
    write(cfg, "era5_sl_hourly", "sp", np.arange(-10, 90.1, 1.0),
          np.arange(0.5, 360, 1.0))                                        # off lattice
    c = by_var(gridcheck.check_grids(cfg))
    assert not c[("era5_pl_daily", "u")].errors
    assert any("global grid" in e for e in c[("era5_pl_daily", "v")].errors)
    assert any("southern limit" in w for w in c[("era5_pl_daily", "v")].warnings)
    assert any("missing levels" in w for w in c[("era5_pl_daily", "z")].warnings)
    assert any("grid spacing 2x2" in e for e in c[("era5_pl_daily", "t")].errors)
    assert any("-30" in w for w in c[("era5_sl_hourly", "ttr")].warnings)
    assert any("lattice" in w for w in c[("era5_sl_hourly", "sp")].warnings)


def test_global_file_missing_required_levels(cfg):
    glat, glon = g(-90, 90, 1.0)
    write(cfg, "era5_pl_daily", "u", glat, glon, [850, 500])
    c = by_var(gridcheck.check_grids(cfg))[("era5_pl_daily", "u")]
    assert any("missing global levels [200, 250]" in e for e in c.errors)


def test_files_of_one_variable_disagree(cfg):
    write(cfg, "era5_sl_hourly", "t2m", *g(-10, 90, 1.0), month=6)
    write(cfg, "era5_sl_hourly", "t2m", *g(0, 90, 1.0), month=7)
    c = by_var(gridcheck.check_grids(cfg))[("era5_sl_hourly", "t2m")]
    assert any("differs between" in w for w in c.warnings)


def test_configured_resolution_wins(tmp_path):
    cfg = load_config(use_local=False, overrides={"paths": {"data_root": str(tmp_path)},
                                                  "grid_check": {"resolution": 0.25}})
    write(cfg, "era5_sl_hourly", "t2m", *g(-10, 90, 1.0))
    c = by_var(gridcheck.check_grids(cfg))[("era5_sl_hourly", "t2m")]
    assert any("0.25x0.25" in e and "config" in e for e in c.errors)


def test_cli_strict_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FD_DATA_ROOT", str(tmp_path))
    config_mod.get_config.cache_clear()
    try:
        cfg = config_mod.get_config()
        write(cfg, "era5_pl_daily", "u", *g(0, 90, 1.0), PL_ALL)          # regional u -> error
        assert inputs.main(["--strict"]) == 1
        assert inputs.main([]) == 0
        out = capsys.readouterr().out
        assert "ERROR" in out and "Grid check" in out
    finally:
        config_mod.get_config.cache_clear()
