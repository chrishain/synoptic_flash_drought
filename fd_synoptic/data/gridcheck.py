"""Inspect the grids of the input files and flag problems.

Reads coordinates only (no data). Checks, per input variable:

* ERROR  grid spacing differs from the rest of the inputs (fields would not line up)
* ERROR  a variable with ``global_levels`` is not on a complete global grid, or lacks
         those levels (psi/chi, Helmholtz split and Rossby wave source need them)
* WARN   files of the same variable have different grids
* WARN   grid points are off the regular lattice (e.g. 0.3 instead of 0.25 multiples)
* WARN   pressure levels in ``min_levels`` are missing
* WARN   southern limit is north of ``lat_min`` (or ``grid_check.default_lat_min``)

Requirements live in config ``inputs`` and ``grid_check``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

from fd_synoptic.config import get_config
from fd_synoptic.data import catalog
from fd_synoptic.data.io import normalize
from fd_synoptic.derived.spharm import is_global_grid


@dataclass
class GridInfo:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    dlat: float
    dlon: float
    nlat: int
    nlon: int
    levels: tuple | None
    is_global: bool
    on_lattice: bool

    def key(self):
        return (round(self.lat_min, 4), round(self.lat_max, 4), round(self.lon_min, 4),
                round(self.lon_max, 4), round(self.dlat, 6), round(self.dlon, 6), self.levels)

    def summary(self) -> str:
        res = f"{self.dlat:g}°" if np.isclose(self.dlat, self.dlon) else f"{self.dlat:g}x{self.dlon:g}°"
        lev = f"  {len(self.levels)} lev" if self.levels else ""
        scope = "global" if self.is_global else "regional"
        return (f"lat {self.lat_min:g}..{self.lat_max:g}  lon {self.lon_min:g}..{self.lon_max:g}"
                f"  {res}{lev}  {scope}")


@dataclass
class VarCheck:
    product: str
    var: str
    files: list[Path]
    info: GridInfo | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _spacing(x: np.ndarray) -> float:
    return float(np.median(np.abs(np.diff(x)))) if x.size > 1 else float("nan")


def _on_lattice(x: np.ndarray, d: float, tol: float) -> bool:
    if not np.isfinite(d) or d == 0:
        return True
    r = np.mod(x / d, 1.0)
    return bool(np.all((r < tol / d) | (r > 1 - tol / d)))


def grid_info(path: Path, cfg=None) -> GridInfo:
    """Grid description of one file (coordinates only)."""
    cfg = cfg or get_config()
    tol = cfg.grid_check.tolerance_deg
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = normalize(ds, cfg)
        lat = np.asarray(ds["lat"], dtype=float)
        lon = np.asarray(ds["lon"], dtype=float)
        levels = tuple(float(x) for x in ds["level"].values) if "level" in ds.coords else None
    dlat, dlon = _spacing(lat), _spacing(lon)
    probe = xr.DataArray(np.zeros((lat.size, lon.size)), dims=("lat", "lon"),
                         coords={"lat": lat, "lon": lon})
    return GridInfo(lat_min=float(lat.min()), lat_max=float(lat.max()),
                    lon_min=float(lon.min()), lon_max=float(lon.max()),
                    dlat=dlat, dlon=dlon, nlat=lat.size, nlon=lon.size, levels=levels,
                    is_global=is_global_grid(probe),
                    on_lattice=_on_lattice(lat, dlat, tol) and _on_lattice(lon, dlon, tol))


def _files_for(product: str, var: str, cfg) -> list[Path]:
    if cfg.data_layout[product].get("file_period") == "none":
        p = catalog.path_for(product, var, cfg=cfg)
        return [p] if p.exists() else []
    return catalog.available(product, var, cfg=cfg)


def check_grids(cfg=None) -> list[VarCheck]:
    """Inspect every present gridded input and attach errors/warnings."""
    cfg = cfg or get_config()
    gc = cfg.grid_check
    checks: list[VarCheck] = []
    for product, variables in cfg.inputs.items():
        if product == "indices":
            continue
        for var, spec in variables.items():
            files = _files_for(product, var, cfg)
            vc = VarCheck(product, var, files)
            checks.append(vc)
            if not files:
                continue
            try:
                infos = [grid_info(f, cfg) for f in files]
            except Exception as err:          # unreadable file: report, keep going
                vc.errors.append(f"cannot read grid: {type(err).__name__}: {err}")
                continue
            vc.info = infos[0]
            if len({i.key() for i in infos}) > 1:
                vc.warnings.append(f"grid differs between its {len(files)} files")
            _check_var(vc, spec, gc)

    # resolution must agree across all inputs
    present = [c for c in checks if c.info is not None]
    if present:
        if gc.resolution is not None:
            expected = (float(gc.resolution), float(gc.resolution))
            source = "config grid_check.resolution"
        else:
            expected = Counter((round(c.info.dlat, 6), round(c.info.dlon, 6))
                               for c in present).most_common(1)[0][0]
            source = "most common among inputs"
        for c in present:
            got = (round(c.info.dlat, 6), round(c.info.dlon, 6))
            if not np.allclose(got, expected, atol=gc.tolerance_deg):
                c.errors.append(f"grid spacing {got[0]:g}x{got[1]:g}° differs from "
                                f"{expected[0]:g}x{expected[1]:g}° ({source}); fields will not "
                                "line up point for point")
    return checks


def _check_var(vc: VarCheck, spec, gc) -> None:
    info = vc.info
    get = spec.get if hasattr(spec, "get") else (lambda k, d=None: d)
    if not info.on_lattice:
        vc.warnings.append("grid points are off the regular lattice")
    glevels = get("global_levels")
    if glevels:
        if not info.is_global:
            vc.errors.append(
                f"needs a complete global grid at {list(glevels)} hPa (psi/chi, divergent wind, "
                "Rossby wave source); this file is regional")
        if info.levels is not None:
            missing = [lv for lv in glevels if not np.isclose(info.levels, lv).any()]
            if missing:
                vc.errors.append(f"missing global levels {missing} hPa")
    min_levels = get("min_levels")
    if min_levels and info.levels is not None:
        missing = [lv for lv in min_levels if not np.isclose(info.levels, lv).any()]
        if missing:
            vc.warnings.append(f"missing levels {missing} hPa")
    lat_min = get("lat_min", gc.default_lat_min)
    if lat_min is not None and info.lat_min > lat_min + gc.tolerance_deg and not info.is_global:
        vc.warnings.append(f"southern limit {info.lat_min:g}° is north of the recommended "
                           f"{lat_min:g}°")


def grid_report(checks: list[VarCheck]) -> tuple[str, int, int]:
    """Text report; returns (text, n_errors, n_warnings)."""
    lines, n_err, n_warn = ["Grid check"], 0, 0
    product = None
    for c in checks:
        if c.info is None and not c.errors:
            continue
        if c.product != product:
            product = c.product
            lines.append(f"  [{product}]")
        lines.append(f"    {c.var:<6} {c.info.summary() if c.info else ''}")
        for e in c.errors:
            lines.append(f"           ERROR {e}")
        for w in c.warnings:
            lines.append(f"           WARN  {w}")
        n_err += len(c.errors)
        n_warn += len(c.warnings)
    if len(lines) == 1:
        lines.append("  (no input files present yet)")
    lines.append(f"  {n_err} error(s), {n_warn} warning(s)")
    return "\n".join(lines), n_err, n_warn
