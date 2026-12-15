# fd_synoptic

ERA5 diagnostics of the atmospheric drivers of growing-season flash drought (central and
eastern US). Build plan: *Flash drought synoptic climatology diagnostics build plan.md*.
The inventory and land-feedback modules are deferred; this repo currently targets the
atmospheric products only.

## Environment

```bash
conda activate fd_synoptic
python -m pytest
```

`windspharm` (spherical harmonics for vorticity/divergence, psi/chi, Helmholtz split) is in
the env. If the Anaconda `defaults` channel rate-limits, install from conda-forge only:
`conda install -n fd_synoptic --override-channels -c conda-forge windspharm`.

## Configuration

`config/default.yaml` holds every path template, period, region box, filter setting,
threshold and physical constant. Data are not in git. On each machine, point at the data
root with an environment variable:

```bash
export FD_DATA_ROOT=/path/to/fd_data
```

or in `config/local.yaml` (git-ignored, deep-merged on top of the defaults):

```yaml
paths:
  data_root: /path/to/fd_data
```

## Data layout

Code finds files only through `fd_synoptic.data.catalog` using the templates in
`data_layout`. One variable per file, CDS short names (`{var}`):

```
$FD_DATA_ROOT/
  era5/
    pl_daily/{var}/era5_pl_{var}_00z_{yyyy}{mm}.nc        # pressure levels, 00 UTC daily, monthly files
    sl_hourly/{var}/era5_sfc_{var}_all_{yyyy}{mm}.nc      # single levels, hourly, monthly files
    invariant/era5_invariant_{var}.nc                     # z (orography), lsm: one file each
  era5_land/hourly/{var}/era5land_hourly_{var}_{yyyy}{mm}.nc   # deferred
  indices/{name}.txt                                      # bsiso, omi, nino34, pna, nao
  processed/era5/sl_daily/{var}/era5_sl_daily_{var}_{yyyy}.nc  # made by data.preprocess
  processed/era5/pl_daily/{vo,d}/era5_pl_daily_{var}_{yyyy}.nc # vorticity/divergence from u, v
```

Check what is present and whether the grids are usable:

```bash
python -m fd_synoptic.data.inputs            # presence + grid check (add --strict to fail on errors)
```

Domains may differ between inputs (e.g. Northern Hemisphere vs global), but grid spacing
must match everywhere. u and v at 200/250 hPa must be global (psi/chi, divergent wind,
Rossby wave source). Requirements are in config `inputs` and `grid_check`.

Make the daily single-level files from the hourly ones:

```python
from fd_synoptic.data.preprocess import surface_to_daily_all
surface_to_daily_all(["t2m", "d2m", "msl", "ttr", "tp"], range(2010, 2014))
```

Vorticity and divergence are not downloaded; they are computed from daily u, v
(`derived.kinematics`). `derived.kinematics_method: auto` uses spherical harmonics
(windspharm) on complete global grids and finite differences on regional grids. On a 1°
grid the spectral error is ~1e-5 vs ~1e-3 for finite differences; windspharm works in
float32.

```python
from fd_synoptic.data.preprocess import pl_vorticity_divergence
pl_vorticity_divergence(2012)          # levels from config levels.vort_div
```

Accumulated variables (`accumulated_variables` in config) are aggregated 01 UTC..00 UTC(+1).
To build a year, the previous December and next January files are read too if present, and
only complete days (24 hourly stamps) are written; incomplete edge days are left out, not NaN.

**Mixed sources.** Each surface file is checked on reading. Files in NCAR RDA forecast layout
(`forecast_initial_time` x `forecast_hour`, months running 06 UTC to 06 UTC) are flattened to
hourly valid time; other files are read as they are, so variables can come from different
sources. Whether RDA values are one-hour amounts or running totals since the forecast start is
detected per file (`forecast_layout.accumulation: auto`) and recorded in the
`forecast_accumulation` attribute; force it per variable with `forecast_layout.per_variable`.

Write exponents with a sign in YAML (`6.371e+6`, not `6.371e6`); PyYAML reads the latter as a
string. A test guards the constants block.

## Layout and status

| Package | Tier | Contents | Status |
| --- | --- | --- | --- |
| `data/` | 0 | `catalog` (file lookup), `inputs` + `gridcheck` (input checker), `preprocess` (hourly → daily surface), `io` (open + normalize CDS files), `forecast_layout` (NCAR RDA init x lead files → hourly), `units` (accumulations, signs, OLR, ERA5-Land de-accumulation), `climatology` (harmonic climatology, anomalies, detrend, running basic state), `filters` (Lanczos), `masking` | implemented, tested |
| `derived/` | 1 | implemented, tested: `kinematics` (d/dx, d/dy, vorticity, divergence, f), `streamfunction` (psi/chi, Helmholtz split), `spharm` (windspharm adapter); stubs: thickness, static stability, VPD, IVT, FAO-56 E0 | stubs |
| `waves/` | 2 | Hovmöller, RWP envelope, Takaya–Nakamura flux, Ks, ridge index/episodes, Rossby wave source | stubs |
| `budgets/` | 3 | 1000–500 hPa heat budget (Q1 residual), column moisture budget, E-vectors | stubs |
| `tropics/`, `southeast/` | 4 | BSISO/OMI readers, pattern projection; Bermuda High, MDR shear, steering flow | stubs |
| `composite/`, `attribution/` | 5 | lagged composites, bootstrap + FDR; SOM/k-means typing | stubs |
| `inventory/`, `land/` | — | flash drought inventory, land feedback | deferred |

## Conventions

* Dims `time`, `level` (hPa), `lat` (ascending), `lon` (0–360). `data.io.normalize` handles
  both the old and new CDS netCDF layouts.
* ERA5 accumulations are per hour and downward-positive; the daily single-level files store
  the mean per-hour accumulation.
* Pressure-level data are **00 UTC snapshots** (one per day; about 7 pm CDT over the central
  US). Single-level data are daily means of 24 hourly values. Both are stamped 00 UTC of
  day D, but the snapshot is the *start* of that UTC day while the daily mean covers all of
  it.
* Wave diagnostics (Hovmöller, RWP envelope, T–N flux, Ks, ridge index) use low-pass-filtered
  fields, so a once-daily snapshot is adequate for them.
* The heat budget built from snapshots uses 00 UTC advection/subsidence terms and a
  day-to-day tendency; its Q1 residual includes the evening-sampling mismatch as well as
  diabatic heating and analysis increments. ω500 composites are evening values.
* ERA5-Land accumulates from 00 UTC: use `units.era5land_daily_total`, never a sum or mean.
* Every function takes and returns xarray objects with `units` in attrs.
