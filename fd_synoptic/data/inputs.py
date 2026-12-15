"""List required inputs, create the data folders, and report what is present.

    python -m fd_synoptic.data.inputs              # report presence + grid check
    python -m fd_synoptic.data.inputs --make-dirs  # create folders under the data root first
    python -m fd_synoptic.data.inputs --strict     # exit 1 if the grid check finds errors
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from fd_synoptic.config import get_config
from fd_synoptic.data import catalog


def required(cfg=None):
    """Yield (product, var, spec) for every configured input."""
    cfg = cfg or get_config()
    for product, variables in cfg.inputs.items():
        for var, spec in variables.items():
            yield product, var, spec


def folder_for(product: str, var: str, cfg=None) -> Path:
    cfg = cfg or get_config()
    tmpl = cfg.data_layout[product]["template"]
    return (catalog.data_root(cfg) / tmpl.format(var=var, yyyy="0000", mm="00")).parent


def make_dirs(cfg=None) -> list[Path]:
    """Create every input folder (and the processed daily surface folders)."""
    cfg = cfg or get_config()
    made = []
    for product, var, _ in required(cfg):
        dirs = [folder_for(product, var, cfg)]
        if product == "era5_sl_hourly":
            dirs.append(folder_for("era5_sl_daily", var, cfg))
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            made.append(d)
    for var in ("vo", "d"):
        d = folder_for("era5_pl_daily_derived", var, cfg)
        d.mkdir(parents=True, exist_ok=True)
        made.append(d)
    return made


def _periods(paths: list[Path]) -> str:
    stamps = sorted({m.group(1) for p in paths if (m := re.search(r"_(\d{4,6})\.nc$", p.name))})
    if not stamps:
        return ""
    return stamps[0] if len(stamps) == 1 else f"{stamps[0]}..{stamps[-1]} ({len(stamps)} files)"


def status(cfg=None) -> list[dict]:
    cfg = cfg or get_config()
    rows = []
    for product, var, spec in required(cfg):
        if cfg.data_layout[product].get("file_period") == "none":
            path = catalog.path_for(product, var, cfg=cfg)
            found = [path] if path.exists() else []
        else:
            found = catalog.available(product, var, cfg=cfg)
        levels = spec.get("levels", "") if hasattr(spec, "get") else ""
        rows.append({"product": product, "var": var,
                     "levels": ",".join(map(str, levels)) if isinstance(levels, list) else str(levels),
                     "found": _periods(found) or ("yes" if found else "MISSING"),
                     "use": spec.get("use", "") if hasattr(spec, "get") else "",
                     "path": str(catalog.path_for(product, var, 2012, 6, cfg=cfg)
                                 if cfg.data_layout[product].get("file_period") == "month"
                                 else catalog.path_for(product, var, 2012, cfg=cfg)
                                 if cfg.data_layout[product].get("file_period") == "year"
                                 else catalog.path_for(product, var, cfg=cfg))})
    return rows


def report(cfg=None, show_paths: bool = False) -> str:
    cfg = cfg or get_config()
    rows = status(cfg)
    lines = [f"Data root: {catalog.data_root(cfg)}", ""]
    product = None
    for r in rows:
        if r["product"] != product:
            product = r["product"]
            lines += ["", f"[{product}]  {cfg.data_layout[product]['template']}"]
        lev = f"[{r['levels']}]" if r["levels"] else ""
        lines.append(f"  {r['var']:<6} {lev:<12} {r['found']:<28} {r['use']}")
        if show_paths:
            lines.append(f"         e.g. {r['path']}")
    missing = sum(r["found"] == "MISSING" for r in rows)
    lines += ["", f"{len(rows) - missing}/{len(rows)} inputs present"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--make-dirs", action="store_true", help="create the input folders first")
    ap.add_argument("--paths", action="store_true", help="show an example file path per input")
    ap.add_argument("--no-grid", action="store_true", help="skip the grid check")
    ap.add_argument("--strict", action="store_true", help="exit 1 if the grid check has errors")
    args = ap.parse_args(argv)
    if args.make_dirs:
        n = len(make_dirs())
        print(f"Created/verified {n} folders.")
    print(report(show_paths=args.paths))
    if args.no_grid:
        return 0
    from fd_synoptic.data.gridcheck import check_grids, grid_report

    text, n_err, _ = grid_report(check_grids())
    print("\n" + text)
    return 1 if (args.strict and n_err) else 0


if __name__ == "__main__":
    sys.exit(main())
