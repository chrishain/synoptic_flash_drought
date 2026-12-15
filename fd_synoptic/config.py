"""Configuration loading.

``load_config()`` reads ``config/default.yaml`` and deep-merges ``config/local.yaml``
(if present) and any explicit overrides on top. Relative paths under ``paths`` are
resolved against the repo root.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"


class Config(dict):
    """dict with attribute access (``cfg.filters.lanczos_window``)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as err:
            raise AttributeError(key) from err

    @classmethod
    def wrap(cls, obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return cls({k: cls.wrap(v) for k, v in obj.items()})
        if isinstance(obj, list):
            return [cls.wrap(v) for v in obj]
        return obj


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Return ``base`` updated recursively with ``override`` (neither is modified)."""
    out = copy.deepcopy(dict(base))
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def load_config(
    path: str | Path | None = None,
    overrides: Mapping | None = None,
    use_local: bool = True,
) -> Config:
    """Load the default config, then local.yaml, then ``overrides``."""
    cfg = _read_yaml(Path(path) if path else CONFIG_DIR / "default.yaml")
    local = CONFIG_DIR / "local.yaml"
    if use_local and path is None and local.exists():
        cfg = deep_merge(cfg, _read_yaml(local))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    env_root = os.environ.get("FD_DATA_ROOT")
    if env_root:
        cfg.setdefault("paths", {})["data_root"] = env_root
    for key, val in cfg.get("paths", {}).items():
        p = Path(val).expanduser()
        cfg["paths"][key] = str(p if p.is_absolute() else REPO_ROOT / p)
    return Config.wrap(cfg)


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Cached default config, for use as a function default."""
    return load_config()


def get_constants() -> Config:
    return get_config().constants
