"""Configuration loader combining YAML settings with environment overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem paths for data, models, and reports."""

    root: Path
    raw_data_dir: Path
    interim_dir: Path
    processed_dir: Path
    reports_dir: Path
    models_dir: Path


def get_project_root() -> Path:
    """Return the repository root directory (parent of src/)."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config and resolve environment-variable overrides."""
    root = get_project_root()
    load_dotenv(root / ".env")

    cfg_file = Path(config_path) if config_path else root / "configs" / "config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file

    with cfg_file.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    # Allow RAW_DATA_DIR in .env to point outside the repo (no data duplication needed)
    env_raw = os.getenv("RAW_DATA_DIR", "").strip()
    if env_raw:
        cfg["paths"]["raw_data_dir"] = env_raw

    return cfg


def resolve_paths(cfg: dict[str, Any]) -> ProjectPaths:
    """Convert config path strings into absolute Path objects."""
    root = get_project_root()

    def _abs(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (root / path).resolve()

    paths_cfg = cfg["paths"]
    return ProjectPaths(
        root=root,
        raw_data_dir=_abs(paths_cfg["raw_data_dir"]),
        interim_dir=_abs(paths_cfg["interim_dir"]),
        processed_dir=_abs(paths_cfg["processed_dir"]),
        reports_dir=_abs(paths_cfg["reports_dir"]),
        models_dir=_abs(paths_cfg["models_dir"]),
    )
