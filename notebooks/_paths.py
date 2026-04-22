"""Shared path discovery for notebooks.

Notebooks import this module to avoid hard-coded absolute paths.
Resolution order:
  1. Environment variables (H1B_PROJECT_DIR, H1B_STAGED_PARQUET)
  2. Auto-detect project root by walking up from the notebook cwd until
     we find the `artifacts` folder or the git root.
  3. Sensible local defaults.
"""
from __future__ import annotations

import os
from pathlib import Path


def _detect_project_dir() -> Path:
    env = os.environ.get("H1B_PROJECT_DIR")
    if env:
        return Path(env).resolve()
    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "app.py").exists() and (candidate / "notebooks").exists():
            return candidate
    # fallback: assume we are in notebooks/
    return cwd.parent if cwd.name == "notebooks" else cwd


PROJECT_DIR: Path = _detect_project_dir()
ARTIFACTS_DIR: Path = PROJECT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
(ARTIFACTS_DIR / "marts").mkdir(parents=True, exist_ok=True)

# Staged per-file parquets (produced by notebook 03).
STAGED_PARQUET_DIR: Path = Path(
    os.environ.get("H1B_STAGED_PARQUET", r"D:\H1B_data_stage\parquet")
).resolve()

# Canonical artifact paths
MASTER_CLEAN_PARQUET = ARTIFACTS_DIR / "h1b_master_clean.parquet"
MASTER_NORMALIZED_PARQUET = ARTIFACTS_DIR / "h1b_master_normalized.parquet"
FINAL_NORMALIZED_PARQUET = ARTIFACTS_DIR / "final_h1b_data_normalized.parquet"
EMBEDDING_LOOKUP_PARQUET = ARTIFACTS_DIR / "role_embedding_lookup.parquet"
MARTS_DIR = ARTIFACTS_DIR / "marts"


def as_duck(path: Path) -> str:
    """Return a forward-slash string suitable for DuckDB SQL literals."""
    return str(path).replace("\\", "/")


def staged_parquet_glob() -> str:
    return as_duck(STAGED_PARQUET_DIR / "*.parquet")


def describe() -> None:
    print(f"PROJECT_DIR          = {PROJECT_DIR}")
    print(f"ARTIFACTS_DIR        = {ARTIFACTS_DIR}")
    print(f"STAGED_PARQUET_DIR   = {STAGED_PARQUET_DIR}")
    if STAGED_PARQUET_DIR.exists():
        files = sorted(STAGED_PARQUET_DIR.glob("*.parquet"))
        print(f"Staged parquet files : {len(files)}")
    else:
        print("Staged parquet folder not found!")
