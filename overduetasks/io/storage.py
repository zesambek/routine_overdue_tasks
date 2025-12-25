"""
Shared data layer for both apps (Scraper & Analysis).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import re

# Storage directory (relative to project root)
SHARED_DIR = Path("data/shared")
SHARED_DIR.mkdir(parents=True, exist_ok=True)

# In-memory cache (only valid for the current Python process)
_MEMORY_CACHE: dict[str, pd.DataFrame] = {}


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _normalize_for_storage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize columns and order to a consistent schema before persisting.
    Drops unnamed columns and trims/standardizes header whitespace.
    """
    if df is None or df.empty:
        return df

    canonical_order = [
        "Aircraft Registration",
        "Fleet Type",
        "Assigned Engineer ID",
        "Run Date",
        "Task Name",
        "Task ID",
        "Config Position",
        "Must Be Removed",
        "Due",
        "Next Shop Visit",
        "Inventory",
        "Task Status",
        "Task Type",
        "Work Type(s)",
        "Originator",
        "Task Priority",
        "Schedule Priority",
        "ETOPS Significant",
        "Work Package Name",
        "Work Package ID",
        "Work Package No",
    ]

    out = df.rename(columns={c: re.sub(r"\s+", " ", str(c)).strip() for c in df.columns}).copy()

    drop_cols = [c for c in out.columns if not c or str(c).lower().startswith("unnamed:")]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    col_map = {
        "work package id": "Work Package ID",
        "work package name": "Work Package Name",
    }
    renamed = {}
    for c in out.columns:
        key = str(c).strip().lower()
        if key in col_map and c != col_map[key]:
            renamed[c] = col_map[key]
    if renamed:
        out = out.rename(columns=renamed)

    ordered_cols = [c for c in canonical_order if c in out.columns]
    ordered_cols.extend([c for c in out.columns if c not in ordered_cols])
    return out.loc[:, ordered_cols]


def _latest_csv_path() -> Path:
    return SHARED_DIR / "open_tasks_latest.csv"


def save_dataframe(df: pd.DataFrame, base_name: str = "open_tasks") -> Path:
    """
    Persist the DataFrame to disk (timestamped CSV) and update the 'latest' pointer.
    Also store it in the in-memory cache for immediate reuse by the analysis app.
    Returns the path to the timestamped CSV.
    """
    if df is None or df.empty:
        raise ValueError("save_dataframe: DataFrame is empty or None.")

    df = _normalize_for_storage(df)

    ts_path = SHARED_DIR / f"{base_name}_{_timestamp()}.csv"
    df.to_csv(ts_path, index=False)

    latest = _latest_csv_path()
    df.to_csv(latest, index=False)

    _MEMORY_CACHE["latest"] = df.copy()
    return ts_path


def has_memory_cache() -> bool:
    return "latest" in _MEMORY_CACHE and isinstance(_MEMORY_CACHE["latest"], pd.DataFrame)


def get_cached_dataframe() -> Optional[pd.DataFrame]:
    return _MEMORY_CACHE["latest"].copy() if has_memory_cache() else None


def load_latest_from_disk() -> Optional[pd.DataFrame]:
    p = _latest_csv_path()
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = _normalize_for_storage(df)
    _MEMORY_CACHE["latest"] = df.copy()
    return df


def load_dataframe(prefer_memory: bool = True) -> Optional[pd.DataFrame]:
    """
    Primary accessor for the analysis app:
      - If prefer_memory and cache present -> return it
      - Otherwise, attempt to read the 'latest' CSV from disk
    """
    if prefer_memory and has_memory_cache():
        cached = get_cached_dataframe()
        return _normalize_for_storage(cached) if cached is not None else None
    return load_latest_from_disk()


__all__ = [
    "SHARED_DIR",
    "save_dataframe",
    "_normalize_for_storage",
    "has_memory_cache",
    "get_cached_dataframe",
    "load_latest_from_disk",
    "load_dataframe",
]
