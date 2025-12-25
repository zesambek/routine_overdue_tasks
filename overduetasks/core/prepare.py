"""
Preparation steps for raw open-tasks data.
"""

from __future__ import annotations

import warnings
from typing import Dict
import re

import pandas as pd

from .columns import COLS


def _clean_column_name(name: object) -> str:
    return re.sub(r"\s+", " ", str(name)).strip()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map header variants to expected names and strip whitespace."""
    rename_map: Dict[str, str] = {}
    df = df.rename(columns={c: _clean_column_name(c) for c in df.columns})
    drop_cols = [
        c for c in df.columns
        if (not c) or re.match(r"^Unnamed: \d+(?:\.\d+)?$", str(c), flags=re.IGNORECASE)
    ]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    current = {c.lower().strip(): c for c in df.columns}

    def find(*aliases):
        for a in aliases:
            a_l = a.lower()
            if a_l in current:
                return current[a_l]
        return None

    canonical_map = {
        "work package id": "Work Package ID",
        "work package name": "Work Package Name",
    }
    for key, target in canonical_map.items():
        if key in current and current[key] != target:
            rename_map[current[key]] = target

    pairs = [
        (COLS.REG, find("aircraft registration", "registration", "ac reg", "reg")),
        (COLS.FLEET, find("fleet type", "fleet")),
        (COLS.DUE, find("due", "due date")),
        (COLS.WORK_TYPES, find("work type(s)", "work types", "work type")),
        (COLS.ORIGINATOR, find("originator", "raised by", "requestor")),
        (COLS.TASK_TYPE, find("task type", "type")),
        (COLS.TASK_STATUS, find("task status", "status")),
        (COLS.RUN_DATE, find("run date", "as of")),
        (COLS.TASK_NAME, find("task name", "name")),
        (COLS.TASK_NAME_1, find("task name.1", "task name 1", "task_name_1")),
    ]
    for target, src in pairs:
        if src and src != target:
            rename_map[src] = target

    out = df.rename(columns=rename_map)
    for c in out.columns:
        if out[c].dtype == "object":
            out[c] = out[c].astype(str).str.strip()
    return out


def _parse_due_column(df: pd.DataFrame) -> pd.DataFrame:
    """Parse Due into datetime; remove trailing timezone tokens like ' EAT'."""
    if COLS.DUE not in df.columns:
        df["__DueParsed__"] = pd.NaT
        return df
    raw = df[COLS.DUE].astype(str)
    cleaned = raw.str.replace(r"\s+[A-Z]{2,4}$", "", regex=True)
    parsed = pd.to_datetime(cleaned, format="%d-%b-%Y %H:%M", errors="coerce")
    if parsed.isna().any():
        # Quietly attempt a second pass for loose formats without spamming warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Could not infer format")
            parsed = parsed.fillna(
                pd.to_datetime(cleaned, errors="coerce", dayfirst=True, infer_datetime_format=True)
            )
    df["__DueParsed__"] = parsed
    return df


def _parse_run_date(df: pd.DataFrame) -> pd.DataFrame:
    """Parse Run Date into datetime64 if present."""
    if COLS.RUN_DATE not in df.columns:
        df["__RunDateParsed__"] = pd.NaT
        return df
    df["__RunDateParsed__"] = pd.to_datetime(df[COLS.RUN_DATE], errors="coerce", dayfirst=False)
    return df


def prepare_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_columns(df_raw.copy())
    df = df.drop_duplicates().reset_index(drop=True)
    df = _parse_due_column(df)
    df = _parse_run_date(df)
    return df


__all__ = ["_normalize_columns", "_parse_due_column", "_parse_run_date", "prepare_data"]
