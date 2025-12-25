"""
Feature engineering utilities for overdue tasks.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .columns import COLS


def _classify_task_name(name: str) -> str:
    """
    Map Task Name to categories per instruction.
    Matching is case-insensitive and searches anywhere in the string.
    """
    if not isinstance(name, str) or not name.strip():
        return "Other"
    s = name.upper()
    if re.search(r"ECM-", s):
        return "ECM"
    if re.search(r"-AWL-", s):
        return "AWL"
    if re.search(r"(?:^|[^A-Z])CCMR-|CMR-", s):
        return "CMR"
    if re.search(r"M000", s):
        return "HTC"
    if re.search(r"-AD\b", s):
        return "AD"
    if re.search(r"-SB\b", s):
        return "SB"
    if re.search(r"\bALI-", s):
        return "ALI"
    if re.search(r"-AOT\b", s):
        return "AOT"
    return "Other"


def _calculate_days_past_due(due: pd.Series, today: pd.Timestamp | None = None) -> pd.Series:
    """Return non-negative days past due; rows without due date default to 0."""
    if due.empty:
        return pd.Series(dtype="Int64")
    today = (today or pd.Timestamp.today()).normalize()
    delta = (today - due).dt.days
    delta = delta.where(delta > 0, other=0)
    return delta.astype("Int64")


AGING_BINS = [-1, 0, 7, 30, 90, 180, 365, 730, np.inf]
AGING_LABELS = [
    "Due today",
    "1-7 days",
    "8-30 days",
    "31-90 days",
    "91-180 days",
    "181-365 days",
    "366-730 days",
    "731+ days",
]


def _assign_aging_bucket(days: pd.Series) -> pd.Series:
    if days.empty:
        return pd.Series(dtype="string")
    return pd.cut(
        days.fillna(0),
        bins=AGING_BINS,
        labels=AGING_LABELS,
        include_lowest=True,
        right=True,
    ).astype("string")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    if COLS.TASK_NAME not in df.columns:
        df[COLS.TASK_NAME] = df.get(COLS.TASK_NAME_1, "")
    df["Task Category"] = df[COLS.TASK_NAME].apply(_classify_task_name)

    due_date = df.get("__DueParsed__", pd.Series(pd.NaT, index=df.index))
    run_date = df.get("__RunDateParsed__", pd.Series(pd.NaT, index=df.index))
    df["Due Date"] = due_date
    df["Run Date Parsed"] = run_date
    df["Days Past Due"] = _calculate_days_past_due(due_date)
    df["Aging Bucket"] = _assign_aging_bucket(df["Days Past Due"])
    df["Due Month"] = due_date.dt.to_period("M").astype("string")
    df["Due Week"] = due_date.dt.to_period("W-SUN").astype("string")

    if "Task Priority" in df.columns:
        priority_order = ["CRITICAL", "URGENT", "HIGH", "MAND", "ROUTINE", "LOW"]
        pri_type = pd.CategoricalDtype(priority_order, ordered=True)
        df["Task Priority"] = df["Task Priority"].astype(str).str.upper()
        df["Task Priority (Ordered)"] = df["Task Priority"].astype(pri_type)

    return df


__all__ = [
    "_classify_task_name",
    "_calculate_days_past_due",
    "AGING_BINS",
    "AGING_LABELS",
    "_assign_aging_bucket",
    "engineer_features",
]
