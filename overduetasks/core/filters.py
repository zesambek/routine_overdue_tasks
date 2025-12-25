"""
Business filters for the overdue tasks analysis pipeline.
"""

from __future__ import annotations

import re

import pandas as pd

from .columns import COLS


def _drop_line_lwr_only(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where Work Type(s) contains ONLY tokens in {"LINE", "-LWR-", "LWR"}.
    Split by / , ; | and ignore spaces. Keeps rows with any additional types.
    """
    if COLS.WORK_TYPES not in df.columns:
        return df

    def _is_only_line_or_lwr(v: str) -> bool:
        if v is None:
            return False
        s = str(v).upper().strip()
        if not s:
            return False
        tokens = re.split(r"[|/,;]+", s)
        tokens = [t.strip() for t in tokens if t.strip()]
        allowed = {"LINE", "-LWR-", "LWR"}
        return len(tokens) >= 1 and set(tokens).issubset(allowed)

    return df[~df[COLS.WORK_TYPES].apply(_is_only_line_or_lwr)].copy()


def _drop_lwr_in_taskname(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where Task Name contains the pattern '-LWR-' anywhere.
    We check both Task Name columns (Task Name, Task Name.1) if present.
    """
    name_a = df.get(COLS.TASK_NAME, pd.Series("", index=df.index)).astype(str)
    name_b = df.get(COLS.TASK_NAME_1, pd.Series("", index=df.index)).astype(str)
    any_name = (name_a.str.upper() + " " + name_b.str.upper())
    drop_mask = any_name.str.contains(r"-\s*LWR\s*-", regex=True, na=False)
    return df[~drop_mask].copy()


def apply_business_filters(df: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Apply all pre-analysis filters:
      1) Remove rows that are purely LINE/LWR work types.
      2) Remove rows whose task name indicates LWR content (-LWR-).
      3) Mark rows as Overdue based on Due < today.
    """
    if df.empty:
        return df
    df = _drop_line_lwr_only(df)
    df = _drop_lwr_in_taskname(df)
    today = today or pd.Timestamp.today().normalize()
    due_series = df.get("__DueParsed__")
    if not isinstance(due_series, pd.Series):
        due_series = pd.Series(pd.NaT, index=df.index)
    df["Overdue"] = due_series.lt(today)
    return df


__all__ = ["_drop_line_lwr_only", "_drop_lwr_in_taskname", "apply_business_filters"]
