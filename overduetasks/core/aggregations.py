"""
Aggregation views for overdue tasks analytics.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .columns import COLS
from .features import AGING_LABELS


@dataclass
class Views:
    overdue_by_originator: pd.DataFrame
    overdue_by_tasktype: pd.DataFrame
    overdue_by_taskstatus: pd.DataFrame
    overdue_by_fleet_reg: pd.DataFrame
    overdue_by_task_category: pd.DataFrame
    overdue_by_aging_bucket: pd.DataFrame
    overdue_by_priority: pd.DataFrame
    overdue_trend_by_month: pd.DataFrame


def _fill_others(series: pd.Series) -> pd.Series:
    return (
        series.replace({None: "Others"})
        .fillna("Others")
        .replace({"nan": "Others", "NaN": "Others", "None": "Others"})
    )


def build_aggregations(df: pd.DataFrame) -> Views:
    overdue_mask = df["Overdue"] == True if "Overdue" in df.columns else pd.Series(False, index=df.index)
    fleet_series = df.get(COLS.FLEET)
    if isinstance(fleet_series, pd.Series):
        fleet_mask = fleet_series.notna()
    else:
        fleet_mask = pd.Series(True, index=df.index)
    dfo = df[overdue_mask & fleet_mask].copy()

    if COLS.ORIGINATOR in dfo.columns:
        dfo[COLS.ORIGINATOR] = _fill_others(dfo[COLS.ORIGINATOR])
    if COLS.TASK_STATUS in dfo.columns:
        dfo[COLS.TASK_STATUS] = _fill_others(dfo[COLS.TASK_STATUS])
    if COLS.TASK_TYPE in dfo.columns:
        dfo[COLS.TASK_TYPE] = _fill_others(dfo[COLS.TASK_TYPE])

    by_originator = (
        dfo.groupby(COLS.ORIGINATOR, dropna=False)
        .size()
        .reset_index(name="Overdue Count")
        .sort_values("Overdue Count", ascending=False)
    )

    by_tasktype = (
        dfo.groupby(COLS.TASK_TYPE, dropna=False)
        .size()
        .reset_index(name="Overdue Count")
        .sort_values("Overdue Count", ascending=False)
    )

    by_taskstatus = (
        dfo.groupby(COLS.TASK_STATUS, dropna=False)
        .size()
        .reset_index(name="Overdue Count")
        .sort_values("Overdue Count", ascending=False)
    )

    if COLS.FLEET in dfo.columns and COLS.REG in dfo.columns:
        by_fleet_reg = (
            dfo.groupby([COLS.FLEET, COLS.REG], dropna=False)
            .size()
            .reset_index(name="Overdue Count")
            .sort_values(["Overdue Count", COLS.FLEET, COLS.REG], ascending=[False, True, True])
        )
    else:
        by_fleet_reg = pd.DataFrame(columns=[COLS.FLEET, COLS.REG, "Overdue Count"])

    by_task_category = (
        dfo.groupby("Task Category", dropna=False)
        .size()
        .reset_index(name="Overdue Count")
        .sort_values("Overdue Count", ascending=False)
    )

    if "Aging Bucket" in dfo.columns:
        aging_type = pd.CategoricalDtype(AGING_LABELS, ordered=True)
        aging_series = dfo["Aging Bucket"].astype(aging_type)
        by_aging = (
            dfo.assign(**{"Aging Bucket": aging_series})
            .groupby("Aging Bucket", dropna=False, observed=True)
            .agg(
                **{
                    "Overdue Count": ("Aging Bucket", "size"),
                    "Avg Days Past Due": ("Days Past Due", "mean"),
                }
            )
            .reset_index()
            .sort_values("Aging Bucket")
        )
        by_aging["Avg Days Past Due"] = by_aging["Avg Days Past Due"].round(1)
    else:
        by_aging = pd.DataFrame(columns=["Aging Bucket", "Overdue Count", "Avg Days Past Due"])

    if "Task Priority (Ordered)" in dfo.columns:
        ordered = dfo["Task Priority (Ordered)"]
        by_priority = (
            dfo.assign(**{"Task Priority (Ordered)": ordered})
            .groupby("Task Priority (Ordered)", dropna=False, observed=True)
            .size()
            .reset_index(name="Overdue Count")
            .sort_values("Task Priority (Ordered)")
        )
        by_priority["Task Priority"] = by_priority["Task Priority (Ordered)"].astype(str)
        by_priority = by_priority.drop(columns=["Task Priority (Ordered)"])
    else:
        by_priority = pd.DataFrame(columns=["Task Priority", "Overdue Count"])

    if "Due Month" in dfo.columns:
        trend = (
            dfo.dropna(subset=["Due Month"])
            .assign(Due_Month=lambda d: pd.to_datetime(d["Due Month"].astype(str), errors="coerce"))
            .dropna(subset=["Due_Month"])
            .groupby("Due_Month", as_index=False)
            .size()
            .rename(columns={"size": "Overdue Count"})
            .sort_values("Due_Month")
        )
    else:
        trend = pd.DataFrame(columns=["Due_Month", "Overdue Count"])

    return Views(
        by_originator,
        by_tasktype,
        by_taskstatus,
        by_fleet_reg,
        by_task_category,
        by_aging,
        by_priority,
        trend,
    )


__all__ = ["Views", "_fill_others", "build_aggregations"]
