"""
Data profiling helpers for inspection and QA.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
from pandas.api import types as ptypes


def _semantic_type(series: pd.Series) -> str:
    if ptypes.is_datetime64_any_dtype(series):
        return "datetime"
    if ptypes.is_bool_dtype(series):
        return "boolean"
    if ptypes.is_numeric_dtype(series):
        return "numeric"
    unique_ratio = series.nunique(dropna=True) / max(len(series), 1)
    return "categorical" if unique_ratio <= 0.3 else "text"


def _recommended_dtype(series: pd.Series, inferred: str) -> str:
    if ptypes.is_datetime64_any_dtype(series):
        return "datetime64[ns]"
    if inferred in {"date", "datetime"}:
        return "datetime64[ns]"
    if ptypes.is_integer_dtype(series):
        return "Int64"
    if ptypes.is_float_dtype(series) or inferred in {"mixed-integer-float", "floating"}:
        return "Float64"
    if inferred in {"string", "unicode"}:
        return "string"
    if inferred in {"boolean"}:
        return "boolean"
    return "string"


def profile_dataframe(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    summary_rows: List[Dict[str, object]] = []
    for col in df.columns:
        series = df[col]
        inferred = pd.api.types.infer_dtype(series, skipna=True)
        semantic = _semantic_type(series)
        recommended = _recommended_dtype(series, inferred)
        non_null = series.notna().sum()
        total = len(series)
        missing_pct = round((1 - (non_null / total if total else 1)) * 100, 2)
        sample_values = series.dropna().astype(str).unique()[:3]
        summary_rows.append(
            {
                "Column": col,
                "Storage dtype": str(series.dtype),
                "Semantic type": semantic,
                "Inferred type": inferred,
                "Recommended dtype": recommended,
                "Non-null": int(non_null),
                "Missing %": missing_pct,
                "Distinct": int(series.nunique(dropna=True)),
                "Sample": ", ".join(sample_values) if len(sample_values) else "",
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("Column").reset_index(drop=True)

    numeric_cols = df.select_dtypes(include=["number", "datetime64[ns]", "datetime64[ns, UTC]"])
    numeric_stats = pd.DataFrame()
    if not numeric_cols.empty:
        stats = numeric_cols.agg(["mean", "median", "std", "min", "max"]).T.reset_index()
        stats = stats.rename(columns={"index": "Column"})
        # Convert datetime stats to ISO strings to keep Arrow/Streamlit happy
        for col in stats.columns:
            if ptypes.is_datetime64_any_dtype(stats[col]):
                stats[col] = stats[col].dt.strftime("%Y-%m-%d %H:%M:%S")
        numeric_stats = stats

    categorical_cols = df.select_dtypes(include="object")
    categorical_stats = pd.DataFrame()
    if not categorical_cols.empty:
        top_values = []
        for col in categorical_cols.columns:
            vc = df[col].value_counts(dropna=True).head(3)
            top_values.append({"Column": col, "Top Values": ", ".join(f"{idx} ({val})" for idx, val in vc.items())})
        categorical_stats = pd.DataFrame(top_values).sort_values("Column").reset_index(drop=True)

    return {
        "summary": summary_df,
        "numeric": numeric_stats,
        "categorical": categorical_stats,
    }


__all__ = ["_semantic_type", "_recommended_dtype", "profile_dataframe"]
