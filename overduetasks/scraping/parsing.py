"""
HTML parsing utilities for Maintenix Open Tasks tables.
"""

from __future__ import annotations

from io import StringIO
import re

import pandas as pd


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: re.sub(r"\s+", " ", str(c)).strip() for c in df.columns})
    drop_cols = [
        c for c in df.columns
        if (not c) or re.match(r"^Unnamed: \d+(?:\.\d+)?$", str(c), flags=re.IGNORECASE)
    ]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    return df


def parse_open_tasks_table_html(html: str) -> pd.DataFrame:
    """
    Parse the Open Tasks HTML table into a DataFrame.
    Keeps the two-row header parsing logic and falls back to a single header row.
    """
    # ---- Preferred path: two-row header (MultiIndex) -------------------------
    try:
        dfs = pd.read_html(
            StringIO(html or ""),
            match=".+",
            header=[0, 1],
            index_col=None,
            skiprows=None,
            attrs=None,
            parse_dates=False,
            thousands=",",
            encoding=None,
            decimal=".",
            converters=None,
            na_values=None,
            keep_default_na=True,
            displayed_only=True,
            extract_links=None,
        )
        if dfs and not dfs[0].empty:
            df = dfs[0]

            if hasattr(df.columns, "levels") and len(df.columns.levels) == 2:
                # Mapping for exact requested final names
                explicit_map = {
                    ("Task Name", "Name"): "Task Name",
                    ("Task Name", "ID"): "Task ID",
                    ("Config Position", "Config Position"): "Config Position",
                    ("Must Be Removed", "Must Be Removed"): "Must Be Removed",
                    ("Due", "Due"): "Due",
                    ("Next Shop Visit", "Next Shop Visit"): "Next Shop Visit",
                    ("Inventory", "Inventory"): "Inventory",
                    ("Task Status", "Task Status"): "Task Status",
                    ("Task Type", "Task Type"): "Task Type",
                    ("Work Type(s)", "Work Type(s)"): "Work Type(s)",
                    ("Originator", "Originator"): "Originator",
                    ("Task Priority", "Task Priority"): "Task Priority",
                    ("Schedule Priority", "Schedule Priority"): "Schedule Priority",
                    ("ETOPS Significant", "ETOPS Significant"): "ETOPS Significant",
                    ("Work Package", "Name"): "Work Package Name",
                    ("Work Package", "ID"): "Work Package ID",
                    ("Work Package No", "Work Package No"): "Work Package No",
                }

                new_cols: list[str] = []
                keep_mask: list[bool] = []

                for top, sub in df.columns:
                    a = str(top).strip()
                    b = str(sub).strip()

                    # Drop any leading blank/unnamed spacer column
                    if (
                        (not a and not b)
                        or (a.lower().startswith("unnamed") and b.lower().startswith("unnamed"))
                    ):
                        keep_mask.append(False)
                        new_cols.append("")
                        continue

                    # If the top header is empty but subheader is meaningful, promote subheader
                    if not a and b:
                        a, b = b, ""

                    # Drop the spurious unnamed pair entirely
                    if a.startswith("Unnamed: 0_level_0") and b.startswith("Unnamed: 0_level_1"):
                        keep_mask.append(False)
                        new_cols.append("")  # placeholder
                        continue

                    key = (a, b)
                    if key in explicit_map:
                        keep_mask.append(True)
                        new_cols.append(explicit_map[key])
                    else:
                        # Generic conservative rules that do not invent new labels:
                        if a == b:
                            keep_mask.append(True)
                            new_cols.append(a)
                        elif b in ("", "nan", "None"):
                            keep_mask.append(True)
                            new_cols.append(a)
                        else:
                            keep_mask.append(True)
                            new_cols.append(f"{a} {b}")

                # Apply keep mask & assign flattened names
                df = df.loc[:, keep_mask]
                df.columns = new_cols

                # De-duplicate column names while preserving order/content
                seen = {}
                uniq = []
                for name in df.columns:
                    if name not in seen:
                        seen[name] = 1
                        uniq.append(name)
                    else:
                        seen[name] += 1
                        uniq.append(f"{name}.{seen[name]}")
                df.columns = uniq

            return _clean_column_names(df)
    except Exception:
        # Fall through to single-row header parsing
        pass

    # ---- Fallback: single header row -----------------------------------------
    dfs = pd.read_html(
        StringIO(html or ""),
        match=".+",
        header=0,
        index_col=None,
        skiprows=None,
        attrs=None,
        parse_dates=False,
        thousands=",",
        encoding=None,
        decimal=".",
        converters=None,
        na_values=None,
        keep_default_na=True,
        displayed_only=True,
        extract_links=None,
    )
    df = dfs[0] if dfs else pd.DataFrame()
    return _clean_column_names(df) if not df.empty else df


__all__ = ["parse_open_tasks_table_html"]
