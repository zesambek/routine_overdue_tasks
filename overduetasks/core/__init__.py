"""
Core data logic for the overdue tasks dashboard.
This package is intentionally Streamlit/Selenium-free so it can be unit tested.
"""

from .aggregations import Views, _fill_others, build_aggregations
from .columns import COLS, Columns
from .features import (
    AGING_BINS,
    AGING_LABELS,
    _assign_aging_bucket,
    _calculate_days_past_due,
    _classify_task_name,
    engineer_features,
)
from .filters import _drop_line_lwr_only, _drop_lwr_in_taskname, apply_business_filters
from .prepare import _normalize_columns, _parse_due_column, _parse_run_date, prepare_data
from .profiling import _recommended_dtype, _semantic_type, profile_dataframe

__all__ = [
    "Columns",
    "COLS",
    "Views",
    "prepare_data",
    "apply_business_filters",
    "engineer_features",
    "build_aggregations",
    "profile_dataframe",
    "_normalize_columns",
    "_parse_due_column",
    "_parse_run_date",
    "_drop_line_lwr_only",
    "_drop_lwr_in_taskname",
    "_classify_task_name",
    "_calculate_days_past_due",
    "_assign_aging_bucket",
    "_semantic_type",
    "_recommended_dtype",
    "_fill_others",
    "AGING_BINS",
    "AGING_LABELS",
]
