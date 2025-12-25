from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from overduetasks.core import (  # noqa: E402
    COLS,
    _assign_aging_bucket,
    _classify_task_name,
    _drop_line_lwr_only,
    _drop_lwr_in_taskname,
    apply_business_filters,
    build_aggregations,
)


def test_drop_line_lwr_only_filters_singleton_types():
    df = pd.DataFrame(
        {
            COLS.WORK_TYPES: [
                "LINE",
                "-LWR-",
                "LINE/-LWR-",
                "LINE / HEAVY",
                "BASE",
                None,
            ]
        }
    )
    result = _drop_line_lwr_only(df)
    assert set(result[COLS.WORK_TYPES].tolist()) == {"LINE / HEAVY", "BASE", None}


def test_drop_lwr_in_taskname_removes_both_columns():
    df = pd.DataFrame(
        {
            COLS.TASK_NAME: ["ok task", "something -lwr- here"],
            COLS.TASK_NAME_1: ["backup", "still ok"],
        }
    )
    result = _drop_lwr_in_taskname(df)
    assert result.shape[0] == 1
    assert result[COLS.TASK_NAME].iloc[0] == "ok task"


def test_classify_task_name_covers_all_categories():
    cases = {
        "ECM-123": "ECM",
        "foo-AWL-bar": "AWL",
        "CCMR-567": "CMR",
        "M000X": "HTC",
        "task-AD": "AD",
        "thing-SB": "SB",
        "ALI-999": "ALI",
        "task-AOT": "AOT",
        "misc": "Other",
    }
    for name, expected in cases.items():
        assert _classify_task_name(name) == expected


def test_assign_aging_bucket_maps_ranges():
    days = pd.Series([-1, 0, 1, 10, 40, 120, 300, 800], dtype="Int64")
    labels = _assign_aging_bucket(days).astype(str).tolist()
    assert labels == [
        "Due today",
        "Due today",
        "1-7 days",
        "8-30 days",
        "31-90 days",
        "91-180 days",
        "181-365 days",
        "731+ days",
    ]


def test_apply_business_filters_drops_and_flags_overdue():
    today = pd.Timestamp("2024-01-10")
    df = pd.DataFrame(
        {
            COLS.WORK_TYPES: ["LINE", "BASE", "HEAVY"],
            COLS.TASK_NAME: ["line only", "task -LWR- here", "kept task"],
            "__DueParsed__": [
                pd.Timestamp("2024-01-05"),
                pd.Timestamp("2024-01-03"),
                pd.Timestamp("2024-01-02"),
            ],
        }
    )
    result = apply_business_filters(df, today=today)
    assert result.shape[0] == 1
    assert bool(result.iloc[0]["Overdue"]) is True
    assert result.iloc[0][COLS.TASK_NAME] == "kept task"


def test_build_aggregations_counts_overdue_only():
    priorities = pd.Categorical(
        ["HIGH", "ROUTINE", "HIGH"],
        categories=["CRITICAL", "HIGH", "ROUTINE"],
        ordered=True,
    )
    df = pd.DataFrame(
        {
            "Overdue": [True, True, False],
            COLS.FLEET: ["A", "A", "B"],
            COLS.REG: ["R1", "R2", "R3"],
            COLS.ORIGINATOR: ["Alpha", None, "Alpha"],
            COLS.TASK_TYPE: ["Type1", "Type2", "Type1"],
            COLS.TASK_STATUS: ["Open", "Closed", "Open"],
            "Task Category": ["SB", "AD", "SB"],
            "Aging Bucket": ["1-7 days", "8-30 days", "1-7 days"],
            "Days Past Due": [5, 20, 0],
            "Task Priority (Ordered)": priorities,
            "Due Month": ["2024-01", "2024-02", "2024-01"],
        }
    )

    views = build_aggregations(df)

    assert views.overdue_by_originator[COLS.ORIGINATOR].tolist() == ["Alpha", "Others"]
    assert views.overdue_by_originator["Overdue Count"].tolist() == [1, 1]
    assert views.overdue_by_task_category["Overdue Count"].sum() == 2
    assert views.overdue_by_fleet_reg["Overdue Count"].sum() == 2
    assert views.overdue_by_priority["Task Priority"].tolist() == ["HIGH", "ROUTINE"]
    assert views.overdue_trend_by_month["Overdue Count"].tolist() == [1, 1]
