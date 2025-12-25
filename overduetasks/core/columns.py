"""
Column naming constants for the overdue tasks pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Columns:
    REG: str = "Aircraft Registration"
    FLEET: str = "Fleet Type"
    DUE: str = "Due"
    WORK_TYPES: str = "Work Type(s)"
    ORIGINATOR: str = "Originator"
    TASK_TYPE: str = "Task Type"
    TASK_STATUS: str = "Task Status"
    RUN_DATE: str = "Run Date"
    TASK_NAME: str = "Task Name"
    TASK_NAME_1: str = "Task Name.1"


COLS = Columns()


__all__ = ["Columns", "COLS"]
