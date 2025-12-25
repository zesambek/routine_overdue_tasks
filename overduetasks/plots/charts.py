"""
Chart rendering helpers for the analysis dashboard.
"""

from __future__ import annotations

import io

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


def _style_axes(ax, remove_top_right: bool = True) -> None:
    """Apply FT/538-like finishing touches to axes."""
    if remove_top_right:
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#B8B8B8")
        ax.spines[spine].set_linewidth(0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def _format_thousands(ax, axis: str = "x") -> None:
    fmt = FuncFormatter(lambda v, pos: f"{int(v):,}" if v == int(v) else f"{v:,}")
    if axis == "x":
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def _render_bar_with_labels(ax) -> None:
    """Add value labels on bars."""
    for container in ax.containers:
        ax.bar_label(container, fmt=lambda v: f"{int(v):,}" if v >= 1 else "", padding=3, fontsize=9)


def _plot_bar(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    top_n: int | None = None,
    subtitle: str | None = None,
    filename_base: str = "plot",
    xlabel_units: str = "",
    ylabel_units: str = "",
    figsize: tuple[float, float] = (10, 6),
) -> bytes:
    """
    Create a vertical bar chart with seaborn.barplot for clearer defaults.
    Returns a bytes buffer (PDF).
    """
    plot_df = df.copy()
    if top_n is not None:
        plot_df = plot_df.head(top_n)

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    sns.barplot(data=plot_df, x=x, y=y, errorbar=None, ax=ax)

    # Titles
    ttl = title if not subtitle else f"{title}\n{subtitle}"
    ax.set_title(ttl, loc="left", pad=10)

    # Axis labels (units in [brackets])
    xl = f"{x}" if not xlabel_units else f"{x} [{xlabel_units}]"
    yl = f"{y}" if not ylabel_units else f"{y} [{ylabel_units}]"
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)

    # Ticks
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _format_thousands(ax, axis="y")

    # Style
    _style_axes(ax)
    _render_bar_with_labels(ax)

    # Annotation: call-out the max bar if present
    if not plot_df.empty:
        idxmax = plot_df[y].values.argmax()
        xlab = str(plot_df[x].iloc[idxmax])
        yval = int(plot_df[y].iloc[idxmax])
        ax.annotate(
            f"Peak: {xlab} ({yval:,})",
            xy=(idxmax, yval),
            xycoords=("data", "data"),
            xytext=(idxmax, yval * 1.08),
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#666", lw=1),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#AAAAAA"),
            fontsize=10,
            color="#333",
        )

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight", transparent=False)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _plot_overdue_by_taskname(
    df_model: pd.DataFrame,
    name_col: str,
    top_n: int = 20,
    figsize: tuple[float, float] = (10, 6),
    ylabel: str | None = None,
) -> bytes:
    """
    Horizontal bar chart of top-N most frequent overdue task names.
    """
    dfo = df_model[df_model["Overdue"] == True].copy()
    if name_col not in dfo.columns:
        return b""

    counts = (
        dfo.groupby(name_col)
        .size()
        .reset_index(name="Overdue Count")
        .sort_values("Overdue Count", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    sns.barplot(data=counts, y=name_col, x="Overdue Count", errorbar=None, ax=ax)

    # Titles & labels
    ax.set_title("Overdue Tasks by Task Name (Top)", loc="left", pad=10)
    ax.set_xlabel("Count [tasks]")
    ax.set_ylabel(ylabel or name_col)

    # Ticks & style
    _format_thousands(ax, axis="x")
    _style_axes(ax)

    # Extra layer: value labels at end of bars
    for i, v in enumerate(counts["Overdue Count"].astype(int)):
        ax.text(v + max(counts["Overdue Count"]) * 0.01, i, f"{v:,}", va="center", fontsize=9)

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight", transparent=False)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


__all__ = ["_plot_bar", "_plot_overdue_by_taskname"]
