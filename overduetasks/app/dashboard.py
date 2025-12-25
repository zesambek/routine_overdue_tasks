# overduetasks/app/dashboard.py
# =============================================================================
# Open Tasks – Executive Dashboard (Top-Down, Stepwise-Refined)
#
# LEVEL 0 (High-level algorithm)
#   run_app():
#     df_raw   = ingest_data()                       # Load CSV or shared storage
#     df_clean = prepare_data(df_raw)                # Normalize, de-dup, parse due
#     df_model = apply_business_filters(df_clean)    # ⬅️ Drop LINE/LWR-only & -LWR- names, flag overdue
#     df_model = engineer_features(df_model)         # Task category from Task Name (ECM/AWL/CMR/HTC/AD/SB/ALI/AOT)
#     views    = build_aggregations(df_model)        # Required group-bys
#     render_ui(df_model, views)                     # Dashboard: KPIs, filters, tables, charts
#
# Business Rules (from instructions):
#   • Analyze only OVERDUE tasks (and respect Fleet Type).
#   • Drop rows where:
#       - Work Type(s) contains ONLY "LINE" or ONLY "-LWR-" (or both), and
#       - Task Name contains "-LWR-" anywhere.    ← NEW
#   • Group by:
#       - Originator  (NaN → "Others")
#       - Task Type   (NaN → "Others")
#       - Task Status (NaN → "Others")
#       - Fleet Type × Aircraft Registration
#   • Task category mapping from Task Name:
#       ECM : contains "ECM-"
#       AWL : contains "-AWL-"
#       CMR : contains "CMR-" or "CCMR-"
#       HTC : contains "M000"
#       AD  : contains "-AD"
#       SB  : contains "-SB"
#       ALI : contains "ALI-"
#       AOT : contains "-AOT"
#
# Visualization Upgrades (seaborn + matplotlib best practices):
#   • Global theme/palette, FT/538-like axes styling, thousands-format ticks.
#   • Switched bars to seaborn.barplot for clearer defaults (ci=None).
#   • Consistent titles/subtitles, labels with units in [brackets].
#   • Value labels on bars + peak annotation; export each plot to PDF (tight bbox).
#   • Added top-N slider & theme/palette selectors in sidebar.                ← NEW
#
# Run:  streamlit run analysis_visualization.py
# =============================================================================

from __future__ import annotations

import os
from typing import List

import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from overduetasks.core import (
    COLS,
    Views,
    apply_business_filters,
    build_aggregations,
    engineer_features,
    prepare_data,
    profile_dataframe,
)
from overduetasks.io.storage import _normalize_for_storage, load_dataframe
from overduetasks.plots.charts import _plot_bar, _plot_overdue_by_taskname

try:  # Plotly is optional but provides richer interactivity.
    import plotly.express as px
except Exception:  # pragma: no cover - opt-in dependency
    px = None

# ----------------------------- Plot Theme / Aesthetic --------------------------
# Allow theme overrides via sidebar (also via environment defaults).
DEFAULT_SEABORN_THEME = os.environ.get("SEABORN_THEME", "ticks")
DEFAULT_COLOR_PALETTE = os.environ.get("COLOR_PALETTE", "deep")
DEFAULT_FIGSIZE       = tuple(map(float, os.environ.get("FIGURE_SIZE", "10,6").split(",")))
DEFAULT_DPI           = int(os.environ.get("DPI", "144"))
DEFAULT_FONT_FAMILY   = os.environ.get("FONT_FAMILY", "DejaVu Sans")

# We set initial rcParams; they can be refreshed if the user changes theme later.
sns.set_theme(style=DEFAULT_SEABORN_THEME, palette=DEFAULT_COLOR_PALETTE)
mpl.rcParams.update({
    "figure.dpi": DEFAULT_DPI,
    "savefig.dpi": DEFAULT_DPI,
    "font.family": DEFAULT_FONT_FAMILY,
    "axes.titlesize": 18,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 12,
    "axes.labelweight": "semibold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.autolayout": False,  # we'll use constrained layout per plot
})


# ----------------------------- Config -----------------------------------------
# Column names are imported from overduetasks.core.COLS


# --------------------------- Ingest (LEVEL 1) ---------------------------------
def ingest_data() -> pd.DataFrame:
    st.sidebar.header("Data Source")
    uploaded = st.sidebar.file_uploader("Upload Open Tasks CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        return _normalize_for_storage(df)
    if load_dataframe is not None:
        df = load_dataframe()
        if df is not None and not df.empty:
            st.sidebar.info("Loaded latest data from shared storage.")
            return df
    st.sidebar.warning("No data found. Upload CSV or run the scraper first.")
    return pd.DataFrame(
        columns=[COLS.REG, COLS.FLEET, COLS.DUE, COLS.WORK_TYPES, COLS.ORIGINATOR,
                 COLS.TASK_TYPE, COLS.TASK_STATUS, COLS.RUN_DATE, COLS.TASK_NAME, COLS.TASK_NAME_1]
    )


def _bar_caption(group_label: str) -> None:
    st.caption(
        f"Figure: Overdue tasks grouped by {group_label}. Bars show counts; labels display exact values."
    )


# --------------------------- UI (LEVEL 1) -------------------------------------
def _download_button(df: pd.DataFrame, label: str, filename: str):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label, csv, file_name=filename, mime="text/csv", width="stretch")

def render_ui(df_model: pd.DataFrame, views: Views) -> None:
    # --- Global chart options (theme/palette & top-N) ---------------------
    with st.sidebar.expander("Chart Appearance", expanded=False):
        theme = st.selectbox("Seaborn theme", ["whitegrid", "darkgrid", "white", "dark", "ticks"], index=4)
        palette = st.selectbox("Color palette", ["deep", "muted", "pastel", "bright", "dark", "colorblind"], index=0)
        top_n = st.slider("Top-N bars to display", min_value=5, max_value=40, value=20, step=5)
        sns.set_theme(style=theme, palette=palette)

    df_filtered = df_model.copy()
    with st.expander("Filters", expanded=True):
        fleets = sorted(df_model.get(COLS.FLEET, pd.Series(dtype="string")).dropna().unique().tolist())
        regs = sorted(df_model.get(COLS.REG, pd.Series(dtype="string")).dropna().unique().tolist())
        selected_fleets = st.multiselect("Fleet Type", options=fleets, default=fleets)
        selected_regs = st.multiselect("Aircraft Registration", options=regs, default=regs)

        mask = pd.Series(True, index=df_model.index)
        if selected_fleets:
            mask &= df_model[COLS.FLEET].isin(selected_fleets)
        if selected_regs:
            mask &= df_model[COLS.REG].isin(selected_regs)
        df_filtered = df_model[mask].copy()

    views = build_aggregations(df_filtered)
    profile = profile_dataframe(df_filtered)

    overview_tab, profiling_tab, explorer_tab = st.tabs(["Overview", "Data Profiling", "Interactive Explorer"])

    with overview_tab:
        c1, c2, c3, c4 = st.columns(4)
        total_rows = int(df_filtered.shape[0])
        overdue_rows = int(df_filtered["Overdue"].sum()) if "Overdue" in df_filtered.columns else 0
        unique_regs = df_filtered.get(COLS.REG, pd.Series(dtype="string")).nunique()
        unique_originators = df_filtered.get(COLS.ORIGINATOR, pd.Series(dtype="string")).nunique()
        overdue_days = df_filtered.loc[df_filtered["Overdue"] == True, "Days Past Due"]
        avg_days_past_due = overdue_days.mean() if not overdue_days.empty else float("nan")
        c1.metric("Rows (filtered)", f"{total_rows:,}")
        c2.metric("Overdue Rows", f"{overdue_rows:,}")
        c3.metric("Unique Registrations", f"{unique_regs:,}")
        c4.metric("Avg Days Past Due", f"{avg_days_past_due:.1f}" if not np.isnan(avg_days_past_due) else "—")

        with st.expander("Filtered row data preview", expanded=False):
            st.dataframe(df_filtered.head(300), width="stretch", hide_index=True)
            st.caption("Showing first 300 filtered rows; download full cleaned data below.")

        st.markdown("---")

        st.subheader("Overdue by Task Name (Top)")
        name_col = COLS.TASK_NAME_1 if COLS.TASK_NAME_1 in df_filtered.columns else COLS.TASK_NAME
        pdf_bytes_taskname = _plot_overdue_by_taskname(
            df_filtered,
            name_col=name_col,
            top_n=top_n,
            figsize=DEFAULT_FIGSIZE,
            ylabel="Task Name.1",
        )
        if pdf_bytes_taskname:
            st.caption("Figure: Horizontal bar chart of most frequent overdue task names (Task Name.1).")
            st.download_button("⬇️ Download PDF – Overdue by Task Name",
                               data=pdf_bytes_taskname,
                               file_name="overdue_by_task_name.pdf",
                               mime="application/pdf",
                               width="stretch")

        colA, colB = st.columns(2)
        with colA:
            st.subheader("Overdue by Originator")
            st.dataframe(views.overdue_by_originator, width="stretch", hide_index=True)
            pdf_bytes = _plot_bar(views.overdue_by_originator, x=COLS.ORIGINATOR, y="Overdue Count",
                                  title="Overdue by Originator",
                                  subtitle="NaN values grouped under 'Others'",
                                  filename_base="overdue_by_originator",
                                  xlabel_units="", ylabel_units="tasks",
                                  figsize=DEFAULT_FIGSIZE)
            _bar_caption(COLS.ORIGINATOR)
            st.download_button("⬇️ Download PDF – Originator",
                               data=pdf_bytes, file_name="overdue_by_originator.pdf",
                               mime="application/pdf", width="stretch")
        with colB:
            st.subheader("Overdue by Task Category")
            st.dataframe(views.overdue_by_task_category, width="stretch", hide_index=True)
            pdf_bytes = _plot_bar(views.overdue_by_task_category, x="Task Category", y="Overdue Count",
                                  title="Overdue by Task Category",
                                  filename_base="overdue_by_task_category",
                                  xlabel_units="", ylabel_units="tasks",
                                  figsize=DEFAULT_FIGSIZE)
            _bar_caption("Task Category")
            st.download_button("⬇️ Download PDF – Task Category",
                               data=pdf_bytes, file_name="overdue_by_task_category.pdf",
                               mime="application/pdf", width="stretch")

        colC, colD = st.columns(2)
        with colC:
            st.subheader("Overdue by Task Type")
            st.dataframe(views.overdue_by_tasktype, width="stretch", hide_index=True)
            pdf_bytes = _plot_bar(views.overdue_by_tasktype, x=COLS.TASK_TYPE, y="Overdue Count",
                                  title="Overdue by Task Type",
                                  subtitle="NaN values grouped under 'Others'",
                                  filename_base="overdue_by_task_type",
                                  xlabel_units="", ylabel_units="tasks",
                                  figsize=DEFAULT_FIGSIZE)
            _bar_caption(COLS.TASK_TYPE)
            st.download_button("⬇️ Download PDF – Task Type",
                               data=pdf_bytes, file_name="overdue_by_task_type.pdf",
                               mime="application/pdf", width="stretch")
        with colD:
            st.subheader("Overdue by Task Status")
            st.dataframe(views.overdue_by_taskstatus, width="stretch", hide_index=True)
            pdf_bytes = _plot_bar(views.overdue_by_taskstatus, x=COLS.TASK_STATUS, y="Overdue Count",
                                  title="Overdue by Task Status",
                                  subtitle="NaN values grouped under 'Others'",
                                  filename_base="overdue_by_task_status",
                                  xlabel_units="", ylabel_units="tasks",
                                  figsize=DEFAULT_FIGSIZE)
            _bar_caption(COLS.TASK_STATUS)
            st.download_button("⬇️ Download PDF – Task Status",
                               data=pdf_bytes, file_name="overdue_by_task_status.pdf",
                               mime="application/pdf", width="stretch")

        st.subheader("Overdue by Fleet × Registration")
        st.dataframe(views.overdue_by_fleet_reg, width="stretch", hide_index=True)
        fleet_totals = views.overdue_by_fleet_reg.groupby(COLS.FLEET, as_index=False)["Overdue Count"].sum()
        if not fleet_totals.empty:
            pdf_bytes = _plot_bar(fleet_totals, x=COLS.FLEET, y="Overdue Count",
                                  title="Overdue by Fleet (Aggregated)",
                                  filename_base="overdue_by_fleet",
                                  xlabel_units="", ylabel_units="tasks",
                                  figsize=DEFAULT_FIGSIZE)
            _bar_caption(COLS.FLEET)
            st.download_button("⬇️ Download PDF – Fleet (Aggregated)",
                               data=pdf_bytes, file_name="overdue_by_fleet.pdf",
                               mime="application/pdf", width="stretch")

        colE, colF = st.columns(2)
        with colE:
            st.subheader("Overdue Aging Buckets")
            st.dataframe(views.overdue_by_aging_bucket, width="stretch", hide_index=True)
            if not views.overdue_by_aging_bucket.empty:
                pdf_bytes = _plot_bar(views.overdue_by_aging_bucket, x="Aging Bucket", y="Overdue Count",
                                      title="Overdue by Aging Bucket",
                                      subtitle="Average days past due shown in table",
                                      filename_base="overdue_by_aging_bucket",
                                      xlabel_units="", ylabel_units="tasks",
                                      figsize=DEFAULT_FIGSIZE)
                _bar_caption("Aging Bucket")
                st.download_button("⬇️ Download PDF – Aging Bucket",
                                   data=pdf_bytes, file_name="overdue_by_aging_bucket.pdf",
                                   mime="application/pdf", width="stretch")
        with colF:
            st.subheader("Overdue by Task Priority")
            st.dataframe(views.overdue_by_priority, width="stretch", hide_index=True)
            if not views.overdue_by_priority.empty:
                pdf_bytes = _plot_bar(views.overdue_by_priority, x="Task Priority", y="Overdue Count",
                                      title="Overdue by Task Priority",
                                      filename_base="overdue_by_task_priority",
                                      xlabel_units="", ylabel_units="tasks",
                                      figsize=DEFAULT_FIGSIZE)
                _bar_caption("Task Priority")
                st.download_button("⬇️ Download PDF – Task Priority",
                                   data=pdf_bytes, file_name="overdue_by_task_priority.pdf",
                                   mime="application/pdf", width="stretch")

        st.subheader("Overdue Trend by Due Month")
        trend_display = views.overdue_trend_by_month.copy()
        if not trend_display.empty:
            trend_display["Due_Month"] = trend_display["Due_Month"].dt.strftime("%Y-%m")
        st.dataframe(trend_display, width="stretch", hide_index=True)

    with profiling_tab:
        st.subheader("Column Data Types & Quality")
        st.dataframe(profile["summary"], width="stretch", hide_index=True)
        _download_button(profile["summary"], "⬇️ Column Profile", "column_profile.csv")

        if not profile["numeric"].empty:
            st.subheader("Numeric Summary (mean / median / std / min / max)")
            st.dataframe(profile["numeric"], width="stretch", hide_index=True)

        if not profile["categorical"].empty:
            st.subheader("Categorical Top Values")
            st.dataframe(profile["categorical"], width="stretch", hide_index=True)

    with explorer_tab:
        st.subheader("Overdue Trend by Due Month")
        trend_df = views.overdue_trend_by_month.copy()
        if px is not None and not trend_df.empty:
            trend_df["Due_Month"] = trend_df["Due_Month"].dt.strftime("%Y-%m")
            trend_fig = px.line(trend_df, x="Due_Month", y="Overdue Count", markers=True)
            trend_fig.update_layout(xaxis_title="Due Month", yaxis_title="Overdue Count", hovermode="x unified")
            st.plotly_chart(trend_fig, width="stretch")
        elif not trend_df.empty:
            trend_df = trend_df.set_index("Due_Month")["Overdue Count"]
            st.line_chart(trend_df)
        else:
            st.info("Trend requires valid due dates.")

        st.subheader("Days Past Due Distribution")
        overdue_only = df_filtered[df_filtered["Overdue"] == True].copy()
        if not overdue_only.empty:
            overdue_only["Task Priority"] = overdue_only.get("Task Priority", pd.Series(dtype="string")).fillna("Missing")
        if px is not None and not overdue_only.empty:
            hist_fig = px.histogram(
                overdue_only,
                x="Days Past Due",
                nbins=20,
                color="Task Priority",
                color_discrete_sequence=px.colors.qualitative.Dark24 if hasattr(px, "colors") else None,
            )
            hist_fig.update_layout(bargap=0.1, xaxis_title="Days Past Due", yaxis_title="Tasks")
            st.plotly_chart(hist_fig, width="stretch")
        elif not overdue_only.empty:
            st.bar_chart(overdue_only["Days Past Due"].value_counts().sort_index())
        else:
            st.info("No overdue rows available for distribution analysis.")

        st.subheader("Cross-tab Explorer")
        cat_candidates: List[str] = []
        for col in df_filtered.columns:
            series = df_filtered[col]
            if isinstance(series.dtype, pd.CategoricalDtype) or series.dtype == "object":
                cat_candidates.append(col)
        for supplemental in [COLS.ORIGINATOR, COLS.TASK_TYPE, COLS.TASK_STATUS, "Task Category", "Aging Bucket", "Task Priority"]:
            if supplemental in df_filtered.columns and supplemental not in cat_candidates:
                cat_candidates.append(supplemental)
        cat_candidates = sorted(dict.fromkeys(cat_candidates))

        if cat_candidates:
            default_primary = COLS.ORIGINATOR if COLS.ORIGINATOR in cat_candidates else cat_candidates[0]
            primary_index = cat_candidates.index(default_primary)
            primary = st.selectbox("Primary dimension", options=cat_candidates, index=primary_index)
            secondary_options = ["None"] + [c for c in cat_candidates if c != primary]
            secondary = st.selectbox("Breakdown (optional)", options=secondary_options, index=0)

            if secondary == "None":
                counts = (
                    df_filtered[primary]
                    .fillna("Missing")
                    .value_counts()
                    .reset_index(name="Count")
                    .rename(columns={"index": primary})
                    .head(top_n)
                )
                if px is not None and not counts.empty:
                    fig = px.bar(counts, y=primary, x="Count", orientation="h")
                    fig.update_layout(xaxis_title="Count", yaxis_title=primary, yaxis_categoryorder="total ascending")
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.dataframe(counts, width="stretch", hide_index=True)
            else:
                pivot = pd.crosstab(
                    df_filtered[primary].fillna("Missing"),
                    df_filtered[secondary].fillna("Missing"),
                    normalize="index"
                ).round(3)
                st.dataframe(pivot, width="stretch")
                st.caption("Values represent row-wise proportions (0-1).")
        else:
            st.info("No categorical columns available for cross-tab analysis.")

    st.markdown("---")
    st.caption("Download cleaned and aggregated datasets")
    _download_button(df_filtered, "⬇️ Cleaned Data (filtered)", "open_tasks_cleaned.csv")
    _download_button(views.overdue_by_originator, "⬇️ Overdue by Originator", "overdue_by_originator.csv")
    _download_button(views.overdue_by_tasktype, "⬇️ Overdue by Task Type", "overdue_by_tasktype.csv")
    _download_button(views.overdue_by_taskstatus, "⬇️ Overdue by Task Status", "overdue_by_taskstatus.csv")
    _download_button(views.overdue_by_fleet_reg, "⬇️ Overdue by Fleet × Registration", "overdue_by_fleet_reg.csv")
    _download_button(views.overdue_by_task_category, "⬇️ Overdue by Task Category", "overdue_by_task_category.csv")
    _download_button(views.overdue_by_aging_bucket, "⬇️ Overdue by Aging Bucket", "overdue_by_aging_bucket.csv")
    _download_button(views.overdue_by_priority, "⬇️ Overdue by Task Priority", "overdue_by_task_priority.csv")
    _download_button(views.overdue_trend_by_month, "⬇️ Overdue Trend by Due Month", "overdue_trend_by_due_month.csv")


# --------------------------- Orchestrator (LEVEL 0) ---------------------------
def render_dashboard(show_title: bool = True) -> None:
    df_raw = ingest_data()
    if show_title:
        st.title("📊 Open Tasks – Executive Dashboard")
    if df_raw.empty:
        st.info("Upload a CSV or run the scraper to generate shared data.", icon="ℹ️")
        return

    df_clean = prepare_data(df_raw)
    df_model = apply_business_filters(df_clean)
    df_model = engineer_features(df_model)
    views = build_aggregations(df_model)
    render_ui(df_model, views)


def run_app():
    render_dashboard(show_title=True)


# ------------------------------ Entry -----------------------------------------
if __name__ == "__main__":
    run_app()
