"""Blinkit retail analytics dashboard — Apple HIG & Liquid Glass edition.

Native Streamlit 1.69 + Apache ECharts 6.1 with fragment isolation,
tuple-keyed cached aggregations, hardened data/CSV pipelines, and dual
Light/Dark parity.
"""

from __future__ import annotations

import html
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from core.analytics import (
    CLEAN_PATH,
    NUMERIC_CORR_COLUMNS,
    REPORT_PATH,
    ROOT,
    FilterKey,
    filter_dataframe,
    format_inr,
    mode_value,
    parse_cleaning_summary,
    run_pipeline,
    safe_error_message,
    safe_pearson_corr,
    sanitize_csv_for_export,
    sanitize_query_values,
    validate_dataset_schema,
)
from ui.apple_theme import (
    APPLE_FONT_STACK,
    apple_data_zoom,
    apple_mark_line_label,
    apple_text_style,
    apple_tooltip,
    apply_base_chart_style,
    build_theme_sync_script,
    chart_tokens,
    linear_gradient,
    load_apple_stylesheet,
)

CSS_PATH = ROOT / "styles" / "apple_hig.css"

VIEW_OPTIONS = [
    ":material/insights: Overview",
    ":material/sell: Pricing",
    ":material/store: Outlets",
    ":material/table_chart: Explorer",
]
VIEW_LABELS = [re.sub(r"^:material/[^:]+:\s*", "", opt) for opt in VIEW_OPTIONS]
VIEW_BY_KEY = {opt: opt for opt in VIEW_OPTIONS} | dict(zip(VIEW_LABELS, VIEW_OPTIONS, strict=True))

PAGE_ICON_PATH = ROOT / "assets" / "icon.png"

st.set_page_config(
    page_title="Blinkit retail analytics",
    page_icon=str(PAGE_ICON_PATH) if PAGE_ICON_PATH.exists() else ":material/storefront:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Resolve active Light/Dark theme (keeps button and Streamlit native menu in sync)
just_toggled = bool(st.session_state.pop("_just_toggled_theme", False))
ctx_theme = "dark" if st.context.theme.type == "dark" else "light"
last_ctx = st.session_state.get("_last_ctx_theme")
expected_ctx = st.session_state.get("_expecting_ctx_theme")

if just_toggled:
    # Preserve the button click that just fired even if st.context.theme lags by one rerun.
    pass
elif expected_ctx is not None:
    if ctx_theme == expected_ctx:
        st.session_state.pop("_expecting_ctx_theme", None)
elif last_ctx is not None and last_ctx != ctx_theme:
    # Genuine external change via Streamlit's native Main menu.
    st.session_state["theme_override"] = ctx_theme

st.session_state["_last_ctx_theme"] = ctx_theme

THEME_TYPE = st.session_state.get("theme_override", ctx_theme)
if THEME_TYPE not in ("light", "dark"):
    THEME_TYPE = ctx_theme

if CSS_PATH.exists():
    st.html(
        load_apple_stylesheet(
            str(CSS_PATH),
            CSS_PATH.stat().st_mtime_ns,
            THEME_TYPE,
        )
    )

pending_native_theme = st.session_state.pop("_sync_native_theme", None)
if pending_native_theme in ("Light", "Dark"):
    sync_script = build_theme_sync_script(
        pending_native_theme,
        int(st.session_state.get("_sync_nonce", 0)),
    )
    if sync_script:
        st.html(sync_script, unsafe_allow_javascript=True)


def toggle_theme_mode() -> None:
    current = st.session_state.get(
        "theme_override",
        "dark" if st.context.theme.type == "dark" else "light",
    )
    next_mode = "light" if current == "dark" else "dark"
    st.session_state["theme_override"] = next_mode
    st.session_state["_just_toggled_theme"] = True
    st.session_state["_expecting_ctx_theme"] = next_mode
    st.session_state["_sync_native_theme"] = "Light" if next_mode == "light" else "Dark"
    st.session_state["_sync_nonce"] = int(st.session_state.get("_sync_nonce", 0)) + 1


# ---------------------------------------------------------------------------
# Cached loading & aggregation helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading cleaned dataset...")
def load_dataset(path_str: str, mtime_ns: int) -> pd.DataFrame:
    """Load and validate cleaned CSV; mtime_ns invalidates cache after regeneration."""
    _ = mtime_ns
    df = pd.read_csv(path_str, encoding="utf-8")
    validate_dataset_schema(df)
    df["Outlet_Establishment_Year"] = df["Outlet_Establishment_Year"].astype(int)
    df["Outlet_Age"] = df["Outlet_Age"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_cleaning_report(path_str: str, mtime_ns: int) -> str:
    _ = mtime_ns
    return Path(path_str).read_text(encoding="utf-8")


@st.cache_data(max_entries=32, show_spinner=False)
def compute_core_bundle(path_str: str, mtime_ns: int, fkey: FilterKey) -> dict[str, Any]:
    """Compute KPIs, sparklines, and takeaway metrics keyed by lightweight filter tuple."""
    full_df = load_dataset(path_str, mtime_ns)
    filtered = filter_dataframe(full_df, fkey)
    row_count = len(filtered)
    full_count = len(full_df)
    if row_count == 0:
        return {"empty": True, "row_count": 0, "full_count": full_count}

    total_sales = float(filtered["Item_Outlet_Sales"].sum())
    baseline_total = float(full_df["Item_Outlet_Sales"].sum())
    avg_sale = float(filtered["Item_Outlet_Sales"].mean())
    baseline_avg = float(full_df["Item_Outlet_Sales"].mean())
    avg_eff = float(filtered["Sales_Per_MRP"].mean())
    baseline_eff = float(full_df["Sales_Per_MRP"].mean())
    avg_disc = float(filtered["Discount_Percent"].mean())
    baseline_disc = float(full_df["Discount_Percent"].mean())

    cohort_bins = (
        filtered.assign(Cohort=(filtered["Outlet_Establishment_Year"] // 5) * 5)
        .groupby("Cohort", as_index=False)
        .agg(
            rev=("Item_Outlet_Sales", "sum"),
            avg=("Item_Outlet_Sales", "mean"),
            eff=("Sales_Per_MRP", "mean"),
        )
        .sort_values("Cohort")
    )
    disc_slabs = sorted(full_df["Discount_Percent"].unique().tolist())
    disc_counts = (
        filtered.groupby("Discount_Percent")["Item_Outlet_Sales"]
        .sum()
        .reindex(disc_slabs, fill_value=0.0)
        .tolist()
    )

    cat_totals = filtered.groupby("Item_Type")["Item_Outlet_Sales"].sum().sort_values(ascending=False)
    top_cat = str(cat_totals.index[0])
    top_cat_share = (float(cat_totals.iloc[0]) / total_sales * 100.0) if total_sales else 0.0

    tier_avgs = filtered.groupby("Outlet_Location_Type")["Item_Outlet_Sales"].mean().sort_values(ascending=False)
    top_tier = str(tier_avgs.index[0])
    top_tier_avg = float(tier_avgs.iloc[0])

    format_avgs = filtered.groupby("Outlet_Type")["Item_Outlet_Sales"].mean().sort_values(ascending=False)
    top_format = str(format_avgs.index[0])
    top_format_avg = float(format_avgs.iloc[0])

    return {
        "empty": False,
        "row_count": row_count,
        "full_count": full_count,
        "outlet_count": int(filtered["Outlet_Identifier"].nunique()),
        "total_sales": total_sales,
        "sales_share": (total_sales / baseline_total * 100.0) if baseline_total else 0.0,
        "avg_sale": avg_sale,
        "baseline_avg": baseline_avg,
        "avg_sale_delta": avg_sale - baseline_avg,
        "avg_eff": avg_eff,
        "eff_delta": avg_eff - baseline_eff,
        "avg_disc": avg_disc,
        "disc_delta": avg_disc - baseline_disc,
        "spark_rev": cohort_bins["rev"].round(2).tolist(),
        "spark_avg": cohort_bins["avg"].round(2).tolist(),
        "spark_eff": cohort_bins["eff"].round(3).tolist(),
        "spark_disc": [round(float(x), 2) for x in disc_counts],
        "top_cat": top_cat,
        "top_cat_share": top_cat_share,
        "top_tier": top_tier,
        "top_tier_avg": top_tier_avg,
        "top_format": top_format,
        "top_format_avg": top_format_avg,
    }


@st.cache_data(max_entries=32, show_spinner=False)
def compute_overview_bundle(path_str: str, mtime_ns: int, fkey: FilterKey) -> dict[str, Any]:
    full_df = load_dataset(path_str, mtime_ns)
    filtered = filter_dataframe(full_df, fkey)
    total_sales = float(filtered["Item_Outlet_Sales"].sum())

    cat_agg = (
        filtered.groupby("Item_Type", as_index=False)
        .agg(
            Total=("Item_Outlet_Sales", "sum"),
            Average=("Item_Outlet_Sales", "mean"),
            Lines=("Item_Identifier", "count"),
            Avg_MRP=("Item_MRP", "mean"),
            Avg_Discount=("Discount_Percent", "mean"),
            Efficiency=("Sales_Per_MRP", "mean"),
        )
        .reset_index(drop=True)
    )
    cat_agg["Share"] = (cat_agg["Total"] / total_sales * 100.0).round(2) if total_sales else 0.0
    cat_agg["Total_L"] = (cat_agg["Total"] / 1e5).round(2)
    cat_agg["Average_R"] = cat_agg["Average"].round(2)

    mix_df = filtered.groupby("Outlet_Type", as_index=False).agg(
        Revenue=("Item_Outlet_Sales", "sum"),
        Lines=("Item_Identifier", "count"),
    )

    tier_avg = (
        filtered.pivot_table(
            index="Outlet_Location_Type",
            columns="Item_Fat_Content",
            values="Item_Outlet_Sales",
            aggfunc="mean",
            fill_value=0.0,
        )
        .round(2)
        .reset_index()
    )
    tier_sum = (
        filtered.pivot_table(
            index="Outlet_Location_Type",
            columns="Item_Fat_Content",
            values="Item_Outlet_Sales",
            aggfunc="sum",
            fill_value=0.0,
        )
        .div(1e5)
        .round(2)
        .reset_index()
    )

    return {
        "cat_agg": cat_agg,
        "mix_df": mix_df,
        "tier_avg": tier_avg,
        "tier_sum": tier_sum,
        "total_sales": total_sales,
        "total_lines": len(filtered),
    }


@st.cache_data(max_entries=32, show_spinner=False)
def compute_pricing_bundle(path_str: str, mtime_ns: int, fkey: FilterKey) -> dict[str, Any]:
    full_df = load_dataset(path_str, mtime_ns)
    filtered = filter_dataframe(full_df, fkey)

    slabs = sorted(filtered["Discount_Percent"].dropna().unique().tolist())
    box_labels: list[str] = []
    box_rows: list[list[float]] = []
    stats_records: list[dict[str, float | int | str]] = []
    for slab in slabs:
        vals = filtered.loc[filtered["Discount_Percent"] == slab, "Item_Outlet_Sales"].to_numpy()
        if len(vals) == 0:
            continue
        q0, q1, q2, q3, q4 = np.percentile(vals, [0, 25, 50, 75, 100])
        lbl = f"{round(float(slab))}%"
        box_labels.append(lbl)
        box_rows.append([round(float(v), 2) for v in (q0, q1, q2, q3, q4)])
        stats_records.append(
            {
                "Discount": lbl,
                "Lines": len(vals),
                "Min": round(float(q0), 2),
                "Q1": round(float(q1), 2),
                "Median": round(float(q2), 2),
                "Q3": round(float(q3), 2),
                "Max": round(float(q4), 2),
            }
        )
    box_stats_df = pd.DataFrame(stats_records)

    sample_n = min(2500, len(filtered))
    scatter_df = (
        filtered.sample(sample_n, random_state=42)[
            ["Item_Identifier", "Item_Type", "Outlet_Type", "Item_MRP", "Item_Outlet_Sales", "Discount_Percent"]
        ].reset_index(drop=True)
        if sample_n > 0
        else pd.DataFrame(
            columns=["Item_Identifier", "Item_Type", "Outlet_Type", "Item_MRP", "Item_Outlet_Sales", "Discount_Percent"]
        )
    )
    mrp_corr = safe_pearson_corr(filtered["Item_MRP"], filtered["Item_Outlet_Sales"])

    raw_cols = [c for c, _ in NUMERIC_CORR_COLUMNS]
    labels = [lbl for _, lbl in NUMERIC_CORR_COLUMNS]
    corr_matrix = filtered[raw_cols].corr()
    corr_heat_data: list[dict[str, Any]] = []
    for row_i in range(len(labels)):
        for col_j in range(len(labels)):
            raw_val = corr_matrix.iloc[row_i, col_j]
            is_valid = pd.notna(raw_val) and math.isfinite(float(raw_val))
            num_val = round(float(raw_val), 2) if is_valid else 0.0
            r_text = f"{float(raw_val):+.2f}" if is_valid else "N/A"
            corr_heat_data.append(
                {
                    "value": [col_j, row_i, num_val],
                    "name": html.escape(f"{labels[row_i]} × {labels[col_j]}: r = {r_text}"),
                    "label": {"formatter": r_text},
                }
            )

    return {
        "box_labels": box_labels,
        "box_rows": box_rows,
        "box_stats_df": box_stats_df,
        "scatter_df": scatter_df,
        "sample_n": sample_n,
        "total_n": len(filtered),
        "mrp_corr": mrp_corr,
        "corr_labels": labels,
        "corr_heat_data": corr_heat_data,
    }


@st.cache_data(max_entries=32, show_spinner=False)
def compute_outlet_bundle(path_str: str, mtime_ns: int, fkey: FilterKey) -> dict[str, Any]:
    full_df = load_dataset(path_str, mtime_ns)
    filtered = filter_dataframe(full_df, fkey)
    total_sales = float(filtered["Item_Outlet_Sales"].sum())

    tier_order = sorted(filtered["Outlet_Location_Type"].dropna().unique().tolist())
    size_order = [s for s in ["Small", "Medium", "High"] if s in set(filtered["Outlet_Size"].dropna().unique())]
    pivot = (
        filtered.pivot_table(
            index="Outlet_Location_Type",
            columns="Outlet_Size",
            values="Item_Outlet_Sales",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(index=tier_order, columns=size_order, fill_value=0.0)
        .div(1e5)
    )
    max_cell = float(pivot.to_numpy().max()) if pivot.size else 1.0
    matrix_points = [
        {
            "value": [c_j, r_i, round(float(pivot.loc[tier, size]), 2)],
            "name": html.escape(f"{tier} · {size}: ₹{float(pivot.loc[tier, size]):.2f} L"),
        }
        for r_i, tier in enumerate(tier_order)
        for c_j, size in enumerate(size_order)
    ]

    yearly = (
        filtered.groupby("Outlet_Establishment_Year", as_index=False)["Item_Outlet_Sales"]
        .mean()
        .sort_values("Outlet_Establishment_Year")
    )
    yearly["Year"] = yearly["Outlet_Establishment_Year"].astype(str)
    yearly["Avg_Sale"] = yearly["Item_Outlet_Sales"].round(2)

    outlet_board = (
        filtered.groupby("Outlet_Identifier", as_index=False)
        .agg(
            Top_Format=("Outlet_Type", mode_value),
            Top_Tier=("Outlet_Location_Type", mode_value),
            Top_Size=("Outlet_Size", mode_value),
            Total_Sales=("Item_Outlet_Sales", "sum"),
            Avg_Sale=("Item_Outlet_Sales", "mean"),
            Lines=("Item_Identifier", "count"),
            Avg_Discount=("Discount_Percent", "mean"),
            Efficiency=("Sales_Per_MRP", "mean"),
        )
        .sort_values("Total_Sales", ascending=False)
        .reset_index(drop=True)
    )
    outlet_board["Share"] = (outlet_board["Total_Sales"] / total_sales * 100.0).round(2) if total_sales else 0.0
    outlet_board["Action"] = ":material/visibility: Inspect"

    return {
        "tier_order": tier_order,
        "size_order": size_order,
        "matrix_points": matrix_points,
        "max_cell": max_cell,
        "yearly": yearly[["Year", "Avg_Sale"]],
        "outlet_board": outlet_board,
    }


@st.cache_data(max_entries=32, show_spinner=False)
def compute_summary_stats(path_str: str, mtime_ns: int, fkey: FilterKey) -> pd.DataFrame:
    full_df = load_dataset(path_str, mtime_ns)
    filtered = filter_dataframe(full_df, fkey)
    return filtered.describe().T.round(2).reset_index().rename(columns={"index": "Feature"})


def clear_all_data_caches() -> None:
    load_dataset.clear()
    load_cleaning_report.clear()
    compute_core_bundle.clear()
    compute_overview_bundle.clear()
    compute_pricing_bundle.clear()
    compute_outlet_bundle.clear()
    compute_summary_stats.clear()


def sanitize_query_params(
    param_allowlists: dict[str, list[str]],
    view_options: list[str],
) -> None:
    """Drop invalid/tampered URL query params before bound widgets initialize."""
    for key, allowed in param_allowlists.items():
        raw_vals = st.query_params.get_all(key)
        if not raw_vals:
            continue
        cleaned = sanitize_query_values(raw_vals, allowed)
        if cleaned != raw_vals:
            if cleaned:
                st.query_params[key] = cleaned
            else:
                del st.query_params[key]

    if "view" in st.query_params:
        raw_view = st.query_params.get("view", "")
        mapped = VIEW_BY_KEY.get(raw_view)
        if mapped is None or mapped not in view_options:
            del st.query_params["view"]
        elif mapped != raw_view:
            st.query_params["view"] = mapped


def _safe_click_row(click: Any, length: int) -> int | None:
    if click is None:
        return None
    try:
        idx = int(click.row)
    except (AttributeError, TypeError, ValueError):
        return None
    return idx if 0 <= idx < length else None


# ---------------------------------------------------------------------------
# Inspector drawers (metric guide, outlet drill-down, transaction record)
# ---------------------------------------------------------------------------
@st.dialog("Metric definitions", width="medium", position="right", icon=":material/menu_book:")
def open_metric_guide() -> None:
    st.caption("Calculations match the cleaned synthetic dataset generated by 1_generate_data.py and 2_clean_data.py.")
    st.table(
        {
            "Total revenue": "Sum of `Item_Outlet_Sales` across all matching order lines (displayed in ₹ Lakhs / Crores).",
            "Avg sale / line": "Arithmetic mean of `Item_Outlet_Sales` compared against the full dataset baseline.",
            "Sales / MRP ratio": "Derived column `Sales_Per_MRP` (`Item_Outlet_Sales / Item_MRP`). Values above 1.0x sell above listed MRP.",
            "Average discount": "Mean of `Discount_Percent` (`Discount_Rate × 100`) across matching lines.",
            "Outlet age": "`2026 - Outlet_Establishment_Year`, clipped at 0.",
            "Data note": "All figures are synthetic and do not represent official Blinkit sales.",
        },
        border="horizontal",
        alt="Metric definitions and calculation formulas",
    )


@st.dialog("Outlet details", width="medium", position="right", icon=":material/storefront:")
def open_outlet_drawer(outlet_id: str, active_df: pd.DataFrame, theme_type: str) -> None:
    subset = active_df[active_df["Outlet_Identifier"] == outlet_id]
    if subset.empty:
        st.info("No rows match this outlet under the current filters.")
        return

    dtokens = chart_tokens(theme_type)
    top_format = mode_value(subset["Outlet_Type"])
    top_tier = mode_value(subset["Outlet_Location_Type"])
    top_size = mode_value(subset["Outlet_Size"])
    n_formats = int(subset["Outlet_Type"].nunique())

    st.subheader(f"{outlet_id} — {top_format}", anchor=False)
    with st.container(horizontal=True):
        st.badge(f"Top tier: {top_tier}", color="green", icon=":material/location_on:")
        st.badge(f"Top size: {top_size}", color="gray", icon=":material/straighten:")
        st.badge(
            f"{n_formats} format(s) in synthetic rows",
            color="gray",
            icon=":material/storefront:",
        )
    st.caption(
        "Aggregated across all filtered rows for this Outlet ID. Dominant labels reflect the most frequent "
        "values because the synthetic generator assigns store attributes per row."
    )

    with st.grid(3, gap="small"):
        st.metric("Revenue", format_inr(float(subset["Item_Outlet_Sales"].sum())), border=True, height="stretch")
        st.metric("Avg sale", f"₹{subset['Item_Outlet_Sales'].mean():,.2f}", border=True, height="stretch")
        st.metric("Lines", f"{len(subset):,}", border=True, height="stretch")

    top_cats = (
        subset.groupby("Item_Type", as_index=False)["Item_Outlet_Sales"]
        .sum()
        .sort_values("Item_Outlet_Sales", ascending=False)
        .head(6)
        .sort_values("Item_Outlet_Sales", ascending=True)
    )
    top_cats["Item_Outlet_Sales"] = top_cats["Item_Outlet_Sales"].round(2)

    st.caption("Top categories in this outlet")
    cat_grad = linear_gradient(0, 0, 1, 0, dtokens["primary"], dtokens["primary_end"])
    muted_cat_grad = linear_gradient(0, 0, 1, 0, dtokens["primary_muted_start"], dtokens["primary_muted_end"])
    bar_items = [
        {
            "value": float(val),
            "itemStyle": {
                "color": cat_grad if idx >= len(top_cats) - 2 else muted_cat_grad,
                "borderRadius": [0, 7, 7, 0],
            },
        }
        for idx, val in enumerate(top_cats["Item_Outlet_Sales"].tolist())
    ]

    st.echarts_chart(
        apply_base_chart_style(
            {
                "grid": {"left": 8, "right": 68, "top": 10, "bottom": 14, "containLabel": True},
                "tooltip": apple_tooltip(dtokens, trigger="axis", axis_pointer="shadow", value_formatter="₹%.2f"),
                "dataset": {"source": top_cats},
                "xAxis": {"type": "value", "show": False},
                "yAxis": {
                    "type": "category",
                    "data": top_cats["Item_Type"].tolist(),
                    "axisLine": {"show": False},
                    "axisTick": {"show": False},
                    "axisLabel": apple_text_style(dtokens, color_key="text", size=11.5),
                },
                "series": [
                    {
                        "type": "bar",
                        "name": "Revenue",
                        "data": bar_items,
                        "barMaxWidth": 22,
                        "label": {
                            "show": True,
                            "position": "right",
                            "formatter": "₹%.0f",
                            "color": dtokens["text"],
                            "fontWeight": 600,
                            "fontFamily": APPLE_FONT_STACK,
                            "fontSize": 11.5,
                        },
                        "emphasis": {"focus": "series"},
                    }
                ],
            },
            dtokens,
            drawer=True,
        ),
        height=240,
        alt=f"Top six categories by revenue in outlet {outlet_id}",
    )

    disc_dist = (
        subset.groupby("Discount_Percent", as_index=False)["Item_Outlet_Sales"]
        .mean()
        .sort_values("Discount_Percent")
    )
    disc_dist["Slab"] = disc_dist["Discount_Percent"].map(lambda v: f"{round(float(v))}%")
    disc_dist["Avg_Sale"] = disc_dist["Item_Outlet_Sales"].round(2)

    st.caption("Average sale by discount slab")
    st.echarts_chart(
        apply_base_chart_style(
            {
                "grid": {"left": 8, "right": 16, "top": 14, "bottom": 22, "containLabel": True},
                "tooltip": apple_tooltip(dtokens, trigger="axis", axis_pointer="shadow", value_formatter="₹%.2f"),
                "dataset": {"source": disc_dist[["Slab", "Avg_Sale"]]},
                "xAxis": {
                    "type": "category",
                    "axisLine": {"lineStyle": {"color": dtokens["axis_line"]}},
                    "axisTick": {"show": False},
                    "axisLabel": apple_text_style(dtokens, size=11),
                },
                "yAxis": {
                    "type": "value",
                    "axisLabel": {**apple_text_style(dtokens, size=11), "formatter": "₹%.0f"},
                    "splitLine": {"lineStyle": {"color": dtokens["grid_line"], "type": "dashed"}},
                },
                "series": [
                    {
                        "type": "bar",
                        "name": "Avg sale",
                        "encode": {"x": "Slab", "y": "Avg_Sale"},
                        "barMaxWidth": 32,
                        "itemStyle": {
                            "color": linear_gradient(0, 0, 0, 1, dtokens["primary_end"], dtokens["primary"]),
                            "borderRadius": [7, 7, 0, 0],
                        },
                        "emphasis": {"focus": "series"},
                    }
                ],
            },
            dtokens,
            drawer=True,
        ),
        height=210,
        alt=f"Average item sale across discount slabs for outlet {outlet_id}",
    )


@st.dialog("Transaction record", width="small", position="right", icon=":material/receipt_long:")
def open_record_drawer(row: pd.Series) -> None:
    st.subheader(f"{row['Item_Identifier']} — {row['Item_Type']}", anchor=False)
    st.badge(str(row["Outlet_Type"]), color="green")
    st.table(
        {
            "Outlet ID": str(row["Outlet_Identifier"]),
            "Location tier": str(row["Outlet_Location_Type"]),
            "Outlet size": str(row["Outlet_Size"]),
            "Opened / age": f"{int(row['Outlet_Establishment_Year'])} ({int(row['Outlet_Age'])} yrs)",
            "Fat content": str(row["Item_Fat_Content"]),
            "Item weight": f"{float(row['Item_Weight']):.2f} kg",
            "Visibility": f"{float(row['Item_Visibility']):.4f}",
            "Item MRP": f"₹{float(row['Item_MRP']):,.2f}",
            "Discount": f"{float(row['Discount_Percent']):.1f}%",
            "Outlet sales": f"₹{float(row['Item_Outlet_Sales']):,.2f}",
            "Sales / MRP": f"{float(row['Sales_Per_MRP']):.3f}x",
        },
        border="horizontal",
        alt=f"Full details for transaction {row['Item_Identifier']}",
    )


def regenerate_pipeline() -> None:
    try:
        with st.spinner("Running 1_generate_data.py and 2_clean_data.py..."):
            run_pipeline(force=True)
            clear_all_data_caches()
        st.session_state["pipeline_notice"] = ("success", "Dataset regenerated and cleaned.")
    except (OSError, RuntimeError, TimeoutError) as exc:
        st.session_state["pipeline_notice"] = ("error", f"Pipeline run failed: {safe_error_message(exc)}")


# ---------------------------------------------------------------------------
# Isolated `@st.fragment` cards for instant local interactions
# ---------------------------------------------------------------------------
@st.fragment
def category_revenue_fragment(
    cat_agg: pd.DataFrame,
    chart_height: int,
    theme_type: str,
) -> None:
    tokens = chart_tokens(theme_type)
    with st.card(
        "Category revenue",
        icon=":material/bar_chart:",
        caption="Ranked across selected product categories",
        help="Switch between total revenue and average sale per line. Top 3 categories carry the emerald gradient highlight.",
        key="card_cat_revenue",
    ) as cat_card:
        cat_metric_mode = cat_card.header_extras.segmented_control(
            "Category metric",
            ["Total", "Average"],
            default="Total",
            required=True,
            key="cat_metric_mode",
            label_visibility="collapsed",
        )
        cat_action = cat_card.header_extras.menu_button(
            ":material/more_vert:",
            ["Metric definitions"],
            type="tertiary",
            help="More options",
            key="cat_card_menu",
        )
        if cat_action == "Metric definitions":
            open_metric_guide()

        metric_col = "Total" if cat_metric_mode == "Total" else "Average"
        ranked = cat_agg.sort_values(metric_col, ascending=False).reset_index(drop=True)
        plot_cat = ranked.sort_values(metric_col, ascending=True).reset_index(drop=True)
        x_col = "Total_L" if metric_col == "Total" else "Average_R"
        mean_val = float(plot_cat[x_col].mean())
        value_fmt = "₹%.2f L" if metric_col == "Total" else "₹%.2f"
        label_fmt = "₹%.2fL" if metric_col == "Total" else "₹%.2f"
        axis_fmt = "₹%.1fL" if metric_col == "Total" else "₹%.0f"
        mean_label = f"Mean ₹{mean_val:.2f}L" if metric_col == "Total" else f"Mean ₹{mean_val:.2f}"

        top3_names = set(ranked["Item_Type"].head(3).tolist())
        top_grad = linear_gradient(0, 0, 1, 0, tokens["primary"], tokens["primary_end"])
        muted_grad = linear_gradient(0, 0, 1, 0, tokens["primary_muted_start"], tokens["primary_muted_end"])

        bar_data = [
            {
                "value": float(row[x_col]),
                "itemStyle": {
                    "color": top_grad if row["Item_Type"] in top3_names else muted_grad,
                    "borderRadius": [0, 8, 8, 0],
                },
            }
            for _, row in plot_cat.iterrows()
        ]
        cat_display_df = plot_cat[["Item_Type", "Total_L", "Average_R", "Lines", "Share"]].rename(
            columns={
                "Item_Type": "Category",
                "Total_L": "Revenue (₹ L)",
                "Average_R": "Avg sale (₹)",
                "Lines": "Order lines",
                "Share": "Share (%)",
            }
        )
        cat_top_name = str(ranked.iloc[0]["Item_Type"])
        cat_top_val = (
            format_inr(float(ranked.iloc[0]["Total"]))
            if metric_col == "Total"
            else f"₹{float(ranked.iloc[0]['Average']):,.2f}"
        )

        st.echarts_chart(
            apply_base_chart_style(
                {
                    "grid": {"left": 8, "right": 88, "top": 40, "bottom": 18, "containLabel": True},
                    "tooltip": apple_tooltip(tokens, trigger="axis", axis_pointer="shadow", value_formatter=value_fmt),
                    "dataset": {"source": cat_display_df},
                    "xAxis": {
                        "type": "value",
                        "axisLabel": {**apple_text_style(tokens, size=11), "formatter": axis_fmt},
                        "splitLine": {"lineStyle": {"color": tokens["grid_line"], "type": "dashed"}},
                    },
                    "yAxis": {
                        "type": "category",
                        "data": plot_cat["Item_Type"].tolist(),
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": apple_text_style(tokens, color_key="text", size=11.5),
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": "Revenue (₹ L)" if metric_col == "Total" else "Avg sale (₹)",
                            "data": bar_data,
                            "barMaxWidth": 19,
                            "z": 3,
                            "emphasis": {"focus": "series"},
                            "label": {
                                "show": True,
                                "position": "right",
                                "formatter": label_fmt,
                                "color": tokens["text"],
                                "fontFamily": APPLE_FONT_STACK,
                                "fontWeight": 550,
                                "fontSize": 11,
                            },
                            "markLine": {
                                "symbol": ["none", "none"],
                                "silent": True,
                                "z": 1,
                                "lineStyle": {"color": tokens["primary"], "type": "dashed", "width": 1.2, "opacity": 0.55},
                                "label": apple_mark_line_label(tokens, mean_label, position="end"),
                                "data": [{"xAxis": round(mean_val, 2)}],
                            },
                        }
                    ],
                },
                tokens,
            ),
            height=chart_height,
            alt=f"{cat_metric_mode} sales by item category, led by {cat_top_name} at {cat_top_val}",
        )


@st.fragment
def format_mix_fragment(
    mix_df: pd.DataFrame,
    total_sales: float,
    total_lines: int,
    chart_height: int,
    theme_type: str,
) -> None:
    tokens = chart_tokens(theme_type)
    with st.card(
        "Format mix",
        icon=":material/donut_large:",
        caption="Share contributed by each retail format",
        help="Toggle between revenue share and SKU order-line count.",
        key="card_format_mix",
    ) as mix_card:
        mix_mode = mix_card.header_extras.segmented_control(
            "Mix metric",
            ["Revenue", "Lines"],
            default="Revenue",
            required=True,
            key="mix_metric_mode",
            label_visibility="collapsed",
        )
        sorted_mix = mix_df.sort_values(mix_mode, ascending=False).reset_index(drop=True)
        mix_val_col = "Revenue" if mix_mode == "Revenue" else "Lines"
        mix_sum = float(sorted_mix[mix_val_col].sum()) or 1.0
        center_val = format_inr(total_sales) if mix_mode == "Revenue" else f"{total_lines:,}"
        center_sub = "Total revenue" if mix_mode == "Revenue" else "Order lines"
        mix_top = str(sorted_mix.iloc[0]["Outlet_Type"])
        mix_top_pct = float(sorted_mix.iloc[0][mix_val_col]) / mix_sum * 100.0

        pie_source = pd.DataFrame(
            {
                "Outlet_Type": [
                    html.escape(f"{row['Outlet_Type']} ({float(row[mix_val_col]) / mix_sum * 100.0:.1f}%)")
                    for _, row in sorted_mix.iterrows()
                ],
                "Value": sorted_mix[mix_val_col].round(2).tolist(),
            }
        )

        st.echarts_chart(
            apply_base_chart_style(
                {
                    "tooltip": apple_tooltip(
                        tokens,
                        trigger="item",
                        formatter="{b}: {c}" if mix_mode == "Lines" else "{b}: ₹{c}",
                    ),
                    "legend": {
                        "bottom": 4,
                        "left": "center",
                        "icon": "roundRect",
                        "itemWidth": 10,
                        "itemHeight": 10,
                        "itemGap": 12,
                        "textStyle": apple_text_style(tokens, color_key="text", size=11.5),
                    },
                    "graphic": [
                        {
                            "type": "text",
                            "left": "center",
                            "top": "38%",
                            "style": {
                                "text": center_val,
                                "fontSize": 24,
                                "fontWeight": 700,
                                "fontFamily": APPLE_FONT_STACK,
                                "fill": tokens["text"],
                            },
                        },
                        {
                            "type": "text",
                            "left": "center",
                            "top": "47%",
                            "style": {
                                "text": center_sub,
                                "fontSize": 12,
                                "fontWeight": 500,
                                "fontFamily": APPLE_FONT_STACK,
                                "fill": tokens["muted"],
                            },
                        },
                    ],
                    "dataset": {"source": pie_source},
                    "series": [
                        {
                            "type": "pie",
                            "name": mix_mode,
                            "radius": ["56%", "78%"],
                            "center": ["50%", "42%"],
                            "padAngle": 3,
                            "itemStyle": {
                                "borderRadius": 8,
                                "borderColor": tokens["surface"],
                                "borderWidth": 2,
                            },
                            "encode": {"itemName": "Outlet_Type", "value": "Value"},
                            "label": {"show": False},
                            "labelLine": {"show": False},
                            "emphasis": {
                                "scale": True,
                                "scaleSize": 6,
                                "itemStyle": {
                                    "shadowBlur": 14,
                                    "shadowColor": "rgba(0, 0, 0, 0.22)",
                                },
                            },
                        }
                    ],
                },
                tokens,
            ),
            height=chart_height,
            alt=f"Outlet format {mix_mode.lower()} share, led by {mix_top} at {mix_top_pct:.1f}%",
        )


@st.fragment
def tier_fat_fragment(
    tier_avg: pd.DataFrame,
    tier_sum: pd.DataFrame,
    top_tier: str,
    theme_type: str,
) -> None:
    tokens = chart_tokens(theme_type)
    with st.card(
        "Tier & fat content",
        icon=":material/stacked_bar_chart:",
        caption="Low Fat vs. Regular performance across market tiers",
        key="card_tier_fat",
    ) as tier_card:
        tier_mode = tier_card.header_extras.segmented_control(
            "Tier metric",
            ["Avg sale", "Total revenue"],
            default="Avg sale",
            required=True,
            key="tier_metric_mode",
            label_visibility="collapsed",
        )
        if tier_mode == "Avg sale":
            tier_pivot = tier_avg
            y_fmt = "₹%.0f"
            tip_fmt = "₹%.2f"
        else:
            tier_pivot = tier_sum
            y_fmt = "₹%.1fL"
            tip_fmt = "₹%.2f L"

        fat_cols = [c for c in tier_pivot.columns if c != "Outlet_Location_Type"]
        series_gradients = [
            linear_gradient(0, 0, 0, 1, tokens["primary_end"], tokens["primary"]),
            linear_gradient(0, 0, 0, 1, tokens["teal_end"], tokens["teal"]),
            linear_gradient(0, 0, 0, 1, tokens["amber_end"], tokens["amber"]),
        ]

        st.echarts_chart(
            apply_base_chart_style(
                {
                    "legend": {
                        "top": 2,
                        "right": 8,
                        "icon": "roundRect",
                        "itemWidth": 10,
                        "itemHeight": 10,
                        "textStyle": apple_text_style(tokens, color_key="text", size=11.5),
                    },
                    "grid": {"left": 12, "right": 16, "top": 44, "bottom": 18, "containLabel": True},
                    "tooltip": apple_tooltip(tokens, trigger="axis", axis_pointer="shadow", value_formatter=tip_fmt),
                    "dataset": {"source": tier_pivot},
                    "xAxis": {
                        "type": "category",
                        "axisLine": {"lineStyle": {"color": tokens["axis_line"]}},
                        "axisTick": {"show": False},
                        "axisLabel": apple_text_style(tokens, color_key="text", size=12),
                    },
                    "yAxis": {
                        "type": "value",
                        "axisLabel": {**apple_text_style(tokens, size=11), "formatter": y_fmt},
                        "splitLine": {"lineStyle": {"color": tokens["grid_line"], "type": "dashed"}},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": col,
                            "encode": {"x": "Outlet_Location_Type", "y": col},
                            "barMaxWidth": 46,
                            "barGap": "24%",
                            "itemStyle": {
                                "color": series_gradients[idx % len(series_gradients)],
                                "borderRadius": [8, 8, 0, 0],
                            },
                            "emphasis": {"focus": "series"},
                            "label": {
                                "show": True,
                                "position": "top",
                                "formatter": y_fmt,
                                "color": tokens["text"],
                                "fontFamily": APPLE_FONT_STACK,
                                "fontWeight": 600,
                                "fontSize": 11,
                            },
                        }
                        for idx, col in enumerate(fat_cols)
                    ],
                },
                tokens,
            ),
            height=300,
            alt=f"{tier_mode} split by location tier and fat content, highest in {top_tier}",
        )


@st.fragment
def transactions_fragment(filtered: pd.DataFrame) -> None:
    with st.card(
        "Filtered transactions",
        icon=":material/table_view:",
        caption="Search by Item ID, category, or outlet, sort any column, or inspect a single line",
        key="card_transactions",
    ) as table_card:
        search_query = table_card.header_extras.text_input(
            "Search transactions",
            placeholder="Search ID, category, outlet...",
            label_visibility="collapsed",
            key="explorer_search",
            width=220,
        )
        row_cap_label = table_card.header_extras.segmented_control(
            "Row limit",
            ["200", "1,000", "5,000"],
            default="200",
            required=True,
            key="explorer_row_cap",
            label_visibility="collapsed",
        )
        row_cap = int(str(row_cap_label).replace(",", ""))

        display_df = filtered
        q = (search_query or "").strip().lower()
        if q:
            search_mask = (
                display_df["Item_Identifier"].astype(str).str.lower().str.contains(q, regex=False)
                | display_df["Item_Type"].astype(str).str.lower().str.contains(q, regex=False)
                | display_df["Outlet_Identifier"].astype(str).str.lower().str.contains(q, regex=False)
                | display_df["Outlet_Type"].astype(str).str.lower().str.contains(q, regex=False)
            )
            display_df = display_df.loc[search_mask]

        table_view = display_df.head(row_cap).reset_index(drop=True).copy()
        table_view["Inspect"] = ":material/visibility: View"

        def on_row_inspect() -> None:
            idx = _safe_click_row(st.session_state.get("tx_row_action"), len(table_view))
            if idx is not None:
                open_record_drawer(table_view.iloc[idx])

        if table_view.empty:
            st.info(
                f'No rows match "{search_query}". Clear the search box to restore matching rows.',
                icon=":material/search:",
            )
        else:
            st.caption(f"Showing {len(table_view):,} of {len(display_df):,} matching rows")
            st.dataframe(
                table_view[
                    [
                        "Item_Identifier",
                        "Inspect",
                        "Item_Type",
                        "Item_Fat_Content",
                        "Outlet_Identifier",
                        "Outlet_Type",
                        "Outlet_Location_Type",
                        "Outlet_Size",
                        "Item_MRP",
                        "Discount_Percent",
                        "Item_Outlet_Sales",
                        "Sales_Per_MRP",
                    ]
                ],
                hide_index=True,
                height=390,
                column_config={
                    "Item_Identifier": st.column_config.TextColumn("Item ID", pinned=True),
                    "Inspect": st.column_config.ButtonColumn(
                        "Record",
                        on_click=on_row_inspect,
                        key="tx_row_action",
                        type="tertiary",
                        pinned=True,
                    ),
                    "Item_Type": st.column_config.TextColumn("Category"),
                    "Item_Fat_Content": st.column_config.TextColumn("Fat"),
                    "Outlet_Identifier": st.column_config.TextColumn("Outlet"),
                    "Outlet_Type": st.column_config.TextColumn("Format"),
                    "Outlet_Location_Type": st.column_config.TextColumn("Tier"),
                    "Outlet_Size": st.column_config.TextColumn("Size"),
                    "Item_MRP": st.column_config.NumberColumn("MRP", format="₹%.2f"),
                    "Discount_Percent": st.column_config.ProgressColumn(
                        "Discount", min_value=0, max_value=25, format="%.0f%%"
                    ),
                    "Item_Outlet_Sales": st.column_config.NumberColumn("Sales", format="₹%.2f"),
                    "Sales_Per_MRP": st.column_config.NumberColumn("Sales / MRP", format="%.3fx"),
                },
                alt="Filtered retail transactions preview with search, sorting, and row inspection",
            )

        export_bytes = (
            sanitize_csv_for_export(display_df).to_csv(index=False).encode("utf-8") if not display_df.empty else b""
        )
        st.download_button(
            "Download filtered CSV",
            data=export_bytes,
            file_name="blinkit_filtered_data.csv",
            mime="text/csv",
            icon=":material/download:",
            type="primary",
            disabled=display_df.empty,
        )


# ---------------------------------------------------------------------------
# Bootstrap dataset & session defaults
# ---------------------------------------------------------------------------
try:
    run_pipeline(force=False)
    clean_mtime_ns = CLEAN_PATH.stat().st_mtime_ns
    clean_path_str = str(CLEAN_PATH)
    full_df = load_dataset(clean_path_str, clean_mtime_ns)
except Exception as exc:
    st.error(
        "Could not load the cleaned dataset. Verify `1_generate_data.py` and `2_clean_data.py` run cleanly. "
        f"Details: {safe_error_message(exc)}",
        title="Data load failed",
        icon=":material/error:",
    )
    st.stop()

mrp_bounds = (float(np.floor(full_df["Item_MRP"].min())), float(np.ceil(full_df["Item_MRP"].max())))
disc_bounds = (float(full_df["Discount_Percent"].min()), float(full_df["Discount_Percent"].max()))

outlet_options = sorted(full_df["Outlet_Type"].dropna().unique().tolist())
tier_options = sorted(full_df["Outlet_Location_Type"].dropna().unique().tolist())
size_options = sorted(full_df["Outlet_Size"].dropna().unique().tolist())
fat_options = sorted(full_df["Item_Fat_Content"].dropna().unique().tolist())
item_options = sorted(full_df["Item_Type"].dropna().unique().tolist())

# Guard URL query params against tampered/stale values before rendering bound widgets.
sanitize_query_params(
    {
        "outlet_types": outlet_options,
        "tiers": tier_options,
        "sizes": size_options,
        "fat_contents": fat_options,
        "item_types": item_options,
    },
    VIEW_OPTIONS,
)

if "mrp_range" not in st.session_state:
    st.session_state["mrp_range"] = mrp_bounds
if "disc_range" not in st.session_state:
    st.session_state["disc_range"] = disc_bounds
if "selected_category" not in st.session_state:
    st.session_state["selected_category"] = None


def reset_all_filters() -> None:
    st.session_state["outlet_types"] = []
    st.session_state["tiers"] = []
    st.session_state["sizes"] = []
    st.session_state["fat_contents"] = []
    st.session_state["item_types"] = []
    st.session_state["mrp_range"] = mrp_bounds
    st.session_state["disc_range"] = disc_bounds
    st.session_state["selected_category"] = None


# ---------------------------------------------------------------------------
# macOS Unified Header Toolbar
# ---------------------------------------------------------------------------
if "pipeline_notice" in st.session_state:
    kind, msg = st.session_state.pop("pipeline_notice")
    if kind == "success":
        st.toast(msg, icon=":material/check_circle:")
    else:
        st.error(msg, title="Pipeline error", icon=":material/error:")

row_badge_text = (
    f"{len(full_df):,} Synthetic Rows" if len(full_df) < 1000 else f"{len(full_df) // 1000}K Synthetic Rows"
)

with st.container(key="header_bar"):
    header_left, header_right = st.columns([2.55, 2.45], vertical_alignment="center")
    with header_left:
        st.title("Blinkit retail analytics", icon=":material/storefront:", anchor=False)
        st.html(
            '<div class="apple-title-meta">'
            '<span class="apple-status-pill">'
            '<span class="apple-status-dot" aria-hidden="true"></span>'
            f"{row_badge_text}"
            "</span>"
            '<span class="apple-provenance-inline">'
            "Quick-commerce pricing, discount &amp; outlet intelligence"
            "</span>"
            "</div>"
        )
    with header_right, st.container(
        horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"
    ):
        is_dark = THEME_TYPE == "dark"
        st.button(
            "Light" if is_dark else "Dark",
            icon=":material/light_mode:" if is_dark else ":material/dark_mode:",
            type="secondary",
            size="medium",
            key="theme_toggle_btn",
            help="Switch to Light Mode" if is_dark else "Switch to Dark Mode",
            on_click=toggle_theme_mode,
        )
        st.button(
            "Metric guide",
            icon=":material/menu_book:",
            type="tertiary",
            size="medium",
            key="open_metric_guide_btn",
            on_click=open_metric_guide,
        )
        st.button(
            "Reset filters",
            icon=":material/restart_alt:",
            type="tertiary",
            size="medium",
            key="reset_filters_header",
            on_click=reset_all_filters,
        )
        pipeline_action = st.menu_button(
            "Data",
            ["Refresh & clean dataset", "Metric definitions"],
            icon=":material/database:",
            type="secondary",
            size="medium",
            key="data_menu_btn",
        )
        if pipeline_action == "Refresh & clean dataset":
            regenerate_pipeline()
            st.rerun()
        elif pipeline_action == "Metric definitions":
            open_metric_guide()


# ---------------------------------------------------------------------------
# Floating Liquid Glass Filter Dock (URL-bound via bind="query-params")
# ---------------------------------------------------------------------------
with st.container(border=True, key="filter_dock"):
    fc_fmt, fc_tier, fc_size, fc_more = st.columns(
        [2.85, 1.15, 1.15, 1.15], gap="medium", vertical_alignment="bottom"
    )
    with fc_fmt:
        selected_outlets = st.pills(
            "Outlet format",
            outlet_options,
            selection_mode="multi",
            key="outlet_types",
            bind="query-params",
            size="medium",
            wrap=True,
            help="Leave empty to include all outlet formats.",
        )
    with fc_tier:
        selected_tiers = st.pills(
            "Location tier",
            tier_options,
            selection_mode="multi",
            key="tiers",
            bind="query-params",
            size="medium",
            wrap=True,
        )
    with fc_size:
        selected_sizes = st.pills(
            "Outlet size",
            size_options,
            selection_mode="multi",
            key="sizes",
            bind="query-params",
            size="medium",
            wrap=True,
        )

    extra_count = 0
    if st.session_state.get("fat_contents"):
        extra_count += 1
    if st.session_state.get("item_types"):
        extra_count += 1
    if tuple(st.session_state.get("mrp_range", mrp_bounds)) != mrp_bounds:
        extra_count += 1
    if tuple(st.session_state.get("disc_range", disc_bounds)) != disc_bounds:
        extra_count += 1

    popover_label = f"More filters · {extra_count}" if extra_count else "More filters"
    with fc_more, st.popover(popover_label, icon=":material/tune:", size="medium", width="stretch"):
        selected_fat = st.pills(
            "Fat content",
            fat_options,
            selection_mode="multi",
            key="fat_contents",
            bind="query-params",
        )
        selected_items = st.multiselect(
            "Item category",
            item_options,
            placeholder=f"All {len(item_options)} categories",
            key="item_types",
            bind="query-params",
        )
        mrp_range = st.slider(
            "Item MRP (₹)",
            min_value=mrp_bounds[0],
            max_value=mrp_bounds[1],
            step=1.0,
            format="₹%.0f",
            key="mrp_range",
        )
        disc_range = st.slider(
            "Discount (%)",
            min_value=disc_bounds[0],
            max_value=disc_bounds[1],
            step=5.0,
            format="%.0f%%",
            key="disc_range",
        )

filter_key: FilterKey = (
    tuple(sorted(str(x) for x in (selected_outlets or []))),
    tuple(sorted(str(x) for x in (selected_tiers or []))),
    tuple(sorted(str(x) for x in (selected_sizes or []))),
    tuple(sorted(str(x) for x in (selected_fat or []))),
    tuple(sorted(str(x) for x in (selected_items or []))),
    round(float(mrp_range[0]), 2),
    round(float(mrp_range[1]), 2),
    round(float(disc_range[0]), 2),
    round(float(disc_range[1]), 2),
)

core = compute_core_bundle(clean_path_str, clean_mtime_ns, filter_key)

active_summary_parts = []
if selected_outlets:
    active_summary_parts.append(f"{len(selected_outlets)} format(s)")
if selected_tiers:
    active_summary_parts.append(", ".join(selected_tiers))
if selected_sizes:
    active_summary_parts.append(", ".join(f"{s} size" for s in selected_sizes))
if selected_fat:
    active_summary_parts.append(", ".join(selected_fat))
if selected_items:
    active_summary_parts.append(f"{len(selected_items)} categories")
if tuple(mrp_range) != mrp_bounds:
    active_summary_parts.append(f"MRP ₹{mrp_range[0]:.0f}–₹{mrp_range[1]:.0f}")
if tuple(disc_range) != disc_bounds:
    active_summary_parts.append(f"Discount {disc_range[0]:.0f}%–{disc_range[1]:.0f}%")

filter_note = html.escape(" · ".join(active_summary_parts) if active_summary_parts else "All segments included")
row_share = (core["row_count"] / core["full_count"] * 100.0) if core["full_count"] else 0.0
outlet_label = f"{core.get('outlet_count', 0)} outlets" if not core["empty"] else "0 outlets"

st.html(
    '<div class="apple-slice-bar">'
    '<span>Synthetic dataset</span><span class="apple-slice-dot">·</span>'
    f'<span>Showing <strong>{core["row_count"]:,}</strong> of {core["full_count"]:,} lines ({row_share:.1f}%)</span>'
    '<span class="apple-slice-dot">·</span>'
    f"<span><strong>{outlet_label}</strong></span>"
    '<span class="apple-slice-dot">·</span>'
    f"<span>{filter_note}</span>"
    "</div>"
)

if core["empty"]:
    with st.container(border=True, key="empty_state"):
        st.subheader("No matching transactions", icon=":material/filter_list_off:", anchor=False)
        st.write(
            "Zero order lines match the active combination of filters. Remove a pill filter or reset all "
            f"filters to restore the full {core['full_count']:,}-row dataset."
        )
        st.button(
            "Reset all filters",
            icon=":material/restart_alt:",
            type="primary",
            key="reset_empty_state",
            on_click=reset_all_filters,
        )
    st.stop()

filtered = filter_dataframe(full_df, filter_key)


# ---------------------------------------------------------------------------
# 4-Column Apple Stocks / Fitness KPI Strip
# ---------------------------------------------------------------------------
with st.container(key="kpi_grid"), st.grid(4, gap="medium"):
    st.metric(
        "Total revenue",
        format_inr(core["total_sales"]),
        delta=f"{core['sales_share']:.1f}%",
        delta_color="off",
        delta_arrow="off",
        delta_description="of dataset",
        chart_data=core["spark_rev"],
        chart_type="area",
        border=True,
        height="stretch",
        help="Sum of Item_Outlet_Sales for matching lines; sparkline tracks 5-year outlet opening cohorts.",
    )
    st.metric(
        "Avg sale per line",
        f"₹{core['avg_sale']:,.2f}",
        delta=f"{core['avg_sale_delta']:+.2f}",
        delta_description="vs base",
        chart_data=core["spark_avg"],
        chart_type="line",
        border=True,
        height="stretch",
        help=(
            f"Mean Item_Outlet_Sales compared to the full {core['full_count']:,}-row baseline "
            f"(₹{core['baseline_avg']:,.2f}); sparkline tracks 5-year cohorts."
        ),
    )
    st.metric(
        "Sales / MRP ratio",
        f"{core['avg_eff']:.2f}x",
        delta=f"{core['eff_delta']:+.3f}x",
        delta_description="vs base",
        chart_data=core["spark_eff"],
        chart_type="line",
        border=True,
        height="stretch",
        help="Mean Sales_Per_MRP ratio compared to the full dataset baseline.",
    )
    st.metric(
        "Average discount",
        f"{core['avg_disc']:.1f}%",
        delta=f"{core['disc_delta']:+.1f} pts",
        delta_color="inverse",
        delta_description="vs base",
        chart_data=core["spark_disc"],
        chart_type="bar",
        border=True,
        height="stretch",
        help="Mean discount percentage (lower discount is colored green). Bars show revenue across discount slabs.",
    )


# ---------------------------------------------------------------------------
# Spotlight / Apple Intelligence Takeaway Strip
# ---------------------------------------------------------------------------
st.html(
    '<div class="apple-takeaway" role="status">'
    '<span class="apple-takeaway-chip">'
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M9 18h6"/><path d="M10 22h4"/>'
    '<path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/>'
    "</svg>"
    "Insight"
    "</span>"
    '<span class="apple-takeaway-text">'
    f'<strong>{html.escape(core["top_cat"])}</strong> leads revenue at <strong>{core["top_cat_share"]:.1f}%</strong> of this slice. '
    f'<strong>{html.escape(core["top_format"])}</strong> averages <strong>₹{core["top_format_avg"]:,.2f}</strong> per line, '
    f'and <strong>{html.escape(core["top_tier"])}</strong> stores lead market tiers at <strong>₹{core["top_tier_avg"]:,.2f}</strong>.'
    "</span>"
    "</div>"
)


# ---------------------------------------------------------------------------
# macOS Segmented View Switcher (URL-bound; executes active view only)
# ---------------------------------------------------------------------------
with st.container(key="view_switcher"):
    active_view = st.segmented_control(
        "Dashboard view",
        VIEW_OPTIONS,
        default=VIEW_OPTIONS[0],
        required=True,
        key="view",
        bind="query-params",
        label_visibility="collapsed",
        width="content",
    )
if active_view not in VIEW_OPTIONS:
    active_view = VIEW_OPTIONS[0]

tokens = chart_tokens(THEME_TYPE)


# ===========================================================================
# VIEW 1: Overview
# ===========================================================================
if active_view == VIEW_OPTIONS[0]:
    ov = compute_overview_bundle(clean_path_str, clean_mtime_ns, filter_key)
    chart_height = max(372, 56 + 24 * len(ov["cat_agg"]))

    col_cat, col_mix = st.columns([1.45, 1], gap="medium")
    with col_cat:
        category_revenue_fragment(ov["cat_agg"], chart_height, THEME_TYPE)
    with col_mix:
        format_mix_fragment(ov["mix_df"], ov["total_sales"], ov["total_lines"], chart_height, THEME_TYPE)

    tier_fat_fragment(ov["tier_avg"], ov["tier_sum"], core["top_tier"], THEME_TYPE)

    with st.card(
        "Category scorecard",
        icon=":material/leaderboard:",
        caption="Sortable revenue share, ticket size, discount, and Sales / MRP efficiency",
        key="card_scorecard",
    ):
        scorecard = (
            ov["cat_agg"]
            .sort_values("Total", ascending=False)[
                ["Item_Type", "Total", "Share", "Lines", "Average", "Avg_MRP", "Avg_Discount", "Efficiency"]
            ]
            .copy()
        )
        max_share = float(np.nan_to_num(scorecard["Share"].max(), nan=0.0)) if not scorecard.empty else 0.0
        st.dataframe(
            scorecard,
            hide_index=True,
            column_config={
                "Item_Type": st.column_config.TextColumn("Category", pinned=True),
                "Total": st.column_config.NumberColumn("Total revenue", format="₹%.0f"),
                "Share": st.column_config.ProgressColumn(
                    "Revenue share",
                    min_value=0,
                    max_value=max(10.0, max_share),
                    format="%.1f%%",
                ),
                "Lines": st.column_config.NumberColumn("Order lines", format="%d"),
                "Average": st.column_config.NumberColumn("Avg sale", format="₹%.2f"),
                "Avg_MRP": st.column_config.NumberColumn("Avg MRP", format="₹%.2f"),
                "Avg_Discount": st.column_config.NumberColumn("Avg discount", format="%.1f%%"),
                "Efficiency": st.column_config.NumberColumn("Sales / MRP", format="%.3fx"),
            },
            alt="Sortable category scorecard showing revenue, share, order lines, MRP, discount, and efficiency",
        )


# ===========================================================================
# VIEW 2: Pricing
# ===========================================================================
elif active_view == VIEW_OPTIONS[1]:
    pr = compute_pricing_bundle(clean_path_str, clean_mtime_ns, filter_key)
    p1, p2 = st.columns(2, gap="medium")

    with p1, st.card(
        "Sales by discount slab",
        icon=":material/percent:",
        caption="Five-number spread (min, Q1, median, Q3, max) per discount tier",
        key="card_boxplot",
    ):
        if pr["box_stats_df"].empty:
            st.info("No discount-slab values available in this slice.")
        else:
            highest_med_row = pr["box_stats_df"].sort_values("Median", ascending=False).iloc[0]
            st.echarts_chart(
                apply_base_chart_style(
                    {
                        "grid": {"left": 12, "right": 18, "top": 24, "bottom": 26, "containLabel": True},
                        "tooltip": apple_tooltip(tokens, trigger="item", value_formatter="₹%.2f"),
                        "xAxis": {
                            "type": "category",
                            "data": pr["box_labels"],
                            "boundaryGap": True,
                            "axisLine": {"lineStyle": {"color": tokens["axis_line"]}},
                            "axisTick": {"show": False},
                            "axisLabel": apple_text_style(tokens, color_key="text", size=11.5),
                        },
                        "yAxis": {
                            "type": "value",
                            "axisLabel": {**apple_text_style(tokens, size=11), "formatter": "₹%.0f"},
                            "splitLine": {"lineStyle": {"color": tokens["grid_line"], "type": "dashed"}},
                        },
                        "series": [
                            {
                                "name": "Sales spread",
                                "type": "boxplot",
                                "data": pr["box_rows"],
                                "boxWidth": ["28%", "52%"],
                                "itemStyle": {
                                    "color": tokens["primary_soft"],
                                    "borderColor": tokens["primary"],
                                    "borderWidth": 2,
                                },
                                "emphasis": {
                                    "itemStyle": {
                                        "borderColor": tokens["primary_end"],
                                        "borderWidth": 2.5,
                                        "shadowBlur": 12,
                                        "shadowColor": tokens["primary_soft"],
                                    }
                                },
                            }
                        ],
                    },
                    tokens,
                ),
                height=344,
                alt=(
                    f"Distribution of item sales across discount slabs; highest median is ₹{highest_med_row['Median']:.2f} "
                    f"at {highest_med_row['Discount']} discount"
                ),
            )

    with p2, st.card(
        "Item MRP vs. outlet sales",
        icon=":material/scatter_plot:",
        caption="Sampled up to 2,500 lines; toggle formats in legend or scroll to zoom",
        key="card_scatter",
    ):
        scatter_df = pr["scatter_df"]
        present_formats = sorted(scatter_df["Outlet_Type"].unique().tolist())

        datasets: list[dict[str, Any]] = [{"source": scatter_df}]
        scatter_series: list[dict[str, Any]] = []
        for idx, fmt in enumerate(present_formats, start=1):
            datasets.append(
                {
                    "transform": {
                        "type": "filter",
                        "config": {"dimension": "Outlet_Type", "=": fmt},
                    }
                }
            )
            scatter_series.append(
                {
                    "name": fmt,
                    "type": "scatter",
                    "datasetIndex": idx,
                    "symbolSize": 6.5,
                    "itemStyle": {"opacity": 0.62},
                    "emphasis": {
                        "focus": "series",
                        "scale": 1.65,
                        "itemStyle": {
                            "opacity": 1,
                            "borderColor": tokens["surface"],
                            "borderWidth": 1.5,
                            "shadowBlur": 12,
                            "shadowColor": tokens["primary_soft"],
                        },
                    },
                    "encode": {
                        "x": "Item_MRP",
                        "y": "Item_Outlet_Sales",
                        "tooltip": [
                            "Item_Identifier",
                            "Item_Type",
                            "Item_MRP",
                            "Discount_Percent",
                            "Item_Outlet_Sales",
                        ],
                    },
                }
            )

        corr_text = f"{pr['mrp_corr']:.2f}" if pr["mrp_corr"] is not None else "N/A"
        st.echarts_chart(
            apply_base_chart_style(
                {
                    "legend": {
                        "top": 2,
                        "icon": "circle",
                        "itemWidth": 9,
                        "itemHeight": 9,
                        "textStyle": apple_text_style(tokens, color_key="text", size=11),
                    },
                    "grid": {"left": 12, "right": 18, "top": 42, "bottom": 30, "containLabel": True},
                    "tooltip": apple_tooltip(tokens, trigger="item"),
                    "dataZoom": [{"type": "inside", "xAxisIndex": 0}, {"type": "inside", "yAxisIndex": 0}],
                    "dataset": datasets,
                    "xAxis": {
                        "type": "value",
                        "name": "MRP (₹)",
                        "nameLocation": "middle",
                        "nameGap": 22,
                        "nameTextStyle": apple_text_style(tokens, size=11),
                        "axisLine": {"lineStyle": {"color": tokens["axis_line"]}},
                        "axisLabel": {**apple_text_style(tokens, size=11), "formatter": "₹%.0f"},
                        "splitLine": {"lineStyle": {"color": tokens["grid_line"], "type": "dashed"}},
                    },
                    "yAxis": {
                        "type": "value",
                        "axisLabel": {**apple_text_style(tokens, size=11), "formatter": "₹%.0f"},
                        "splitLine": {"lineStyle": {"color": tokens["grid_line"], "type": "dashed"}},
                    },
                    "series": scatter_series,
                },
                tokens,
            ),
            height=344,
            alt=f"Scatter plot of Item MRP versus sales across {pr['sample_n']:,} sampled lines with correlation {corr_text}",
        )
        st.caption(
            f"Pearson correlation between MRP and sales in this slice: **{corr_text}** (n = {pr['total_n']:,})"
        )

    with st.expander("View five-number summary table (discount slabs)", icon=":material/table_chart:"):
        st.dataframe(
            pr["box_stats_df"],
            hide_index=True,
            column_config={
                "Lines": st.column_config.NumberColumn(format="%d"),
                "Min": st.column_config.NumberColumn(format="₹%.2f"),
                "Q1": st.column_config.NumberColumn(format="₹%.2f"),
                "Median": st.column_config.NumberColumn(format="₹%.2f"),
                "Q3": st.column_config.NumberColumn(format="₹%.2f"),
                "Max": st.column_config.NumberColumn(format="₹%.2f"),
            },
            alt="Min, Q1, median, Q3, and max sales for each discount slab",
        )

    with st.card(
        "Numeric feature correlation matrix",
        icon=":material/grid_view:",
        caption="Pairwise Pearson correlations from -1.00 (amber) to +1.00 (emerald)",
        key="card_corr",
    ):
        labels = pr["corr_labels"]
        st.echarts_chart(
            apply_base_chart_style(
                {
                    "grid": {"left": 16, "right": 24, "top": 12, "bottom": 62, "containLabel": True},
                    "tooltip": apple_tooltip(tokens, trigger="item", position="top", formatter="{b}"),
                    "xAxis": {
                        "type": "category",
                        "data": labels,
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": apple_text_style(tokens, color_key="text", size=11.5),
                    },
                    "yAxis": {
                        "type": "category",
                        "data": labels,
                        "inverse": True,
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": apple_text_style(tokens, color_key="text", size=11.5),
                    },
                    "visualMap": {
                        "min": -1,
                        "max": 1,
                        "calculable": False,
                        "orient": "horizontal",
                        "left": "center",
                        "bottom": 6,
                        "itemWidth": 12,
                        "itemHeight": 200,
                        "textStyle": apple_text_style(tokens, size=11),
                        "inRange": {"color": tokens["div_range"]},
                    },
                    "series": [
                        {
                            "name": "Pearson r",
                            "type": "heatmap",
                            "data": pr["corr_heat_data"],
                            "label": {
                                "show": True,
                                "color": tokens["heatmap_label"],
                                "fontFamily": APPLE_FONT_STACK,
                                "fontWeight": 600,
                                "fontSize": 11.5,
                            },
                            "itemStyle": {
                                "borderRadius": 7,
                                "borderColor": tokens["cell_border"],
                                "borderWidth": 3,
                            },
                            "emphasis": {
                                "itemStyle": {
                                    "shadowBlur": 12,
                                    "shadowColor": "rgba(0, 0, 0, 0.22)",
                                }
                            },
                        }
                    ],
                },
                tokens,
            ),
            height=392,
            alt="Correlation matrix showing Item MRP strongly correlates with Item Outlet Sales while discount correlates negatively",
        )


# ===========================================================================
# VIEW 3: Outlets
# ===========================================================================
elif active_view == VIEW_OPTIONS[2]:
    ob = compute_outlet_bundle(clean_path_str, clean_mtime_ns, filter_key)
    o1, o2 = st.columns(2, gap="medium")

    with o1, st.card(
        "Tier and size revenue matrix",
        icon=":material/apps:",
        caption="Total revenue in ₹ lakhs by location tier and store footprint",
        key="card_outlet_matrix",
    ):
        max_cell = ob["max_cell"]
        st.echarts_chart(
            apply_base_chart_style(
                {
                    "grid": {"left": 12, "right": 20, "top": 12, "bottom": 60, "containLabel": True},
                    "tooltip": apple_tooltip(tokens, trigger="item", position="top", formatter="{b}"),
                    "xAxis": {
                        "type": "category",
                        "data": ob["size_order"],
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": apple_text_style(tokens, color_key="text", size=12),
                    },
                    "yAxis": {
                        "type": "category",
                        "data": ob["tier_order"],
                        "inverse": True,
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": apple_text_style(tokens, color_key="text", size=12),
                    },
                    "visualMap": {
                        "min": 0,
                        "max": round(max(max_cell, 0.1), 2),
                        "orient": "horizontal",
                        "left": "center",
                        "bottom": 6,
                        "itemWidth": 12,
                        "itemHeight": 180,
                        "textStyle": apple_text_style(tokens, size=11),
                        "inRange": {"color": tokens["seq_range"]},
                    },
                    "series": [
                        {
                            "name": "Revenue (₹ L)",
                            "type": "heatmap",
                            "data": ob["matrix_points"],
                            "label": {
                                "show": True,
                                "formatter": "₹%.1fL",
                                "color": tokens["heatmap_label"],
                                "fontFamily": APPLE_FONT_STACK,
                                "fontWeight": 650,
                                "fontSize": 12,
                            },
                            "itemStyle": {
                                "borderRadius": 8,
                                "borderColor": tokens["cell_border"],
                                "borderWidth": 3,
                            },
                            "emphasis": {
                                "itemStyle": {
                                    "shadowBlur": 14,
                                    "shadowColor": "rgba(0, 0, 0, 0.24)",
                                }
                            },
                        }
                    ],
                },
                tokens,
            ),
            height=344,
            alt=f"Revenue matrix across location tiers and outlet sizes, peaking at ₹{max_cell:.1f} lakhs",
        )

    with o2, st.card(
        "Outlet trend",
        icon=":material/show_chart:",
        caption="Average item sale by establishment year",
        key="card_outlet_trend",
    ):
        yearly = ob["yearly"]
        cohort_mean = round(float(yearly["Avg_Sale"].mean()), 2)
        peak_row = yearly.loc[yearly["Avg_Sale"].idxmax()]
        low_row = yearly.loc[yearly["Avg_Sale"].idxmin()]
        area_top = "rgba(48, 209, 88, 0.26)" if tokens["is_dark"] else "rgba(10, 126, 38, 0.22)"
        area_bot = "rgba(48, 209, 88, 0.0)" if tokens["is_dark"] else "rgba(10, 126, 38, 0.0)"

        mark_points: list[dict[str, Any]] = [
            {
                "name": "Peak",
                "coord": [str(peak_row["Year"]), float(peak_row["Avg_Sale"])],
                "value": f"₹{float(peak_row['Avg_Sale']):.0f}",
            }
        ]
        if len(yearly) > 1 and str(peak_row["Year"]) != str(low_row["Year"]):
            mark_points.append(
                {
                    "name": "Low",
                    "coord": [str(low_row["Year"]), float(low_row["Avg_Sale"])],
                    "value": f"₹{float(low_row['Avg_Sale']):.0f}",
                    "itemStyle": {"color": tokens["amber"]},
                }
            )

        st.echarts_chart(
            apply_base_chart_style(
                {
                    "grid": {"left": 12, "right": 104, "top": 44, "bottom": 54, "containLabel": True},
                    "tooltip": apple_tooltip(tokens, trigger="axis", axis_pointer="line", value_formatter="₹%.2f"),
                    "dataZoom": apple_data_zoom(tokens),
                    "dataset": {"source": yearly},
                    "xAxis": {
                        "type": "category",
                        "boundaryGap": False,
                        "axisLine": {"lineStyle": {"color": tokens["axis_line"]}},
                        "axisTick": {"show": False},
                        "axisLabel": apple_text_style(tokens, size=11),
                    },
                    "yAxis": {
                        "type": "value",
                        "scale": True,
                        "axisLabel": {**apple_text_style(tokens, size=11), "formatter": "₹%.0f"},
                        "splitLine": {"lineStyle": {"color": tokens["grid_line"], "type": "dashed"}},
                    },
                    "series": [
                        {
                            "name": "Avg sale",
                            "type": "line",
                            "smooth": 0.3,
                            "symbol": "circle",
                            "showSymbol": True,
                            "symbolSize": 5.5,
                            "z": 3,
                            "lineStyle": {"color": tokens["primary"], "width": 2.8},
                            "itemStyle": {
                                "color": tokens["primary"],
                                "borderColor": tokens["surface"],
                                "borderWidth": 1.5,
                            },
                            "emphasis": {
                                "scale": 1.8,
                                "itemStyle": {
                                    "color": tokens["primary_end"],
                                    "borderColor": tokens["surface"],
                                    "borderWidth": 2.5,
                                    "shadowBlur": 12,
                                    "shadowColor": tokens["primary_soft"],
                                },
                            },
                            "areaStyle": {"color": linear_gradient(0, 0, 0, 1, area_top, area_bot)},
                            "encode": {"x": "Year", "y": "Avg_Sale"},
                            "markLine": {
                                "symbol": ["none", "none"],
                                "silent": True,
                                "z": 1,
                                "lineStyle": {
                                    "color": tokens["primary"],
                                    "type": "dashed",
                                    "width": 1.2,
                                    "opacity": 0.55,
                                },
                                "label": apple_mark_line_label(tokens, f"Mean ₹{cohort_mean:.1f}", position="end"),
                                "data": [{"yAxis": cohort_mean}],
                            },
                            "markPoint": {
                                "symbolSize": 46,
                                "label": {
                                    "color": "#08120B" if tokens["is_dark"] else "#FFFFFF",
                                    "fontFamily": APPLE_FONT_STACK,
                                    "fontWeight": 700,
                                    "fontSize": 10.5,
                                },
                                "itemStyle": {
                                    "color": tokens["primary"],
                                    "shadowBlur": 10,
                                    "shadowColor": tokens["primary_soft"],
                                },
                                "data": mark_points,
                            },
                        }
                    ],
                },
                tokens,
            ),
            height=344,
            alt=(
                f"Average item sale by outlet opening year from {yearly['Year'].iloc[0]} to {yearly['Year'].iloc[-1]}, "
                f"peaking in {peak_row['Year']} at ₹{float(peak_row['Avg_Sale']):.2f}"
            ),
        )

    with st.card(
        "Outlet leaderboard",
        icon=":material/storefront:",
        caption="Aggregated by Outlet ID (dominant attributes shown; synthetic rows mix attributes per ID)",
        key="card_outlet_board",
    ):
        outlet_board = ob["outlet_board"]

        def on_outlet_inspect() -> None:
            row_idx = _safe_click_row(st.session_state.get("outlet_board_action"), len(outlet_board))
            if row_idx is not None:
                open_outlet_drawer(
                    str(outlet_board.iloc[row_idx]["Outlet_Identifier"]),
                    filtered,
                    THEME_TYPE,
                )

        max_outlet_share = float(np.nan_to_num(outlet_board["Share"].max(), nan=0.0)) if not outlet_board.empty else 0.0
        st.dataframe(
            outlet_board[
                [
                    "Outlet_Identifier",
                    "Action",
                    "Top_Format",
                    "Top_Tier",
                    "Top_Size",
                    "Total_Sales",
                    "Share",
                    "Avg_Sale",
                    "Lines",
                    "Avg_Discount",
                    "Efficiency",
                ]
            ],
            hide_index=True,
            height=420,
            column_config={
                "Outlet_Identifier": st.column_config.TextColumn("Outlet", pinned=True),
                "Action": st.column_config.ButtonColumn(
                    "Details",
                    on_click=on_outlet_inspect,
                    key="outlet_board_action",
                    type="tertiary",
                    pinned=True,
                ),
                "Top_Format": st.column_config.TextColumn("Top format"),
                "Top_Tier": st.column_config.TextColumn("Top tier"),
                "Top_Size": st.column_config.TextColumn("Top size"),
                "Total_Sales": st.column_config.NumberColumn("Total revenue", format="₹%.0f"),
                "Share": st.column_config.ProgressColumn(
                    "Share",
                    min_value=0,
                    max_value=max(2.0, max_outlet_share),
                    format="%.2f%%",
                ),
                "Avg_Sale": st.column_config.NumberColumn("Avg sale", format="₹%.2f"),
                "Lines": st.column_config.NumberColumn("Lines", format="%d"),
                "Avg_Discount": st.column_config.NumberColumn("Avg discount", format="%.1f%%"),
                "Efficiency": st.column_config.NumberColumn("Sales / MRP", format="%.3fx"),
            },
            alt="Outlet leaderboard grouped by Outlet ID and ranked by total revenue with an Inspect button per outlet",
        )


# ===========================================================================
# VIEW 4: Explorer
# ===========================================================================
else:
    transactions_fragment(filtered)

    d_stats, d_audit = st.columns([1.45, 1], gap="medium")

    with d_stats, st.card(
        "Numeric summary statistics",
        icon=":material/functions:",
        caption="Descriptive distribution for the active filter slice",
        key="card_stats",
    ):
        summary_df = compute_summary_stats(clean_path_str, clean_mtime_ns, filter_key)
        st.dataframe(
            summary_df,
            hide_index=True,
            column_config={
                "count": st.column_config.NumberColumn("Count", format="%d"),
                "mean": st.column_config.NumberColumn("Mean", format="%.2f"),
                "std": st.column_config.NumberColumn("Std", format="%.2f"),
                "min": st.column_config.NumberColumn("Min", format="%.2f"),
                "25%": st.column_config.NumberColumn("25%", format="%.2f"),
                "50%": st.column_config.NumberColumn("50%", format="%.2f"),
                "75%": st.column_config.NumberColumn("75%", format="%.2f"),
                "max": st.column_config.NumberColumn("Max", format="%.2f"),
            },
            alt="Descriptive summary statistics for all numeric columns in the filtered slice",
        )

    with d_audit, st.card(
        "Data quality audit",
        icon=":material/verified:",
        caption="Latest output from 2_clean_data.py",
        key="card_audit",
    ):
        if REPORT_PATH.exists():
            report_text = load_cleaning_report(str(REPORT_PATH), REPORT_PATH.stat().st_mtime_ns)
            parsed_audit = parse_cleaning_summary(report_text)
            missing_after = parsed_audit.get("Missing cells after", "?")
            badge_color = "green" if missing_after == "0" else "orange"
            st.badge(
                f"{missing_after} missing cells after cleaning",
                color=badge_color,
                icon=":material/check_circle:" if missing_after == "0" else ":material/warning:",
            )
            if parsed_audit:
                st.table(
                    parsed_audit,
                    border="horizontal",
                    alt="Summary of rows, duplicates, and missing values before and after cleaning",
                )
            with st.expander("Raw cleaning report", icon=":material/info:"):
                st.code(report_text, language="text")
        else:
            st.info(
                "No report found yet. Refresh the dataset to generate `reports/cleaning_report.txt`.",
                icon=":material/info:",
            )

        st.space("stretch")
        st.button(
            "Regenerate & clean dataset",
            icon=":material/refresh:",
            type="secondary",
            width="stretch",
            key="regen_btn_explorer",
            on_click=regenerate_pipeline,
        )
