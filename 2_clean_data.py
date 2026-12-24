"""Clean, validate, and enrich synthetic Blinkit-style retail dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from core.analytics import atomic_write_csv, atomic_write_text

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
SOURCE_PATH = DATA_DIR / "blinkit_raw_data.csv"
TARGET_PATH = DATA_DIR / "blinkit_clean_data.csv"
REPORT_PATH = REPORT_DIR / "cleaning_report.txt"
REFERENCE_YEAR = 2026

ORDERED_COLUMNS = [
    "Item_Identifier",
    "Item_Type",
    "Item_Fat_Content",
    "Item_Weight",
    "Item_Visibility",
    "Item_MRP",
    "Discount_Rate",
    "Discount_Percent",
    "Outlet_Identifier",
    "Outlet_Establishment_Year",
    "Outlet_Age",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
    "Item_Outlet_Sales",
    "Sales_Per_MRP",
]


def _display_rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def clean_dataset(
    source: Path = SOURCE_PATH,
    target: Path = TARGET_PATH,
    report_path: Path = REPORT_PATH,
    root: Path = ROOT,
) -> tuple[pd.DataFrame, str]:
    """Read raw CSV, remove dupes/invalid rows, impute missing values, and write atomically."""
    if not source.exists():
        raise FileNotFoundError("Raw data not found. First run: python 1_generate_data.py")

    df = pd.read_csv(source, encoding="utf-8")
    rows_before = len(df)
    missing_before = int(df.isna().sum().sum())
    duplicates_before = int(df.duplicated().sum())

    # Standardise column names and text categories.
    df.columns = [c.strip() for c in df.columns]
    df["Item_Fat_Content"] = (
        df["Item_Fat_Content"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace({"lf": "low fat", "low fat": "low fat", "reg": "regular"})
        .str.title()
    )
    df["Item_Type"] = df["Item_Type"].astype("string").str.strip().str.title()

    for col in ("Outlet_Size", "Outlet_Location_Type", "Outlet_Type"):
        df[col] = df[col].astype("string").str.strip()

    # Remove exact duplicate rows before imputing.
    df = df.drop_duplicates().copy()

    numeric_cols = [
        "Item_Weight",
        "Item_Visibility",
        "Item_MRP",
        "Discount_Rate",
        "Outlet_Establishment_Year",
        "Item_Outlet_Sales",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Item_Weight"] = df.groupby("Item_Type")["Item_Weight"].transform(lambda s: s.fillna(s.median()))
    global_weight_median = df["Item_Weight"].median()
    df["Item_Weight"] = df["Item_Weight"].fillna(12.5 if pd.isna(global_weight_median) else global_weight_median)

    vis_median = df["Item_Visibility"].median()
    df["Item_Visibility"] = df["Item_Visibility"].fillna(0.0 if pd.isna(vis_median) else vis_median)

    size_modes = df["Outlet_Size"].dropna().mode()
    fallback_size = str(size_modes.iloc[0]) if len(size_modes) else "Medium"
    df["Outlet_Size"] = df["Outlet_Size"].fillna(fallback_size)

    # Enforce essential non-null values and valid business ranges.
    df = df.dropna(
        subset=[
            "Item_Identifier",
            "Item_Type",
            "Item_Fat_Content",
            "Outlet_Identifier",
            "Outlet_Location_Type",
            "Outlet_Type",
            "Item_MRP",
            "Discount_Rate",
            "Outlet_Establishment_Year",
            "Item_Outlet_Sales",
        ]
    )
    df = df[df["Item_Weight"] > 0]
    df = df[df["Item_Visibility"] >= 0]
    df = df[df["Item_MRP"].between(0.01, 1000)]
    df = df[df["Discount_Rate"].between(0, 1)]
    df = df[df["Outlet_Establishment_Year"].between(1900, REFERENCE_YEAR)]
    df = df[df["Item_Outlet_Sales"].between(0, 2000)].copy()

    # Derived fields with zero-division protection.
    df["Outlet_Establishment_Year"] = df["Outlet_Establishment_Year"].astype(int)
    df["Outlet_Age"] = (REFERENCE_YEAR - df["Outlet_Establishment_Year"]).clip(lower=0).astype(int)
    safe_mrp = df["Item_MRP"].replace(0, np.nan)
    df["Sales_Per_MRP"] = (df["Item_Outlet_Sales"] / safe_mrp).replace([np.inf, -np.inf], np.nan).fillna(0.0).round(3)
    df["Discount_Percent"] = (df["Discount_Rate"] * 100).clip(0, 100).round(1)

    df = df.sort_values(
        ["Outlet_Type", "Item_Type", "Item_Outlet_Sales"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    df = df[[c for c in ORDERED_COLUMNS if c in df.columns]]
    atomic_write_csv(df, target, encoding="utf-8")

    report = (
        "BLINKIT-STYLE DATA CLEANING REPORT (SYNTHETIC DATA)\n"
        "===================================================\n"
        f"Input file: {_display_rel(source, root)}\n"
        f"Output file: {_display_rel(target, root)}\n"
        f"Rows before cleaning: {rows_before:,}\n"
        f"Rows after cleaning: {len(df):,}\n"
        f"Duplicate rows found before cleaning: {duplicates_before:,}\n"
        f"Missing cells before cleaning: {missing_before:,}\n"
        f"Missing cells after cleaning: {int(df.isna().sum().sum()):,}\n"
        f"Columns in cleaned dataset: {len(df.columns)}\n"
        "Output missing values by column:\n"
        f"{df.isna().sum().to_string()}\n"
    )

    atomic_write_text(report_path, report, encoding="utf-8")
    return df, report


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        _, report = clean_dataset()
        print(report)
        print(f"Saved cleaned data to {_display_rel(TARGET_PATH, ROOT)}")
        return 0
    except Exception as exc:
        print(f"Error cleaning dataset: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
