"""Unit tests for the data pipeline, mathematical helpers, and security guards."""

from __future__ import annotations

import math
import shutil
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.analytics import (
    REQUIRED_COLUMNS,
    FilterKey,
    atomic_write_csv,
    atomic_write_text,
    filter_dataframe,
    format_inr,
    mode_value,
    parse_cleaning_summary,
    pipeline_file_lock,
    resolve_slug,
    run_pipeline,
    safe_error_message,
    safe_pearson_corr,
    sanitize_csv_cell,
    sanitize_csv_for_export,
    sanitize_query_values,
    short_format_label,
    validate_dataset_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_cold_boot_pipeline_isolated(tmp_path: Path) -> None:
    """Verify full cold-boot generation and cleaning in an empty temp workspace."""
    shutil.copy2(PROJECT_ROOT / "1_generate_data.py", tmp_path / "1_generate_data.py")
    shutil.copy2(PROJECT_ROOT / "2_clean_data.py", tmp_path / "2_clean_data.py")
    shutil.copytree(PROJECT_ROOT / "core", tmp_path / "core")

    run_pipeline(force=False, root=tmp_path, timeout=120)

    raw_path = tmp_path / "data" / "blinkit_raw_data.csv"
    clean_path = tmp_path / "data" / "blinkit_clean_data.csv"
    report_path = tmp_path / "reports" / "cleaning_report.txt"

    assert raw_path.exists()
    assert clean_path.exists()
    assert report_path.exists()

    raw_df = pd.read_csv(raw_path, encoding="utf-8")
    clean_df = pd.read_csv(clean_path, encoding="utf-8")

    assert len(raw_df) == 50_250
    assert len(clean_df) == 50_000
    assert list(clean_df.columns) == list(REQUIRED_COLUMNS)
    validate_dataset_schema(clean_df)

    # Zero missing values and zero duplicates after cleaning.
    assert int(clean_df.isna().sum().sum()) == 0
    assert int(clean_df.duplicated().sum()) == 0

    # Strict domain bounds and derived-column mathematical accuracy.
    assert (clean_df["Item_Weight"] > 0).all()
    assert (clean_df["Item_Visibility"] >= 0).all()
    assert (clean_df["Item_MRP"] > 0).all()
    assert (clean_df["Item_Outlet_Sales"] >= 0).all()
    assert clean_df["Discount_Rate"].between(0, 1).all()
    assert clean_df["Discount_Percent"].between(0, 100).all()
    assert (clean_df["Outlet_Age"] >= 0).all()
    assert set(clean_df["Item_Fat_Content"].unique()) == {"Low Fat", "Regular"}

    expected_ratio = (clean_df["Item_Outlet_Sales"] / clean_df["Item_MRP"]).round(3)
    np.testing.assert_allclose(clean_df["Sales_Per_MRP"].to_numpy(), expected_ratio.to_numpy(), atol=1e-6)

    expected_disc = (clean_df["Discount_Rate"] * 100).round(1)
    np.testing.assert_allclose(clean_df["Discount_Percent"].to_numpy(), expected_disc.to_numpy(), atol=1e-6)

    # Report parsing matches every expected field verbatim.
    report_text = report_path.read_text(encoding="utf-8")
    parsed = parse_cleaning_summary(report_text)
    assert parsed == {
        "Rows before cleaning": "50,250",
        "Rows after cleaning": "50,000",
        "Duplicate rows removed": "250",
        "Missing cells before": "6,028",
        "Missing cells after": "0",
        "Columns": "16",
    }

    # Determinism check: calling force=True produces identical output bytes.
    first_bytes = clean_path.read_bytes()
    run_pipeline(force=True, root=tmp_path, timeout=120)
    assert clean_path.read_bytes() == first_bytes


def test_pipeline_file_lock_serializes_access(tmp_path: Path) -> None:
    """Confirm concurrent callers serialize instead of entering the critical section together."""
    active = 0
    max_active = 0
    guard = threading.Lock()
    errors: list[Exception] = []

    def worker() -> None:
        nonlocal active, max_active
        try:
            with pipeline_file_lock(tmp_path, timeout_s=5.0):
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                threading.Event().wait(0.05)
                with guard:
                    active -= 1
        except Exception as exc:  # pragma: no cover - assertion catches errors
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert max_active == 1
    assert not (tmp_path / ".pipeline.lock").exists()


def test_atomic_writes_leave_no_temp_files(tmp_path: Path) -> None:
    txt_path = tmp_path / "nested" / "report.txt"
    csv_path = tmp_path / "nested" / "data.csv"
    atomic_write_text(txt_path, "₹123 · × test\n")
    df = pd.DataFrame({"a": [1, 2], "b": ["₹10", "₹20"]})
    atomic_write_csv(df, csv_path)

    assert txt_path.read_text(encoding="utf-8") == "₹123 · × test\n"
    loaded = pd.read_csv(csv_path, encoding="utf-8")
    assert loaded["b"].tolist() == ["₹10", "₹20"]
    assert not list((tmp_path / "nested").glob("*.tmp"))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "₹0.00"),
        (-0.0, "₹0.00"),
        (42.5, "₹42.50"),
        (-42.5, "-₹42.50"),
        (999.99, "₹999.99"),
        (1_000, "₹1,000"),
        (99_999, "₹99,999"),
        (100_000, "₹1.00 L"),
        (-250_000, "-₹2.50 L"),
        (10_000_000, "₹1.00 Cr"),
        (-12_500_000, "-₹1.25 Cr"),
        (math.nan, "N/A"),
        (math.inf, "N/A"),
        (-math.inf, "N/A"),
    ],
)
def test_format_inr_edge_cases(value: float, expected: str) -> None:
    assert format_inr(value) == expected


def test_mode_value_and_safe_corr() -> None:
    assert mode_value(pd.Series(["A", "B", "A", None])) == "A"
    assert mode_value(pd.Series([None, None], dtype="object")) == "Unknown"

    assert safe_pearson_corr(pd.Series([1.0]), pd.Series([2.0])) is None
    assert safe_pearson_corr(pd.Series([5.0, 5.0, 5.0]), pd.Series([1.0, 2.0, 3.0])) is None
    corr = safe_pearson_corr(pd.Series([1.0, 2.0, 3.0]), pd.Series([2.0, 4.0, 6.0]))
    assert corr is not None and math.isclose(corr, 1.0, rel_tol=1e-9)


def test_filter_dataframe_zero_one_and_multi() -> None:
    sample = pd.DataFrame(
        {
            "Outlet_Type": ["Grocery Store", "Supermarket Type1", "Supermarket Type3"],
            "Outlet_Location_Type": ["Tier 1", "Tier 2", "Tier 3"],
            "Outlet_Size": ["Small", "Medium", "High"],
            "Item_Fat_Content": ["Low Fat", "Regular", "Low Fat"],
            "Item_Type": ["Dairy", "Meat", "Seafood"],
            "Item_MRP": [50.0, 120.0, 200.0],
            "Discount_Percent": [0.0, 10.0, 25.0],
        }
    )

    empty_key: FilterKey = (("Grocery Store",), ("Tier 3",), (), (), (), 0.0, 300.0, 0.0, 30.0)
    assert filter_dataframe(sample, empty_key).empty

    one_key: FilterKey = (("Supermarket Type1",), (), (), (), ("Meat",), 100.0, 150.0, 5.0, 15.0)
    assert len(filter_dataframe(sample, one_key)) == 1

    all_key: FilterKey = ((), (), (), (), (), 0.0, 300.0, 0.0, 30.0)
    assert len(filter_dataframe(sample, all_key)) == 3


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("=CMD|' /C calc'!A0", "'=CMD|' /C calc'!A0"),
        ("+SUM(A1:A2)", "'+SUM(A1:A2)"),
        ("-2+3", "'-2+3"),
        ("@HYPERLINK('http://x')", "'@HYPERLINK('http://x')"),
        ("\t=1+1", "'\t=1+1"),
        ("\r+1", "'\r+1"),
        ("  =1+1", "'  =1+1"),
        ("Normal Category", "Normal Category"),
        ("", ""),
        (-12.5, -12.5),
    ],
)
def test_sanitize_csv_cell(raw: object, expected: object) -> None:
    assert sanitize_csv_cell(raw) == expected


def test_sanitize_csv_for_export_preserves_numeric_columns() -> None:
    df = pd.DataFrame(
        {
            "Label": ["=1+1", "Dairy", "@bad"],
            "Amount": [-12.5, 0.0, 99.9],
            "Count": [1, 2, 3],
        }
    )
    sanitized = sanitize_csv_for_export(df)
    assert sanitized["Label"].tolist() == ["'=1+1", "Dairy", "'@bad"]
    assert sanitized["Amount"].tolist() == [-12.5, 0.0, 99.9]
    assert sanitized["Count"].tolist() == [1, 2, 3]


def test_sanitize_query_values_and_safe_error_message() -> None:
    assert sanitize_query_values(
        ["Tier 1", "Invalid", "Tier 1", "Tier 3"],
        ["Tier 1", "Tier 2", "Tier 3"],
    ) == ["Tier 1", "Tier 3"]

    msg_win = safe_error_message(RuntimeError(r"Failed at C:\Users\alice\secret\file.csv"))
    assert "alice" not in msg_win.lower()
    assert "C:\\Users" not in msg_win

    msg_posix = safe_error_message(RuntimeError("Failed at /home/bob/private/file.csv"))
    assert "/home/bob" not in msg_posix


def test_validate_dataset_schema_rejects_bad_frames() -> None:
    with pytest.raises(ValueError, match="missing required column"):
        validate_dataset_schema(pd.DataFrame({"Item_Identifier": ["FD1"]}))

    empty_valid = pd.DataFrame(columns=list(REQUIRED_COLUMNS))
    with pytest.raises(ValueError, match="zero rows"):
        validate_dataset_schema(empty_valid)


def test_short_format_label_and_resolve_slug() -> None:
    assert short_format_label("Grocery Store") == "Grocery"
    assert short_format_label("Supermarket Type1") == "Supermarket 1"
    assert short_format_label("Supermarket Type2") == "Supermarket 2"
    assert short_format_label("Supermarket Type3") == "Supermarket 3"
    assert short_format_label("Custom Format") == "Custom Format"

    slugs = {"overview": "Overview", "pricing": "Pricing", "stores": "Stores"}
    assert resolve_slug("  PRICING ", slugs, "overview") == "pricing"
    assert resolve_slug("unknown", slugs, "overview") == "overview"
    assert resolve_slug(None, slugs, "overview") == "overview"
