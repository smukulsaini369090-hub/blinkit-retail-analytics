"""Pure business logic, pipeline orchestration, and security helpers.

Zero Streamlit top-level side effects so pytest can import and test every
function directly without starting a Streamlit runtime.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "blinkit_raw_data.csv"
CLEAN_PATH = DATA_DIR / "blinkit_clean_data.csv"
REPORT_PATH = ROOT / "reports" / "cleaning_report.txt"
LOCK_FILE_NAME = ".pipeline.lock"

REQUIRED_COLUMNS: tuple[str, ...] = (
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
)

NUMERIC_CORR_COLUMNS: list[tuple[str, str]] = [
    ("Item_Weight", "Weight"),
    ("Item_Visibility", "Visibility"),
    ("Item_MRP", "MRP"),
    ("Discount_Percent", "Discount %"),
    ("Outlet_Age", "Outlet age"),
    ("Item_Outlet_Sales", "Sales"),
    ("Sales_Per_MRP", "Sales / MRP"),
]

CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")

FilterKey = tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    float,
    float,
    float,
    float,
]


def safe_error_message(exc: BaseException, root: Path = ROOT) -> str:
    """Return a concise error message with local filesystem paths redacted."""
    raw = str(exc).strip() or exc.__class__.__name__
    for candidate in {str(root), str(root.resolve()), root.as_posix(), root.resolve().as_posix()}:
        if candidate:
            raw = raw.replace(candidate, "<app>")
    raw = re.sub(r"[A-Za-z]:\\(?:[^\\\s\"'<>|]+\\)*[^\\\s\"'<>|]*", "<path>", raw)
    raw = re.sub(r"/(?:Users|home|root|tmp|var|opt)/[^\s\"'<>|]+", "<path>", raw)
    return raw[:300]


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically via a same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_csv(df: pd.DataFrame, path: Path, encoding: str = "utf-8") -> None:
    """Write a DataFrame to CSV atomically via a same-directory temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as handle:
            df.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


@contextmanager
def pipeline_file_lock(
    data_dir: Path,
    timeout_s: float = 120.0,
    stale_after_s: float = 180.0,
) -> Iterator[None]:
    """Cross-platform exclusive lockfile with stale-lock recovery."""
    data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = data_dir / LOCK_FILE_NAME
    deadline = time.monotonic() + timeout_s
    acquired_fd: int | None = None

    while True:
        try:
            acquired_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(acquired_fd, f"{os.getpid()} {time.time():.3f}\n".encode("ascii", errors="ignore"))
            break
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
                if age > stale_after_s:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for dataset pipeline lock.") from None
            time.sleep(0.1)

    try:
        yield
    finally:
        if acquired_fd is not None:
            with suppress(OSError):
                os.close(acquired_fd)
        lock_path.unlink(missing_ok=True)


def _run_script(script_name: str, root: Path, timeout: int) -> None:
    root_resolved = root.resolve()
    script_path = (root_resolved / script_name).resolve()
    if not script_path.is_relative_to(root_resolved) or not script_path.is_file():
        raise FileNotFoundError(f"Pipeline script not available: {script_name}")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    # Invokes only fixed allowlisted script paths resolved inside root with shell=False.
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(root_resolved),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        shell=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        summary = safe_error_message(RuntimeError(detail[-1] if detail else f"exit code {result.returncode}"), root_resolved)
        raise RuntimeError(f"{script_name} failed: {summary}")


def run_pipeline(force: bool = False, root: Path = ROOT, timeout: int = 120) -> None:
    """Ensure raw CSV, clean CSV, and cleaning report exist safely and atomically."""
    data_dir = root / "data"
    raw_path = data_dir / "blinkit_raw_data.csv"
    clean_path = data_dir / "blinkit_clean_data.csv"
    report_path = root / "reports" / "cleaning_report.txt"

    if not force and raw_path.exists() and clean_path.exists() and report_path.exists():
        return

    with pipeline_file_lock(data_dir, timeout_s=float(timeout)):
        need_raw = force or not raw_path.exists()
        need_clean = force or not clean_path.exists() or not report_path.exists()
        if need_raw:
            _run_script("1_generate_data.py", root, timeout=timeout)
        if need_clean:
            _run_script("2_clean_data.py", root, timeout=timeout)


def validate_dataset_schema(df: pd.DataFrame) -> None:
    """Verify cleaned dataset contains all required columns and at least one row."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Cleaned dataset is missing required column(s): {', '.join(missing)}")
    if df.empty:
        raise ValueError("Cleaned dataset contains zero rows.")


def parse_cleaning_summary(report_text: str) -> dict[str, str]:
    """Parse structured summary fields from reports/cleaning_report.txt."""
    fields = [
        ("Rows before cleaning", "Rows before cleaning"),
        ("Rows after cleaning", "Rows after cleaning"),
        ("Duplicate rows removed", "Duplicate rows found before cleaning"),
        ("Missing cells before", "Missing cells before cleaning"),
        ("Missing cells after", "Missing cells after cleaning"),
        ("Columns", "Columns in cleaned dataset"),
    ]
    parsed: dict[str, str] = {}
    for label, key in fields:
        match = re.search(rf"^{re.escape(key)}:\s*(.+)$", report_text, flags=re.MULTILINE)
        if match:
            parsed[label] = match.group(1).strip()
    return parsed


def format_inr(value: float, decimals: int = 2) -> str:
    """Format numeric INR values into Cr / L / comma-separated rupees safely."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(numeric):
        return "N/A"
    if numeric == 0.0:
        return f"₹{0.0:,.{decimals}f}"
    sign = "-" if numeric < 0 else ""
    abs_val = abs(numeric)
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.{decimals}f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.{decimals}f} L"
    if abs_val >= 1e3:
        return f"{sign}₹{abs_val:,.0f}"
    return f"{sign}₹{abs_val:,.{decimals}f}"


def mode_value(series: pd.Series) -> str:
    """Return the most frequent non-null value as string, or 'Unknown'."""
    modes = series.dropna().mode()
    return str(modes.iloc[0]) if len(modes) else "Unknown"


def safe_pearson_corr(x: pd.Series, y: pd.Series) -> float | None:
    """Compute Pearson correlation, returning None when undefined."""
    paired = pd.concat([pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")], axis=1).dropna()
    if len(paired) < 2:
        return None
    if paired.iloc[:, 0].nunique() < 2 or paired.iloc[:, 1].nunique() < 2:
        return None
    corr = float(paired.iloc[:, 0].corr(paired.iloc[:, 1]))
    return corr if math.isfinite(corr) else None


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection (CWE-1236) for text values."""
    if not isinstance(value, str) or not value:
        return value
    if value.startswith(CSV_FORMULA_PREFIXES) or value.lstrip(" ").startswith(CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def sanitize_csv_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with text columns neutralized against formula injection."""
    safe_df = df.copy()
    for col in safe_df.columns:
        dtype = safe_df[col].dtype
        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            if isinstance(dtype, pd.CategoricalDtype):
                safe_df[col] = safe_df[col].astype("object")
            safe_df[col] = safe_df[col].map(sanitize_csv_cell)
    return safe_df


def sanitize_query_values(raw_values: Sequence[str], allowed: Sequence[str]) -> list[str]:
    """Filter URL query-parameter values down to unique allowlisted items in order."""
    allowed_set = set(allowed)
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        if item in allowed_set and item not in seen:
            cleaned.append(item)
            seen.add(item)
    return cleaned


def short_format_label(outlet_type: str) -> str:
    """Return concise human-friendly store format labels for pills and chart legends."""
    mapping = {
        "Grocery Store": "Grocery",
        "Supermarket Type1": "Supermarket 1",
        "Supermarket Type2": "Supermarket 2",
        "Supermarket Type3": "Supermarket 3",
    }
    return mapping.get(outlet_type, outlet_type)


def resolve_slug(raw_value: str | None, slug_map: dict[str, str], default_slug: str) -> str:
    """Normalize a raw URL slug (case-insensitive) against an explicit allowlist."""
    if not raw_value:
        return default_slug
    cleaned = raw_value.strip().lower()
    return cleaned if cleaned in slug_map else default_slug


def filter_dataframe(source: pd.DataFrame, fkey: FilterKey) -> pd.DataFrame:
    """Apply vectorized multi-facet filters defined by FilterKey."""
    outlets, tiers, sizes, fats, items, mrp_lo, mrp_hi, disc_lo, disc_hi = fkey
    mask = source["Item_MRP"].between(mrp_lo, mrp_hi) & source["Discount_Percent"].between(disc_lo, disc_hi)
    if outlets:
        mask &= source["Outlet_Type"].isin(outlets)
    if tiers:
        mask &= source["Outlet_Location_Type"].isin(tiers)
    if sizes:
        mask &= source["Outlet_Size"].isin(sizes)
    if fats:
        mask &= source["Item_Fat_Content"].isin(fats)
    if items:
        mask &= source["Item_Type"].isin(items)
    return source.loc[mask]
