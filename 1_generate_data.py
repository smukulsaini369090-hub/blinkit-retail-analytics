"""Generate deterministic synthetic Blinkit-style retail dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from core.analytics import atomic_write_csv

SEED = 42
N_ROWS = 50_000
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data"
OUT_PATH = OUT_DIR / "blinkit_raw_data.csv"


def generate_raw_data(out_path: Path = OUT_PATH, seed: int = SEED, n_rows: int = N_ROWS) -> pd.DataFrame:
    """Build synthetic retail lines with realistic missing values, dupes, and casing drift."""
    rng = np.random.default_rng(seed)

    item_types = [
        "fruits and vegetables",
        "snack foods",
        "household",
        "dairy",
        "canned",
        "baking goods",
        "frozen foods",
        "meat",
        "soft drinks",
        "health and hygiene",
        "hard drinks",
        "breads",
        "others",
        "breakfast",
        "seafood",
    ]
    fat_contents = ["Low fat", "Regular"]
    outlet_types = ["Supermarket Type1", "Supermarket Type2", "Supermarket Type3", "Grocery Store"]
    outlet_sizes = ["Small", "Medium", "High"]
    locations = ["Tier 1", "Tier 2", "Tier 3"]
    est_years = np.arange(1985, 2023)

    item_type_col = rng.choice(item_types, n_rows)
    outlet_type_col = rng.choice(outlet_types, n_rows, p=[0.45, 0.22, 0.18, 0.15])
    item_mrp = np.round(rng.uniform(25, 270, n_rows), 2)
    items_visibility = np.round(rng.beta(2, 8, n_rows), 4)
    items_weight = np.round(rng.normal(12.5, 4.5, n_rows).clip(2, 30), 2)
    fat_col = rng.choice(fat_contents, n_rows, p=[0.62, 0.38])
    outlet_size_col = rng.choice(outlet_sizes, n_rows, p=[0.28, 0.50, 0.22])
    tier_col = rng.choice(locations, n_rows, p=[0.32, 0.38, 0.30])
    outlet_year = rng.choice(est_years, n_rows)
    discount = rng.choice([0, 0.05, 0.10, 0.15, 0.20, 0.25], n_rows, p=[0.32, 0.15, 0.20, 0.15, 0.12, 0.06])

    sales = item_mrp * rng.uniform(0.65, 1.45, n_rows) * (1 - discount)
    sales *= np.where(outlet_type_col == "Supermarket Type3", 1.12, 1.0)
    sales *= np.where(tier_col == "Tier 1", 1.08, np.where(tier_col == "Tier 3", 0.94, 1.0))
    sales = np.round(sales.clip(10, 800), 2)

    df = pd.DataFrame(
        {
            "Item_Identifier": [f"FD{n:06d}" for n in rng.integers(1, 999999, n_rows)],
            "Item_Type": item_type_col,
            "Item_Fat_Content": fat_col,
            "Item_Weight": items_weight,
            "Item_Visibility": items_visibility,
            "Item_MRP": item_mrp,
            "Discount_Rate": discount,
            "Outlet_Identifier": [f"OUT{n:03d}" for n in rng.integers(1, 101, n_rows)],
            "Outlet_Establishment_Year": outlet_year,
            "Outlet_Size": outlet_size_col,
            "Outlet_Location_Type": tier_col,
            "Outlet_Type": outlet_type_col,
            "Item_Outlet_Sales": sales,
        }
    )

    # Intentionally inject realistic data-quality issues for the cleaning stage.
    for col, frac in (("Item_Weight", 0.055), ("Outlet_Size", 0.045), ("Item_Visibility", 0.02)):
        idx = rng.choice(df.index, size=int(n_rows * frac), replace=False)
        df.loc[idx, col] = np.nan

    fat_sample = min(800, n_rows)
    if fat_sample >= 3:
        fat_idx = rng.choice(df.index, size=fat_sample, replace=False)
        third = fat_sample // 3
        df.loc[fat_idx[:third], "Item_Fat_Content"] = "LF"
        df.loc[fat_idx[third : third * 2], "Item_Fat_Content"] = "low fat"
        df.loc[fat_idx[third * 2 :], "Item_Fat_Content"] = "reg"

    dup_n = min(250, n_rows)
    df = pd.concat([df, df.sample(dup_n, random_state=seed)], ignore_index=True)

    atomic_write_csv(df, out_path, encoding="utf-8")
    return df


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        df = generate_raw_data(OUT_PATH)
        print(f"Created data/blinkit_raw_data.csv with {len(df):,} rows and {len(df.columns)} columns.")
        print("Note: data is synthetic; it is not official Blinkit data.")
        return 0
    except Exception as exc:
        print(f"Error generating synthetic dataset: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
