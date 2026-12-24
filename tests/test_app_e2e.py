"""Headless end-to-end Streamlit AppTest suite for app.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core.analytics import run_pipeline
from ui.apple_theme import build_theme_sync_script, chart_tokens

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"


@pytest.fixture(scope="module", autouse=True)
def ensure_dataset_ready() -> None:
    run_pipeline(force=False, root=PROJECT_ROOT, timeout=120)


def _new_app(theme: str = "light") -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.context = {"theme": theme}
    return at


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_initial_load_both_themes(theme: str) -> None:
    at = _new_app(theme=theme).run()
    assert not at.exception
    assert not at.error
    assert len(at.metric) == 4
    assert at.metric[0].value.startswith("₹")
    toggle_label = "Light" if theme == "dark" else "Dark"
    assert at.button(key="theme_toggle_btn").label == toggle_label


def test_all_four_views_render_cleanly() -> None:
    at = _new_app("light").run()
    assert not at.exception

    view_ctrl = at.segmented_control(key="view")
    assert len(view_ctrl.options) == 4

    for opt in view_ctrl.options:
        at.segmented_control(key="view").set_value(opt).run()
        assert not at.exception, f"View {opt} raised an exception"
        assert not at.error, f"View {opt} showed an error"


def test_multi_pill_filter_empty_recovery_and_reset() -> None:
    at = _new_app("light").run()
    assert not at.exception

    # Filter to Tier 1 and verify row slice updates.
    at.pills(key="tiers").set_value(["Tier 1"]).run()
    assert not at.exception
    assert "15,958" in "".join(el.value for el in at.html)

    # Force zero-row empty state via impossible combination on narrow MRP.
    at.slider(key="mrp_range").set_range(50.0, 50.0).run()
    at.multiselect(key="item_types").select("Seafood").run()
    at.pills(key="outlet_types").set_value(["Grocery Store"]).run()
    at.pills(key="sizes").set_value(["High"]).run()
    at.pills(key="fat_contents").set_value(["Regular"]).run()
    assert not at.exception

    if any(b.key == "reset_empty_state" for b in at.button):
        at.button(key="reset_empty_state").click().run()
    else:
        at.button(key="reset_filters_header").click().run()

    assert not at.exception
    assert "50,000" in "".join(el.value for el in at.html)


def test_extreme_single_row_filter_all_views() -> None:
    """Narrow filters to 1 row and confirm corr=N/A & single-year Outlet trend never crash."""
    import pandas as pd

    clean_df = pd.read_csv(PROJECT_ROOT / "data" / "blinkit_clean_data.csv", encoding="utf-8")
    # Pick a row whose exact MRP & combination isolate a tiny slice (ideally 1 row).
    mrp_counts = clean_df["Item_MRP"].value_counts()
    unique_mrp = float(mrp_counts[mrp_counts == 1].index[0])
    row = clean_df.loc[clean_df["Item_MRP"] == unique_mrp].iloc[0]

    at = _new_app("light").run()
    at.pills(key="outlet_types").set_value([str(row["Outlet_Type"])]).run()
    at.pills(key="tiers").set_value([str(row["Outlet_Location_Type"])]).run()
    at.pills(key="sizes").set_value([str(row["Outlet_Size"])]).run()
    at.pills(key="fat_contents").set_value([str(row["Item_Fat_Content"])]).run()
    at.multiselect(key="item_types").set_value([str(row["Item_Type"])]).run()
    at.slider(key="mrp_range").set_range(float(row["Item_MRP"]), float(row["Item_MRP"])).run()
    assert not at.exception

    for opt in at.segmented_control(key="view").options:
        at.segmented_control(key="view").set_value(opt).run()
        assert not at.exception, f"Single-row slice crashed on {opt}"
        if "Pricing" in opt:
            captions = " ".join(c.value for c in at.caption)
            assert "N/A" in captions


def test_tampered_url_query_params_are_sanitized() -> None:
    at = _new_app("light")
    at.query_params["tiers"] = ["InvalidTier", "Tier 1"]
    at.query_params["outlet_types"] = "BogusFormat"
    at.query_params["view"] = "BadView"
    at.query_params["fat_contents"] = "<script>alert(1)</script>"
    at.run()

    assert not at.exception
    assert not at.error
    assert at.query_params["tiers"] == "Tier 1"
    assert at.pills(key="tiers").value == ["Tier 1"]
    assert "outlet_types" not in at.query_params
    assert "view" not in at.query_params
    assert "fat_contents" not in at.query_params


def test_compat_launcher_boots_cleanly() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "4_streamlit_dashboard.py"), default_timeout=15)
    at.context = {"theme": "light"}
    at.run()
    assert not at.exception
    assert not at.error
    assert len(at.metric) == 4


@pytest.mark.parametrize(
    "query",
    [
        "<script>alert(1)</script>",
        "[unclosed(regex*\\?",
        '"quoted\'value',
        "   ",
    ],
)
def test_adversarial_explorer_search(query: str) -> None:
    at = _new_app("light").run()
    explorer_opt = next(opt for opt in at.segmented_control(key="view").options if "Explorer" in opt)
    at.segmented_control(key="view").set_value(explorer_opt).run()
    at.text_input(key="explorer_search").set_value(query).run()
    assert not at.exception
    assert not at.error


def test_theme_toggle_round_trip() -> None:
    at = _new_app("light").run()
    assert at.button(key="theme_toggle_btn").label == "Dark"

    at.button(key="theme_toggle_btn").click().run()
    assert not at.exception
    assert at.button(key="theme_toggle_btn").label == "Light"

    at.button(key="theme_toggle_btn").click().run()
    assert not at.exception
    assert at.button(key="theme_toggle_btn").label == "Dark"


def test_theme_helpers_sanity() -> None:
    light = chart_tokens("light")
    dark = chart_tokens("dark")
    assert light["is_dark"] is False
    assert dark["is_dark"] is True
    assert light["canvas"] != dark["canvas"]
    assert build_theme_sync_script("Invalid", 1) == ""
    assert "data-apple-theme-sync" in build_theme_sync_script("Dark", 3)
