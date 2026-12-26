"""Headless end-to-end Streamlit AppTest suite for app.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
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


@pytest.mark.parametrize("ctx_theme", ["light", "dark"])
def test_defaults_to_light_mode_and_simple_ux(ctx_theme: str) -> None:
    """First visit always defaults to crisp Light Mode + Simple Mode."""
    at = _new_app(theme=ctx_theme).run()
    assert not at.exception
    assert not at.error
    assert len(at.metric) == 4
    assert at.metric[0].value.startswith("₹")
    # Regardless of browser preference, initial load starts in Light Mode (button offers Dark).
    assert at.button(key="theme_toggle_btn").label == "Dark"
    assert at.segmented_control(key="ux_mode").value == "Simple"
    simple_tabs = at.segmented_control(key="view_simple").options
    assert len(simple_tabs) == 3
    assert all("Pricing" not in opt for opt in simple_tabs)
    assert not any(b.key == "data_menu_btn" for b in at.button)


def test_simple_and_analyst_views_render_cleanly() -> None:
    at = _new_app("light").run()
    assert not at.exception

    # Walk all 3 Simple tabs.
    for opt in at.segmented_control(key="view_simple").options:
        at.segmented_control(key="view_simple").set_value(opt).run()
        assert not at.exception, f"Simple tab {opt} raised an exception"
        assert not at.error, f"Simple tab {opt} showed an error"

    # Switch to Analyst mode -> unlocks Pricing, Data quality audit & clean ?mode=analyst slug.
    at.segmented_control(key="ux_mode").set_value("Analyst").run()
    assert not at.exception
    assert at.query_params["mode"] == "analyst"

    analyst_tabs = at.segmented_control(key="view_analyst").options
    assert len(analyst_tabs) == 4
    for opt in analyst_tabs:
        at.segmented_control(key="view_analyst").set_value(opt).run()
        assert not at.exception, f"Analyst tab {opt} raised an exception"
        assert not at.error, f"Analyst tab {opt} showed an error"
    assert "view" not in at.query_params or ":material/" not in at.query_params["view"]


def test_multi_pill_filter_empty_recovery_and_reset_clears_search() -> None:
    at = _new_app("light").run()
    assert not at.exception

    # Filter to Tier 1 and verify row slice updates.
    at.pills(key="tiers").set_value(["Tier 1"]).run()
    assert not at.exception
    assert "15,958" in "".join(el.value for el in at.html)

    # Set a search query in Browse, then hit header Reset -> must clear search too.
    browse_opt = next(opt for opt in at.segmented_control(key="view_simple").options if "Browse" in opt)
    at.segmented_control(key="view_simple").set_value(browse_opt).run()
    at.text_input(key="explorer_search").set_value("dairy").run()
    assert not at.exception
    assert at.text_input(key="explorer_search").value == "dairy"

    at.button(key="reset_filters_header").click().run()
    assert not at.exception
    assert at.text_input(key="explorer_search").value == ""
    assert "50,000" in "".join(el.value for el in at.html)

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

    # Simulate reset directly while bound query param exists (regression test for StreamlitAPIException).
    at.pills(key="tiers").set_value(["Tier 1"]).run()
    assert not at.exception
    at.button(key="reset_filters_header").click().run()
    assert not at.exception
    assert not at.error
    assert at.pills(key="tiers").value == []
    assert "tiers" not in at.query_params
    assert "50,000" in "".join(el.value for el in at.html)


def test_extreme_single_row_filter_all_analyst_views() -> None:
    """Narrow filters to 1 row and confirm corr=N/A & single-year trend never crash."""
    clean_df = pd.read_csv(PROJECT_ROOT / "data" / "blinkit_clean_data.csv", encoding="utf-8")
    mrp_counts = clean_df["Item_MRP"].value_counts()
    unique_mrp = float(mrp_counts[mrp_counts == 1].index[0])
    row = clean_df.loc[clean_df["Item_MRP"] == unique_mrp].iloc[0]

    at = _new_app("light").run()
    at.segmented_control(key="ux_mode").set_value("Analyst").run()
    at.pills(key="outlet_types").set_value([str(row["Outlet_Type"])]).run()
    at.pills(key="tiers").set_value([str(row["Outlet_Location_Type"])]).run()
    at.pills(key="sizes").set_value([str(row["Outlet_Size"])]).run()
    at.pills(key="fat_contents").set_value([str(row["Item_Fat_Content"])]).run()
    at.multiselect(key="item_types").set_value([str(row["Item_Type"])]).run()
    at.slider(key="mrp_range").set_range(float(row["Item_MRP"]), float(row["Item_MRP"])).run()
    assert not at.exception

    for opt in at.segmented_control(key="view_analyst").options:
        at.segmented_control(key="view_analyst").set_value(opt).run()
        assert not at.exception, f"Single-row slice crashed on {opt}"
        if "Pricing" in opt:
            captions = " ".join(c.value for c in at.caption)
            assert "N/A" in captions


def test_tampered_and_legacy_url_query_params_are_sanitized() -> None:
    at = _new_app("light")
    at.query_params["tiers"] = ["InvalidTier", "Tier 1"]
    at.query_params["outlet_types"] = "BogusFormat"
    at.query_params["view"] = ":material/sell: Pricing"
    at.query_params["mode"] = "hacker"
    at.query_params["fat_contents"] = "<script>alert(1)</script>"
    at.run()

    assert not at.exception
    assert not at.error
    assert at.query_params["tiers"] == "Tier 1"
    assert at.pills(key="tiers").value == ["Tier 1"]
    assert "outlet_types" not in at.query_params
    assert "mode" not in at.query_params
    assert "fat_contents" not in at.query_params
    # Invalid mode fell back to Simple, so pricing view safely fell back to Overview (dropped from URL).
    assert "view" not in at.query_params


def test_clean_url_slug_loads_analyst_pricing() -> None:
    at = _new_app("light")
    at.query_params["mode"] = "analyst"
    at.query_params["view"] = "pricing"
    at.run()
    assert not at.exception
    assert at.segmented_control(key="ux_mode").value == "Analyst"
    assert "Pricing" in at.segmented_control(key="view_analyst").value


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
    browse_opt = next(opt for opt in at.segmented_control(key="view_simple").options if "Browse" in opt)
    at.segmented_control(key="view_simple").set_value(browse_opt).run()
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
