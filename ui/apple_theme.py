"""Apple HIG & Swift Charts-calibrated theme engine for Streamlit 1.69 + ECharts 6.1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

APPLE_FONT_STACK = (
    '-apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", '
    '"SF Pro Rounded", "Inter", system-ui, sans-serif'
)
APPLE_MONO_STACK = '"SF Mono", ui-monospace, Menlo, Monaco, "Cascadia Mono", monospace'

DARK_TOKENS_CSS = """
:root {
    --apple-canvas: #0B0D0C;
    --apple-canvas-glow-a: rgba(48, 209, 88, 0.075);
    --apple-canvas-glow-b: rgba(64, 200, 224, 0.045);
    --apple-surface-card: rgba(24, 28, 26, 0.82);
    --apple-surface-card-solid: #181C1A;
    --apple-surface-hover: rgba(30, 35, 32, 0.90);
    --apple-glass-bg: rgba(28, 32, 30, 0.72);
    --apple-glass-popover: rgba(28, 32, 30, 0.84);
    --apple-glass-header: rgba(11, 13, 12, 0.72);
    --apple-glass-blur: 28px;
    --apple-glass-sat: 190%;

    --apple-accent: #4ADE80;
    --apple-accent-hover: #6EE7B7;
    --apple-accent-ink: #06210E;
    --apple-accent-soft: rgba(74, 222, 128, 0.22);
    --apple-accent-border: rgba(74, 222, 128, 0.56);
    --apple-accent-glow: rgba(74, 222, 128, 0.28);
    --apple-banner-bg: rgba(48, 209, 88, 0.12);
    --apple-banner-border: rgba(74, 222, 128, 0.30);

    --apple-teal: #40C8E0;
    --apple-amber: #FF9F0A;
    --apple-indigo: #818CF8;
    --apple-red: #FF453A;
    --apple-red-soft: rgba(255, 69, 58, 0.16);

    --apple-text-1: #F5F5F7;
    --apple-text-2: #B8B8BE;
    --apple-text-3: #86868B;

    --apple-border: rgba(255, 255, 255, 0.09);
    --apple-border-strong: rgba(255, 255, 255, 0.15);
    --apple-specular: rgba(255, 255, 255, 0.11);
    --apple-track-bg: rgba(255, 255, 255, 0.08);
    --apple-thumb-bg: #2A312D;
    --apple-ctrl-bg: rgba(34, 40, 37, 0.72);
    --apple-ctrl-hover: rgba(255, 255, 255, 0.08);
    --apple-table-head: #1C211E;
    --apple-table-row-hover: rgba(48, 209, 88, 0.08);
    --apple-scrim: rgba(0, 0, 0, 0.48);
    --apple-scrollbar: rgba(255, 255, 255, 0.20);
    --apple-scrollbar-hover: rgba(255, 255, 255, 0.34);

    --shadow-card:
        0 1px 2px rgba(0, 0, 0, 0.35),
        0 10px 28px -8px rgba(0, 0, 0, 0.45),
        inset 0 1px 0 var(--apple-specular);
    --shadow-card-hover:
        0 2px 8px rgba(0, 0, 0, 0.42),
        0 18px 40px -10px rgba(0, 0, 0, 0.56),
        inset 0 1px 0 rgba(255, 255, 255, 0.16);
    --shadow-dock:
        0 2px 4px rgba(0, 0, 0, 0.35),
        0 12px 32px -10px rgba(0, 0, 0, 0.52),
        inset 0 1px 0 rgba(255, 255, 255, 0.12);
    --shadow-thumb:
        0 1px 4px rgba(0, 0, 0, 0.45),
        inset 0 1px 0 rgba(255, 255, 255, 0.12);
    --shadow-floating:
        0 24px 60px -12px rgba(0, 0, 0, 0.65),
        0 0 0 1px var(--apple-border-strong);
}
"""

ECHARTS_MOTION: dict[str, Any] = {
    "animation": True,
    "animationDuration": 620,
    "animationDurationUpdate": 380,
    "animationEasing": "cubicOut",
    "animationEasingUpdate": "cubicInOut",
}

ECHARTS_DRAWER_MOTION: dict[str, Any] = {
    "animation": True,
    "animationDuration": 360,
    "animationDurationUpdate": 260,
    "animationEasing": "cubicOut",
    "animationEasingUpdate": "cubicInOut",
}


@st.cache_data(show_spinner=False)
def load_apple_stylesheet(css_path_str: str, mtime_ns: int, theme_type: str) -> str:
    """Read and cache the external Apple HIG stylesheet with deterministic mode tokens."""
    _ = mtime_ns
    raw_css = Path(css_path_str).read_text(encoding="utf-8")
    override = DARK_TOKENS_CSS if theme_type == "dark" else ""
    injected = raw_css.replace("/*__APPLE_DARK_TOKENS_HOOK__*/", override)
    return f"<style>{injected}</style>"


def chart_tokens(theme_type: str | None = None) -> dict[str, Any]:
    """Return calibrated Apple HIG design tokens for Light or Dark mode."""
    active = theme_type if theme_type in ("light", "dark") else st.context.theme.type
    if active == "dark":
        return {
            "is_dark": True,
            "canvas": "#0B0D0C",
            "surface": "#181C1A",
            "primary": "#30D158",
            "primary_end": "#5BE07C",
            "primary_muted_start": "#1E3A28",
            "primary_muted_end": "#2B563A",
            "primary_soft": "rgba(48, 209, 88, 0.16)",
            "teal": "#40C8E0",
            "teal_end": "#64D2FF",
            "amber": "#FF9F0A",
            "amber_end": "#FFD60A",
            "indigo": "#818CF8",
            "slate": "#98989D",
            "palette": ["#30D158", "#40C8E0", "#FF9F0A", "#818CF8", "#98989D", "#34D399"],
            "text": "#F5F5F7",
            "muted": "#A1A1A6",
            "tertiary": "#6E6E73",
            "grid_line": "rgba(255, 255, 255, 0.085)",
            "axis_line": "rgba(255, 255, 255, 0.12)",
            "pointer_shadow": "rgba(255, 255, 255, 0.045)",
            "pointer_line": "rgba(245, 245, 247, 0.30)",
            "tooltip_bg": "rgba(28, 32, 30, 0.80)",
            "tooltip_border": "rgba(255, 255, 255, 0.12)",
            "tooltip_shadow": "0 14px 36px rgba(0, 0, 0, 0.52)",
            "cell_border": "#141816",
            "heatmap_label": "#F5F5F7",
            "mark_badge_bg": "rgba(48, 209, 88, 0.16)",
            "mark_badge_border": "rgba(48, 209, 88, 0.36)",
            "seq_range": ["#141D17", "#182E20", "#1A4428", "#1B6030", "#1B8039"],
            "div_range": ["#8A3F14", "#5C351D", "#222925", "#194C2A", "#177834"],
            "zoom_bg": "rgba(255, 255, 255, 0.04)",
            "zoom_filler": "rgba(48, 209, 88, 0.16)",
            "zoom_border": "rgba(255, 255, 255, 0.09)",
            "zoom_handle": "#30D158",
        }
    return {
        "is_dark": False,
        "canvas": "#F5F5F7",
        "surface": "#FFFFFF",
        "primary": "#0A7E26",
        "primary_end": "#16A34A",
        "primary_muted_start": "#C8E6CE",
        "primary_muted_end": "#9CD3A7",
        "primary_soft": "rgba(10, 126, 38, 0.10)",
        "teal": "#0D9488",
        "teal_end": "#14B8A6",
        "amber": "#D97706",
        "amber_end": "#F59E0B",
        "indigo": "#4F46E5",
        "slate": "#6E6E73",
        "palette": ["#0A7E26", "#0D9488", "#D97706", "#4F46E5", "#6E6E73", "#059669"],
        "text": "#1D1D1F",
        "muted": "#6E6E73",
        "tertiary": "#86868B",
        "grid_line": "rgba(0, 0, 0, 0.065)",
        "axis_line": "rgba(0, 0, 0, 0.10)",
        "pointer_shadow": "rgba(10, 126, 38, 0.055)",
        "pointer_line": "rgba(29, 29, 31, 0.24)",
        "tooltip_bg": "rgba(255, 255, 255, 0.78)",
        "tooltip_border": "rgba(0, 0, 0, 0.075)",
        "tooltip_shadow": "0 12px 32px rgba(0, 0, 0, 0.16)",
        "cell_border": "#FFFFFF",
        "heatmap_label": "#1D1D1F",
        "mark_badge_bg": "rgba(10, 126, 38, 0.09)",
        "mark_badge_border": "rgba(10, 126, 38, 0.24)",
        "seq_range": ["#ECF5EE", "#D3EAD7", "#AEE0B7", "#7FD090", "#54C471"],
        "div_range": ["#F6D5C0", "#FCE8DB", "#F1F3F2", "#CBEBD3", "#86D99A"],
        "zoom_bg": "rgba(0, 0, 0, 0.03)",
        "zoom_filler": "rgba(10, 126, 38, 0.13)",
        "zoom_border": "rgba(0, 0, 0, 0.07)",
        "zoom_handle": "#0A7E26",
    }


def linear_gradient(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color_start: str,
    color_end: str,
) -> dict[str, Any]:
    """Return a JSON-serializable ECharts linear gradient definition."""
    return {
        "type": "linear",
        "x": x0,
        "y": y0,
        "x2": x1,
        "y2": y1,
        "colorStops": [
            {"offset": 0, "color": color_start},
            {"offset": 1, "color": color_end},
        ],
    }


def apple_tooltip(
    tokens: dict[str, Any],
    *,
    trigger: str = "axis",
    axis_pointer: str = "shadow",
    value_formatter: str | None = None,
    formatter: str | None = None,
    position: str | None = None,
) -> dict[str, Any]:
    """Build an Apple frosted Liquid Glass ECharts tooltip specification."""
    spec: dict[str, Any] = {
        "trigger": trigger,
        "backgroundColor": tokens["tooltip_bg"],
        "borderWidth": 0,
        "padding": [10, 14],
        "textStyle": {
            "color": tokens["text"],
            "fontFamily": APPLE_FONT_STACK,
            "fontSize": 12.5,
            "fontWeight": 500,
        },
        "extraCssText": (
            "backdrop-filter: blur(18px) saturate(180%);"
            "-webkit-backdrop-filter: blur(18px) saturate(180%);"
            "border-radius: 14px;"
            f"border: 1px solid {tokens['tooltip_border']};"
            f"box-shadow: {tokens['tooltip_shadow']};"
            "font-variant-numeric: tabular-nums lining-nums;"
            "font-feature-settings: 'tnum' 1, 'lnum' 1;"
        ),
    }
    if trigger == "axis":
        if axis_pointer == "shadow":
            spec["axisPointer"] = {
                "type": "shadow",
                "shadowStyle": {"color": tokens["pointer_shadow"]},
            }
        else:
            spec["axisPointer"] = {
                "type": "line",
                "lineStyle": {"color": tokens["pointer_line"], "width": 1, "type": "dashed"},
            }
    if value_formatter:
        spec["valueFormatter"] = value_formatter
    if formatter:
        spec["formatter"] = formatter
    if position:
        spec["position"] = position
    return spec


def apple_text_style(tokens: dict[str, Any], *, color_key: str = "muted", size: int = 11.5) -> dict[str, Any]:
    return {
        "color": tokens[color_key],
        "fontFamily": APPLE_FONT_STACK,
        "fontSize": size,
    }


def apple_data_zoom(tokens: dict[str, Any]) -> list[dict[str, Any]]:
    """Minimalist rounded Apple-style dataZoom scrubber."""
    return [
        {"type": "inside"},
        {
            "type": "slider",
            "height": 18,
            "bottom": 6,
            "borderColor": tokens["zoom_border"],
            "backgroundColor": tokens["zoom_bg"],
            "fillerColor": tokens["zoom_filler"],
            "handleSize": "115%",
            "handleStyle": {
                "color": tokens["zoom_handle"],
                "borderColor": tokens["surface"],
                "borderWidth": 2,
                "shadowBlur": 6,
                "shadowColor": "rgba(0,0,0,0.22)",
            },
            "moveHandleSize": 4,
            "dataBackground": {
                "lineStyle": {"color": tokens["primary"], "opacity": 0.35, "width": 1},
                "areaStyle": {"color": tokens["primary"], "opacity": 0.08},
            },
            "selectedDataBackground": {
                "lineStyle": {"color": tokens["primary"], "opacity": 0.85, "width": 1.2},
                "areaStyle": {"color": tokens["primary"], "opacity": 0.22},
            },
            "textStyle": apple_text_style(tokens, size=10.5),
            "brushSelect": False,
        },
    ]


def apple_mark_line_label(tokens: dict[str, Any], text: str, *, position: str = "end") -> dict[str, Any]:
    return {
        "formatter": text,
        "position": position,
        "distance": 8,
        "color": tokens["primary"],
        "backgroundColor": tokens["mark_badge_bg"],
        "borderColor": tokens["mark_badge_border"],
        "borderWidth": 1,
        "borderRadius": 999,
        "padding": [3, 8],
        "fontSize": 10.5,
        "fontWeight": 600,
        "fontFamily": APPLE_FONT_STACK,
    }


def apply_base_chart_style(spec: dict[str, Any], tokens: dict[str, Any], *, drawer: bool = False) -> dict[str, Any]:
    """Apply consistent Apple Swift Charts motion and font defaults across any ECharts spec."""
    motion = ECHARTS_DRAWER_MOTION if drawer else ECHARTS_MOTION
    styled: dict[str, Any] = {
        **motion,
        "backgroundColor": "transparent",
        "textStyle": {
            "fontFamily": APPLE_FONT_STACK,
            "color": tokens["muted"],
        },
        "color": tokens["palette"],
        **spec,
    }
    return styled


def build_theme_sync_script(target_label: str, nonce: int) -> str:
    """Return a minimal one-shot script that syncs Streamlit's native theme menu.

    Keeps Glide Data Grid canvases, metric sparklines, and Streamlit settings in
    lockstep with the custom Apple HIG tokens without forcing a full page reload.
    Uses one close action per async tick so React never toggles the menu back open.
    """
    if target_label not in ("Light", "Dark"):
        return ""
    return (
        f'<div data-theme-sync="{target_label}-{int(nonce)}" style="display:none"></div>'
        "<script>(function(){"
        f"const target = '{target_label}';"
        "const itemSel = `[data-testid=\"stMainMenuItem-theme-${target}\"]`;"
        "const menuListSel = '[data-testid=\"stMainMenuList\"]';"
        "const menuBtnSel = '[data-testid=\"stMainMenu\"] button';"
        "let attempts = 0;"
        "let closeStep = 0;"
        "let finished = false;"
        "const maxAttempts = 20;"
        "document.documentElement.setAttribute('data-apple-theme-sync', '1');"
        "const failsafe = setTimeout(finish, 1600);"
        "function isMenuOpen(){"
        "  const btn = document.querySelector(menuBtnSel);"
        "  return Boolean(document.querySelector(menuListSel)) || (btn && btn.getAttribute('aria-expanded') === 'true');"
        "}"
        "function finish(){"
        "  if (finished) return;"
        "  finished = true;"
        "  clearTimeout(failsafe);"
        "  document.documentElement.removeAttribute('data-apple-theme-sync');"
        "  const btn = document.querySelector(menuBtnSel);"
        "  if (btn && btn.blur) btn.blur();"
        "}"
        "function closeMenu(){"
        "  if (finished) return;"
        "  if (!isMenuOpen()) { finish(); return; }"
        "  if (closeStep === 0) {"
        "    const el = document.querySelector(menuListSel) || document.activeElement || document;"
        "    el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', code: 'Escape', keyCode: 27, which: 27, bubbles: true, cancelable: true, composed: true }));"
        "  } else if (closeStep === 1) {"
        "    const outside = document.querySelector('h1') || document.body;"
        "    const opts = { bubbles: true, cancelable: true, clientX: 8, clientY: 8, view: window };"
        "    outside.dispatchEvent(new MouseEvent('mousedown', opts));"
        "    outside.dispatchEvent(new MouseEvent('mouseup', opts));"
        "  } else if (closeStep === 2) {"
        "    const btn = document.querySelector(menuBtnSel);"
        "    if (btn) btn.click();"
        "  } else {"
        "    finish();"
        "    return;"
        "  }"
        "  closeStep += 1;"
        "  setTimeout(closeMenu, 80);"
        "}"
        "function step(){"
        "  if (finished) return;"
        "  const item = document.querySelector(itemSel);"
        "  if (item) {"
        "    if (item.getAttribute('aria-checked') !== 'true') {"
        "      item.click();"
        "      setTimeout(closeMenu, 70);"
        "    } else {"
        "      closeMenu();"
        "    }"
        "    return;"
        "  }"
        "  if (attempts === 0) {"
        "    const btn = document.querySelector(menuBtnSel);"
        "    if (!btn) { finish(); return; }"
        "    if (btn.getAttribute('aria-expanded') !== 'true') btn.click();"
        "  }"
        "  attempts += 1;"
        "  if (attempts < maxAttempts) setTimeout(step, 35);"
        "  else closeMenu();"
        "}"
        "requestAnimationFrame(step);"
        "})();</script>"
    )
