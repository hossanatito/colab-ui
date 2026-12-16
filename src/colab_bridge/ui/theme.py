"""Look and feel: one neutral system with a single cobalt accent, Figtree type, flat hairline panels.

Palette "cool grey + cobalt": the interface stays neutral and cobalt marks only the main action,
focus, links, checks and progress. Dark mode follows the system setting (Gradio adds ``.dark``).
Fonts are bundled in ``static/fonts`` (SIL OFL) so the dashboard makes no outside requests.
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr

STATIC_DIR = Path(__file__).parent / "static"
STATIC_URL = "/cb-static"

# --- tokens (light / dark) ---------------------------------------------------------------
INK, INK_D = "#0b0c0e", "#eef0f3"
MUTED, MUTED_D = "#5d6470", "#9a9ca3"
GROUND, GROUND_D = "#eef0f3", "#0b0c0e"
PANEL, PANEL_D = "#ffffff", "#141517"
SURFACE, SURFACE_D = "#e2e5ea", "#222428"
SUBTLE, SUBTLE_D = "#f5f6f8", "#1a1c1f"  # zebra rows, code, hover fills
LINE, LINE_D = "#d6dae0", "#2a2c30"
LINE_STRONG, LINE_STRONG_D = "#b4bac4", "#3d4046"
ACCENT, ACCENT_D = "#1f2de6", "#5b8cff"  # OKLCH hue 267 / 265: blue, not violet
ACCENT_HOVER = "#1c28c8"  # 14% toward the ink
ACCENT_SOFT, ACCENT_SOFT_D = "#e8ebfd", "#18203d"
EASE = "cubic-bezier(.2,.8,.2,1)"

FONT = ["Figtree", "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"]
FONT_MONO = ["JetBrains Mono", "Cascadia Mono", "Consolas", "ui-monospace", "monospace"]

neutral = gr.themes.Color(name="cool", c50="#f5f6f8", c100="#eef0f3", c200="#e2e5ea", c300="#cdd1d8",
                          c400="#9ba1ab", c500="#6f7682", c600="#5d6470", c700="#3c414a", c800="#24272c",
                          c900="#17181a", c950="#0b0c0e")
cobalt = gr.themes.Color(name="cobalt", c50="#eef0fe", c100="#e0e4fd", c200="#c4cbfb", c300="#9ea9f7",
                         c400="#6878f0", c500="#3c4aea", c600="#1f2de6", c700="#1a25c0", c800="#171f99",
                         c900="#141b78", c950="#0d1148")


def make_theme() -> gr.themes.Base:
    theme = gr.themes.Base(primary_hue=cobalt, secondary_hue=neutral, neutral_hue=neutral,
                           radius_size=gr.themes.Size(xxs="2px", xs="3px", sm="4px", md="6px", lg="8px",
                                                      xl="8px", xxl="10px"),
                           text_size=gr.themes.Size(xxs="11px", xs="12px", sm="13px", md="15px", lg="16px",
                                                    xl="20px", xxl="24px"),
                           font=FONT, font_mono=FONT_MONO)
    return theme.set(
        body_background_fill=GROUND, body_background_fill_dark=GROUND_D,
        body_text_color=INK, body_text_color_dark=INK_D,
        body_text_color_subdued=MUTED, body_text_color_subdued_dark=MUTED_D,
        body_text_size="15px",
        background_fill_primary=PANEL, background_fill_primary_dark=PANEL_D,
        background_fill_secondary=SUBTLE, background_fill_secondary_dark=SUBTLE_D,
        border_color_primary=LINE, border_color_primary_dark=LINE_D,
        border_color_accent=ACCENT, border_color_accent_dark=ACCENT_D,
        border_color_accent_subdued=LINE_STRONG, border_color_accent_subdued_dark=LINE_STRONG_D,
        color_accent=ACCENT,
        color_accent_soft=ACCENT_SOFT, color_accent_soft_dark=ACCENT_SOFT_D,
        link_text_color=ACCENT, link_text_color_dark=ACCENT_D,
        link_text_color_hover=ACCENT_HOVER, link_text_color_hover_dark=ACCENT_D,
        link_text_color_visited=ACCENT, link_text_color_visited_dark=ACCENT_D,
        link_text_color_active=ACCENT, link_text_color_active_dark=ACCENT_D,
        loader_color=ACCENT, loader_color_dark=ACCENT_D, slider_color=ACCENT, slider_color_dark=ACCENT_D,
        shadow_drop="0 1px 2px rgba(11,12,14,.06)", shadow_drop_lg="0 12px 32px rgba(11,12,14,.14)",
        shadow_spread="3px", shadow_inset="none",
        layout_gap="16px",
        # blocks: one card recipe (panel, hairline, 8px, no shadow)
        block_background_fill=PANEL, block_background_fill_dark=PANEL_D,
        block_border_color=LINE, block_border_color_dark=LINE_D, block_border_width="1px",
        block_shadow="none", block_shadow_dark="none", block_radius="8px", block_padding="12px",
        panel_background_fill=PANEL, panel_background_fill_dark=PANEL_D,
        panel_border_color=LINE, panel_border_color_dark=LINE_D, panel_border_width="0px",
        # labels: plain 13px/500 sentence case, no pills
        block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
        block_title_border_width="0px", block_title_padding="0", block_title_radius="0",
        block_title_text_color=INK, block_title_text_color_dark=INK_D,
        block_title_text_size="13px", block_title_text_weight="500",
        block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
        block_label_border_width="0px", block_label_shadow="none", block_label_padding="2px 4px",
        block_label_text_color=MUTED, block_label_text_color_dark=MUTED_D,
        block_label_text_size="13px", block_label_text_weight="500",
        block_info_text_color=MUTED, block_info_text_color_dark=MUTED_D, block_info_text_size="13px",
        accordion_text_color=INK, accordion_text_color_dark=INK_D,
        # inputs
        input_background_fill=PANEL, input_background_fill_dark="#0f1012",
        input_background_fill_focus=PANEL, input_background_fill_focus_dark="#0f1012",
        input_background_fill_hover=PANEL, input_background_fill_hover_dark="#0f1012",
        input_border_color=LINE, input_border_color_dark=LINE_D,
        input_border_color_hover=LINE_STRONG, input_border_color_hover_dark=LINE_STRONG_D,
        input_border_color_focus=ACCENT, input_border_color_focus_dark=ACCENT_D,
        input_border_width="1px", input_radius="6px", input_padding="9px 12px", input_text_size="15px",
        input_shadow="none", input_shadow_dark="none",
        input_shadow_focus="0 0 0 3px rgba(31,45,230,.16)", input_shadow_focus_dark="0 0 0 3px rgba(91,140,255,.22)",
        input_placeholder_color="#8a909b", input_placeholder_color_dark="#6c6f76",
        # buttons: one filled primary, one outlined secondary; stop = secondary with a red label
        button_border_width="1px", button_transform_hover="translateY(-1px)",
        button_transform_active="translateY(1px) scale(.985)",
        button_transition=(f"background-color 150ms {EASE}, border-color 150ms {EASE}, color 150ms {EASE}, "
                           f"transform 150ms {EASE}"),
        button_large_padding="10px 20px", button_large_radius="6px", button_large_text_size="15px",
        button_large_text_weight="500",
        button_medium_padding="8px 16px", button_medium_radius="6px", button_medium_text_size="15px",
        button_medium_text_weight="500",
        button_small_padding="5px 12px", button_small_radius="6px", button_small_text_size="13px",
        button_small_text_weight="500",
        button_primary_background_fill=ACCENT, button_primary_background_fill_dark=INK_D,
        button_primary_background_fill_hover=ACCENT_HOVER, button_primary_background_fill_hover_dark="#d2d5db",
        button_primary_border_color=ACCENT, button_primary_border_color_dark=INK_D,
        button_primary_border_color_hover=ACCENT_HOVER, button_primary_border_color_hover_dark="#d2d5db",
        button_primary_text_color="#ffffff", button_primary_text_color_dark=INK,
        button_primary_text_color_hover="#ffffff", button_primary_text_color_hover_dark=INK,
        button_primary_shadow="none", button_primary_shadow_hover="none", button_primary_shadow_active="none",
        button_secondary_background_fill=PANEL, button_secondary_background_fill_dark=PANEL_D,
        button_secondary_background_fill_hover=SUBTLE, button_secondary_background_fill_hover_dark=SURFACE_D,
        button_secondary_border_color=LINE, button_secondary_border_color_dark=LINE_D,
        button_secondary_border_color_hover=LINE_STRONG, button_secondary_border_color_hover_dark=LINE_STRONG_D,
        button_secondary_text_color=INK, button_secondary_text_color_dark=INK_D,
        button_secondary_text_color_hover=INK, button_secondary_text_color_hover_dark=INK_D,
        button_secondary_shadow="none", button_secondary_shadow_hover="none", button_secondary_shadow_active="none",
        button_cancel_background_fill=PANEL, button_cancel_background_fill_dark=PANEL_D,
        button_cancel_background_fill_hover="#fdf3f2", button_cancel_background_fill_hover_dark="#2a1716",
        button_cancel_border_color=LINE, button_cancel_border_color_dark=LINE_D,
        button_cancel_border_color_hover="#e8b4ae", button_cancel_border_color_hover_dark="#6b2c26",
        button_cancel_text_color="#b42318", button_cancel_text_color_dark="#ff8a7d",
        button_cancel_text_color_hover="#b42318", button_cancel_text_color_hover_dark="#ff8a7d",
        button_cancel_shadow="none", button_cancel_shadow_hover="none", button_cancel_shadow_active="none",
        # checks and radios: checks in the accent, segmented radios select in ink
        checkbox_background_color=PANEL, checkbox_background_color_dark="#0f1012",
        checkbox_background_color_hover=PANEL, checkbox_background_color_hover_dark="#0f1012",
        checkbox_background_color_focus=PANEL, checkbox_background_color_focus_dark="#0f1012",
        checkbox_background_color_selected=ACCENT, checkbox_background_color_selected_dark=ACCENT_D,
        checkbox_border_color=LINE_STRONG, checkbox_border_color_dark=LINE_STRONG_D,
        checkbox_border_color_hover=MUTED, checkbox_border_color_hover_dark=MUTED_D,
        checkbox_border_color_focus=ACCENT, checkbox_border_color_focus_dark=ACCENT_D,
        checkbox_border_color_selected=ACCENT, checkbox_border_color_selected_dark=ACCENT_D,
        checkbox_border_radius="4px", checkbox_border_width="1px", checkbox_shadow="none",
        checkbox_label_background_fill=PANEL, checkbox_label_background_fill_dark=PANEL_D,
        checkbox_label_background_fill_hover=SUBTLE, checkbox_label_background_fill_hover_dark=SURFACE_D,
        checkbox_label_background_fill_selected=INK, checkbox_label_background_fill_selected_dark=INK_D,
        checkbox_label_border_color=LINE, checkbox_label_border_color_dark=LINE_D,
        checkbox_label_border_color_hover=LINE_STRONG, checkbox_label_border_color_hover_dark=LINE_STRONG_D,
        checkbox_label_border_color_selected=INK, checkbox_label_border_color_selected_dark=INK_D,
        checkbox_label_border_width="1px", checkbox_label_gap="6px", checkbox_label_padding="6px 12px",
        checkbox_label_shadow="none", checkbox_label_shadow_hover="none", checkbox_label_shadow_active="none",
        checkbox_label_text_color=INK, checkbox_label_text_color_dark=INK_D,
        checkbox_label_text_color_selected=GROUND, checkbox_label_text_color_selected_dark=INK,
        checkbox_label_text_size="14px", checkbox_label_text_weight="500",
        # tables and code
        table_border_color=LINE, table_border_color_dark=LINE_D,
        table_even_background_fill=PANEL, table_even_background_fill_dark=PANEL_D,
        table_odd_background_fill=SUBTLE, table_odd_background_fill_dark=SUBTLE_D,
        table_row_focus=ACCENT_SOFT, table_row_focus_dark=ACCENT_SOFT_D,
        table_text_color=INK, table_text_color_dark=INK_D, table_radius="8px",
        code_background_fill=SUBTLE, code_background_fill_dark="#0f1012",
        chatbot_text_size="16px", prose_text_size="15px", prose_header_text_weight="600",
        section_header_text_weight="600",
        error_background_fill="#fef3f2", error_background_fill_dark="#2a1716",
        error_border_color="#f2c2bb", error_border_color_dark="#6b2c26",
        error_text_color="#b42318", error_text_color_dark="#ff8a7d",
        error_icon_color="#b42318", error_icon_color_dark="#ff8a7d",
    )


def _font_faces() -> str:
    base = f"{STATIC_URL}/fonts"
    latin = ("U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, "
             "U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD")
    latin_ext = ("U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, "
                 "U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, "
                 "U+A720-A7FF")
    return (
        f"@font-face {{ font-family: 'Figtree'; font-style: normal; font-weight: 300 900; font-display: swap;"
        f" src: url('{base}/figtree-latin-ext.woff2') format('woff2'); unicode-range: {latin_ext}; }}\n"
        f"@font-face {{ font-family: 'Figtree'; font-style: normal; font-weight: 300 900; font-display: swap;"
        f" src: url('{base}/figtree-latin.woff2') format('woff2'); unicode-range: {latin}; }}\n"
        f"@font-face {{ font-family: 'JetBrains Mono'; font-style: normal; font-weight: 400 600; font-display: swap;"
        f" src: url('{base}/jetbrains-mono-latin.woff2') format('woff2'); unicode-range: {latin}; }}\n"
    )


HEAD = (f'<link rel="preload" href="{STATIC_URL}/fonts/figtree-latin.woff2" as="font" type="font/woff2" '
        'crossorigin>')

CSS = _font_faces() + """
:root { --cb-ease: cubic-bezier(.2,.8,.2,1); --cb-ok: #15803d; --cb-busy: #b45309; --cb-bad: #b42318; }
.dark { --cb-ok: #4ade80; --cb-busy: #fbbf24; --cb-bad: #ff8a7d; --color-accent: #5b8cff; }
body, .gradio-container { font-feature-settings: "ss01" 0; -webkit-font-smoothing: antialiased; }
.gradio-container { letter-spacing: -0.003em; }
footer { display: none !important; }

/* focus: a 2px ring in the action colour, never animated */
button:focus-visible, a:focus-visible, [role="tab"]:focus-visible, label:focus-within:has(input:focus-visible) {
  outline: 2px solid var(--color-accent); outline-offset: 2px; transition: none; }

/* ---------------------------------------------------------------- status header */
.cb-header { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 40px; padding: 14px 20px;
  border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary); }
.cb-state { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; min-width: 240px; }
.cb-state-label { font-size: 20px; font-weight: 600; letter-spacing: -0.015em; }
.cb-dot { position: relative; width: 10px; height: 10px; border-radius: 50%; background: #9ba1ab; flex: none; }
.cb-ok .cb-dot { background: var(--cb-ok); }
.cb-bad .cb-dot { background: var(--cb-bad); }
.cb-busy .cb-dot { background: var(--cb-busy); }
.cb-busy .cb-dot::after { content: ""; position: absolute; inset: 0; border-radius: 50%; background: var(--cb-busy);
  animation: cb-ring 2.4s linear infinite; }
@keyframes cb-ring { 0% { transform: scale(1); opacity: .45; } 70%, 100% { transform: scale(2.6); opacity: 0; } }
.cb-detail { color: var(--body-text-color-subdued); font-size: 14px; }
.cb-stats { display: flex; flex-wrap: wrap; gap: 10px 32px; margin: 0; }
.cb-stat { display: flex; flex-direction: column; gap: 2px; line-height: 1.3; }
.cb-label { font-size: 13px; font-weight: 500; color: var(--body-text-color-subdued); }
.cb-value { font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
.cb-value code { font-family: var(--font-mono); font-size: 13px; font-weight: 500; background: none; padding: 0; }
.cb-dim { color: var(--body-text-color-subdued); font-weight: 400; }
.cb-chip { font-size: 12px; font-weight: 500; line-height: 20px; padding: 0 8px; border-radius: 999px;
  border: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); white-space: nowrap; }
.cb-sim { color: #92400e; border-color: #f2c94c; background: #fff8e1; }
.dark .cb-sim { color: #fbbf24; border-color: #6b5413; background: #231c08; }
.cb-ok-chip { border-color: color-mix(in srgb, var(--cb-ok) 45%, transparent); color: var(--cb-ok); }

/* ---------------------------------------------------------------- toasts: bottom right, clear of the header */
.toast-wrap { top: auto !important; bottom: 104px !important; }

/* ---------------------------------------------------------------- tabs: ink text, 2px ink bar */
.tab-container[role="tablist"] { gap: 4px; border-bottom: 1px solid var(--border-color-primary); }
.tab-container[role="tablist"] button { font-size: 15px; font-weight: 500; color: var(--body-text-color-subdued);
  padding: 10px 12px; transition: color 150ms var(--cb-ease); }
.tab-container[role="tablist"] button:hover { color: var(--body-text-color); }
.tab-container[role="tablist"] button.selected { color: var(--body-text-color); }
.tab-container[role="tablist"] button.selected::after { background: var(--body-text-color) !important; height: 2px; }

/* ---------------------------------------------------------------- sidebar: one panel, no boxes inside */
.sidebar { background: var(--background-fill-primary) !important; border-right: 1px solid var(--border-color-primary);
  box-shadow: none !important; }
.sidebar .sidebar-content { padding: 20px 20px 32px; }
.sidebar .form { background: transparent !important; border: 0 !important; gap: 16px !important;
  box-shadow: none !important; overflow: visible !important; }
.sidebar .block { background: transparent !important; border-width: 0 !important; padding: 0 !important;
  box-shadow: none !important; }
.sidebar .gr-accordion { border-radius: 0 !important; }
.sidebar .label-wrap { padding: 12px 0 !important; border-top: 1px solid var(--border-color-primary); font-weight: 600;
  border-radius: 0 !important; }
.sidebar .label-wrap span:first-child { font-size: 15px; font-weight: 600; }
/* nested accordion (Local API > Advanced): quieter, no divider of its own */
.sidebar .cb-nested .label-wrap { border-top: 0; padding: 4px 0 !important; }
.sidebar .cb-nested .label-wrap span:first-child { font-size: 13px; font-weight: 500;
  color: var(--body-text-color-subdued); }

/* wordmark: the tray icon's tile, ring and dot, drawn in CSS */
.cb-brand { display: flex; align-items: center; gap: 10px; padding: 2px 0 6px; }
.cb-brand-name { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; color: var(--body-text-color); }
.cb-mark-logo { position: relative; width: 26px; height: 26px; border-radius: 6px; background: var(--color-accent);
  flex: none; }
.cb-mark-logo::before { content: ""; position: absolute; inset: 4px 6px 6px 4px; border: 2.5px solid #fff;
  border-right-color: transparent; border-radius: 50%; }
.cb-mark-logo::after { content: ""; position: absolute; width: 8px; height: 8px; right: 3px; bottom: 3px;
  border-radius: 50%; background: var(--cb-ok); box-shadow: 0 0 0 2px #fff; }
/* accordion chevron: points right when closed, up when open (Gradio rotates the icon 90deg when closed) */
.label-wrap .icon { font-size: 0 !important; width: 16px; height: 16px; display: inline-grid; place-items: center;
  color: var(--body-text-color-subdued); transition: transform 200ms var(--cb-ease); }
.label-wrap .icon::before { content: ""; width: 7px; height: 7px; border-right: 1.5px solid currentColor;
  border-bottom: 1.5px solid currentColor; transform: translateY(2px) rotate(-135deg); }
.label-wrap { font-size: 15px; }
.label-wrap span:first-child { font-weight: 600; }
.toggle-button { border-radius: 6px !important; }

/* ---------------------------------------------------------------- segmented radios: no circles */
.cb-seg .wrap { gap: 6px !important; }
.cb-seg input[type="radio"] { display: none; }
.cb-seg label { border-radius: 6px !important; }

/* ---------------------------------------------------------------- lists: chat history, setup steps */
.cb-list .wrap { flex-direction: column; flex-wrap: nowrap; gap: 2px !important; }
.cb-list input[type="radio"] { position: absolute; opacity: 0; pointer-events: none; }
.cb-list label { width: 100%; background: transparent !important; border-color: transparent !important;
  color: var(--body-text-color) !important; padding: 8px 10px !important; border-radius: 6px !important;
  cursor: pointer; transition: background-color 150ms var(--cb-ease); }
.cb-list label:hover { background: var(--background-fill-secondary) !important; }
.cb-list label.selected { background: var(--neutral-200) !important; }
.dark .cb-list label.selected { background: #222428 !important; }
.cb-list label span { white-space: pre-line; line-height: 1.4; font-weight: 400; font-size: 13px;
  color: var(--body-text-color-subdued); }
.cb-list label span::first-line { font-size: 14px; font-weight: 500; color: var(--body-text-color); }
.cb-threads { max-height: calc(100vh - 420px); min-height: 120px; overflow-y: auto; }
.cb-steps label span::first-line { font-size: 14px; }

/* ---------------------------------------------------------------- chat */
.cb-chat .message-row .message { line-height: 1.6; }
.cb-chat .message-row.user-row .message { background: var(--neutral-200) !important; border: 0 !important; }
.dark .cb-chat .message-row.user-row .message { background: #222428 !important; }
.cb-chat .message-row.bot-row .message { background: transparent !important; border: 0 !important; }
.cb-status { min-height: 1.3em; color: var(--body-text-color-subdued); font-size: 13px; }
.cb-status p { margin: 0; }

/* ---------------------------------------------------------------- guide cards */
.cb-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 12px; }
.cb-card { border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 16px;
  background: var(--background-fill-primary); display: flex; flex-direction: column; gap: 4px; font-size: 14px; }
.cb-card-title { font-weight: 600; font-size: 17px; letter-spacing: -0.01em; display: flex; gap: 8px; align-items: center; }
.cb-card-sub { color: var(--body-text-color-subdued); font-size: 13px; margin-bottom: 6px; }
/* strength: five bars, the filled ones in the accent */
.cb-grade { display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 500; margin-bottom: 6px;
  color: var(--body-text-color-subdued); }
.cb-meter { display: inline-flex; gap: 3px; align-items: flex-end; }
.cb-meter i { width: 5px; height: 12px; border-radius: 1.5px; background: var(--border-color-primary); }
.cb-meter i.on { background: var(--color-accent); }
.cb-card-facts { display: grid; grid-template-columns: auto 1fr; gap: 2px 12px; margin: 0; }
.cb-card-facts dt { color: var(--body-text-color-subdued); }
.cb-card-facts dd { margin: 0; font-weight: 600; font-variant-numeric: tabular-nums; }
.cb-note { font-size: 13px; color: var(--body-text-color-subdued); margin-top: 8px; line-height: 1.45; }

/* tables read in the text face; tags and numbers stay aligned */
.cb-table table, .cb-table th, .cb-table td, .cb-table th *, .cb-table td * { font-family: var(--font) !important; }
.cb-table th, .cb-table th * { font-size: 13px !important; font-weight: 500 !important;
  color: var(--body-text-color-subdued) !important; }
/* cells: <td> in short tables, .body-cell divs once Gradio virtualises a long one */
.cb-table td, .cb-table td *, .cb-table .body-cell, .cb-table .body-cell * { font-family: var(--font) !important;
  font-size: 14px !important; font-variant-numeric: tabular-nums; }
.cb-tags td:nth-child(2), .cb-tags td:nth-child(2) *, .cb-tags .body-cell:nth-child(2),
.cb-tags .body-cell:nth-child(2) * { font-family: var(--font-mono) !important; font-size: 13px !important; }
.cb-table tbody tr { cursor: pointer; }

/* ---------------------------------------------------------------- setup */
.cb-checks { list-style: none; padding: 0; margin: 4px 0 0; display: grid; gap: 6px; }
.cb-checks li { display: flex; align-items: baseline; gap: 10px; font-size: 15px; }
.cb-mark { flex: none; width: 18px; height: 18px; border-radius: 50%; display: inline-grid; place-items: center;
  font-size: 11px; font-weight: 700; transform: translateY(3px); }
.cb-mark.yes { background: var(--cb-ok); color: #fff; }
.cb-mark.no { border: 1.5px solid var(--border-color-accent-subdued); }
.dark .cb-mark.yes { color: #0b0c0e; }
.cb-callout { padding: 10px 14px; border-radius: 6px; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary); font-size: 14px; margin-bottom: 12px; }
.cb-step code { white-space: pre-wrap; word-break: break-all; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition-property: color, background-color, border-color, opacity !important;
    animation: none !important; }
  button { transform: none !important; }
}
"""
