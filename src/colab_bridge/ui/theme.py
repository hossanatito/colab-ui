"""Look and feel: warm stone ground, soft floating panels, one copper accent, Figtree type.

Panels sit on the ground with a soft shadow and a light rim instead of hard borders. Copper marks only the
main action, focus, links, checks and progress. Dark mode follows the system setting (Gradio adds ``.dark``).
Fonts are bundled in ``static/fonts`` (SIL OFL) so the dashboard makes no outside requests.
"""

from __future__ import annotations

import gradio as gr

from .server import STATIC_URL  # shared with the starting page

# --- tokens (light / dark) ---------------------------------------------------------------
INK, INK_D = "#1d1a17", "#f2ede7"
MUTED, MUTED_D = "#6e665e", "#a59c93"
GROUND, GROUND_D = "#ebe6df", "#12100f"
PANEL, PANEL_D = "#fdfcfa", "#1c1a18"
SURFACE, SURFACE_D = "#ebe5de", "#2a2724"
SUBTLE, SUBTLE_D = "#f5f2ee", "#232020"  # input fills, hover fills, zebra rows
LINE, LINE_D = "#ebe5de", "#2b2825"  # quiet dividers only; panels have no outline
LINE_STRONG, LINE_STRONG_D = "#d6cec5", "#3a3632"
ACCENT, ACCENT_D = "#b65a2c", "#e3925f"  # copper; white text on it passes 4.5:1
ACCENT_HOVER, ACCENT_HOVER_D = "#9f4c23", "#eba272"
ACCENT_SOFT, ACCENT_SOFT_D = "#f6e7dd", "#3a2519"
EASE = "cubic-bezier(.2,.8,.2,1)"

FONT = ["Figtree", "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"]
FONT_MONO = ["JetBrains Mono", "Cascadia Mono", "Consolas", "ui-monospace", "monospace"]

stone = gr.themes.Color(name="stone", c50="#f8f6f3", c100="#f2eee9", c200="#e6e0d8", c300="#d6cec5",
                        c400="#aea59b", c500="#877e75", c600="#6e665e", c700="#4c4640", c800="#2e2a26",
                        c900="#1d1a17", c950="#12100f")
copper = gr.themes.Color(name="copper", c50="#fbf3ee", c100="#f6e7dd", c200="#eccbb5", c300="#e3a983",
                         c400="#d78655", c500="#c86b3a", c600="#b65a2c", c700="#9f4c23", c800="#7f3d1e",
                         c900="#5f2e18", c950="#3a1b0d")


def make_theme() -> gr.themes.Base:
    theme = gr.themes.Base(primary_hue=copper, secondary_hue=stone, neutral_hue=stone,
                           radius_size=gr.themes.Size(xxs="4px", xs="6px", sm="8px", md="10px", lg="12px",
                                                      xl="16px", xxl="20px"),
                           text_size=gr.themes.Size(xxs="11px", xs="12px", sm="13px", md="14px", lg="15px",
                                                    xl="18px", xxl="22px"),
                           font=FONT, font_mono=FONT_MONO)
    return theme.set(
        body_background_fill=GROUND, body_background_fill_dark=GROUND_D,
        body_text_color=INK, body_text_color_dark=INK_D,
        body_text_color_subdued=MUTED, body_text_color_subdued_dark=MUTED_D,
        body_text_size="14px",
        background_fill_primary=PANEL, background_fill_primary_dark=PANEL_D,
        background_fill_secondary=SUBTLE, background_fill_secondary_dark=SUBTLE_D,
        border_color_primary=LINE, border_color_primary_dark=LINE_D,
        border_color_accent=ACCENT, border_color_accent_dark=ACCENT_D,
        border_color_accent_subdued=LINE_STRONG, border_color_accent_subdued_dark=LINE_STRONG_D,
        color_accent=ACCENT,
        color_accent_soft=ACCENT_SOFT, color_accent_soft_dark=ACCENT_SOFT_D,
        link_text_color=ACCENT, link_text_color_dark=ACCENT_D,
        link_text_color_hover=ACCENT_HOVER, link_text_color_hover_dark=ACCENT_HOVER_D,
        link_text_color_visited=ACCENT, link_text_color_visited_dark=ACCENT_D,
        link_text_color_active=ACCENT, link_text_color_active_dark=ACCENT_D,
        loader_color=ACCENT, loader_color_dark=ACCENT_D, slider_color=ACCENT, slider_color_dark=ACCENT_D,
        shadow_drop="0 1px 2px rgba(48,32,20,.05)", shadow_drop_lg="0 18px 40px -18px rgba(48,32,20,.28)",
        shadow_spread="3px", shadow_inset="none",
        layout_gap="12px",
        # blocks sit inside panels: no box of their own
        block_background_fill="transparent", block_background_fill_dark="transparent",
        block_border_color="transparent", block_border_color_dark="transparent", block_border_width="0px",
        block_shadow="none", block_shadow_dark="none", block_radius="12px", block_padding="0px",
        panel_background_fill="transparent", panel_background_fill_dark="transparent",
        panel_border_color="transparent", panel_border_color_dark="transparent", panel_border_width="0px",
        # labels: plain 13px/500 sentence case, no pills
        block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
        block_title_border_width="0px", block_title_padding="0", block_title_radius="0",
        block_title_text_color=INK, block_title_text_color_dark=INK_D,
        block_title_text_size="13px", block_title_text_weight="500",
        block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
        block_label_border_width="0px", block_label_shadow="none", block_label_padding="0 0 6px",
        block_label_text_color=MUTED, block_label_text_color_dark=MUTED_D,
        block_label_text_size="13px", block_label_text_weight="500",
        block_info_text_color=MUTED, block_info_text_color_dark=MUTED_D, block_info_text_size="12px",
        accordion_text_color=INK, accordion_text_color_dark=INK_D,
        # inputs: a soft fill, no outline until focus
        input_background_fill=SUBTLE, input_background_fill_dark=SUBTLE_D,
        input_background_fill_focus=PANEL, input_background_fill_focus_dark=PANEL_D,
        input_background_fill_hover="#f1ede8", input_background_fill_hover_dark="#282523",
        input_border_color="transparent", input_border_color_dark="transparent",
        input_border_color_hover="transparent", input_border_color_hover_dark="transparent",
        input_border_color_focus=ACCENT, input_border_color_focus_dark=ACCENT_D,
        input_border_width="1px", input_radius="10px", input_padding="9px 12px", input_text_size="14px",
        input_shadow="none", input_shadow_dark="none",
        input_shadow_focus="0 0 0 3px rgba(182,90,44,.14)", input_shadow_focus_dark="0 0 0 3px rgba(227,146,95,.2)",
        input_placeholder_color="#9a9189", input_placeholder_color_dark="#6f6861",
        # buttons: one filled copper primary, one quiet secondary; stop = secondary with a red label
        button_border_width="0px", button_transform_hover="translateY(-1px)",
        button_transform_active="translateY(1px) scale(.985)",
        button_transition=(f"background-color 160ms {EASE}, box-shadow 160ms {EASE}, color 160ms {EASE}, "
                           f"transform 160ms {EASE}"),
        button_large_padding="10px 18px", button_large_radius="10px", button_large_text_size="14px",
        button_large_text_weight="600",
        button_medium_padding="9px 16px", button_medium_radius="10px", button_medium_text_size="14px",
        button_medium_text_weight="600",
        button_small_padding="6px 12px", button_small_radius="8px", button_small_text_size="13px",
        button_small_text_weight="500",
        button_primary_background_fill=ACCENT, button_primary_background_fill_dark=ACCENT_D,
        button_primary_background_fill_hover=ACCENT_HOVER, button_primary_background_fill_hover_dark=ACCENT_HOVER_D,
        button_primary_border_color="transparent", button_primary_border_color_dark="transparent",
        button_primary_border_color_hover="transparent", button_primary_border_color_hover_dark="transparent",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#1d1a17",
        button_primary_text_color_hover="#ffffff", button_primary_text_color_hover_dark="#1d1a17",
        button_primary_shadow="0 1px 2px rgba(120,52,20,.25), 0 6px 16px -8px rgba(182,90,44,.6)",
        button_primary_shadow_hover="0 2px 4px rgba(120,52,20,.25), 0 10px 22px -10px rgba(182,90,44,.7)",
        button_primary_shadow_active="0 1px 2px rgba(120,52,20,.25)",
        button_primary_shadow_dark="none", button_primary_shadow_hover_dark="none",
        button_primary_shadow_active_dark="none",
        button_secondary_background_fill=SUBTLE, button_secondary_background_fill_dark=SUBTLE_D,
        button_secondary_background_fill_hover=SURFACE, button_secondary_background_fill_hover_dark=SURFACE_D,
        button_secondary_border_color="transparent", button_secondary_border_color_dark="transparent",
        button_secondary_border_color_hover="transparent", button_secondary_border_color_hover_dark="transparent",
        button_secondary_text_color=INK, button_secondary_text_color_dark=INK_D,
        button_secondary_text_color_hover=INK, button_secondary_text_color_hover_dark=INK_D,
        button_secondary_shadow="none", button_secondary_shadow_hover="none", button_secondary_shadow_active="none",
        button_cancel_background_fill="#fbeeea", button_cancel_background_fill_dark="#2c1a17",
        button_cancel_background_fill_hover="#f7e0d9", button_cancel_background_fill_hover_dark="#3a211c",
        button_cancel_border_color="transparent", button_cancel_border_color_dark="transparent",
        button_cancel_border_color_hover="transparent", button_cancel_border_color_hover_dark="transparent",
        button_cancel_text_color="#a3291b", button_cancel_text_color_dark="#ff9a8a",
        button_cancel_text_color_hover="#a3291b", button_cancel_text_color_hover_dark="#ff9a8a",
        button_cancel_shadow="none", button_cancel_shadow_hover="none", button_cancel_shadow_active="none",
        # checks and radios: checks in the accent, segmented radios select in ink
        checkbox_background_color=PANEL, checkbox_background_color_dark=SUBTLE_D,
        checkbox_background_color_hover=PANEL, checkbox_background_color_hover_dark=SUBTLE_D,
        checkbox_background_color_focus=PANEL, checkbox_background_color_focus_dark=SUBTLE_D,
        checkbox_background_color_selected=ACCENT, checkbox_background_color_selected_dark=ACCENT_D,
        checkbox_border_color=LINE_STRONG, checkbox_border_color_dark=LINE_STRONG_D,
        checkbox_border_color_hover=MUTED, checkbox_border_color_hover_dark=MUTED_D,
        checkbox_border_color_focus=ACCENT, checkbox_border_color_focus_dark=ACCENT_D,
        checkbox_border_color_selected=ACCENT, checkbox_border_color_selected_dark=ACCENT_D,
        checkbox_border_radius="5px", checkbox_border_width="1px", checkbox_shadow="none",
        checkbox_label_background_fill=SUBTLE, checkbox_label_background_fill_dark=SUBTLE_D,
        checkbox_label_background_fill_hover=SURFACE, checkbox_label_background_fill_hover_dark=SURFACE_D,
        checkbox_label_background_fill_selected=INK, checkbox_label_background_fill_selected_dark=INK_D,
        checkbox_label_border_color="transparent", checkbox_label_border_color_dark="transparent",
        checkbox_label_border_color_hover="transparent", checkbox_label_border_color_hover_dark="transparent",
        checkbox_label_border_color_selected=INK, checkbox_label_border_color_selected_dark=INK_D,
        checkbox_label_border_width="0px", checkbox_label_gap="8px", checkbox_label_padding="7px 12px",
        checkbox_label_shadow="none", checkbox_label_shadow_hover="none", checkbox_label_shadow_active="none",
        checkbox_label_text_color=INK, checkbox_label_text_color_dark=INK_D,
        checkbox_label_text_color_selected="#fdfcfa", checkbox_label_text_color_selected_dark=INK,
        checkbox_label_text_size="13px", checkbox_label_text_weight="500",
        # tables and code
        table_border_color=LINE, table_border_color_dark=LINE_D,
        table_even_background_fill=PANEL, table_even_background_fill_dark=PANEL_D,
        table_odd_background_fill="#f9f7f4", table_odd_background_fill_dark="#201e1c",
        table_row_focus=ACCENT_SOFT, table_row_focus_dark=ACCENT_SOFT_D,
        table_text_color=INK, table_text_color_dark=INK_D, table_radius="12px",
        code_background_fill=SUBTLE, code_background_fill_dark="#161413",
        chatbot_text_size="15px", prose_text_size="14px", prose_header_text_weight="600",
        section_header_text_weight="600",
        error_background_fill="#fbeeea", error_background_fill_dark="#2c1a17",
        error_border_color="#f0cfc6", error_border_color_dark="#5a2a22",
        error_text_color="#a3291b", error_text_color_dark="#ff9a8a",
        error_icon_color="#a3291b", error_icon_color_dark="#ff9a8a",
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


# The app's own "are you sure?" dialog, in place of the browser's confirm(): it matches the app, light or dark,
# and says what will happen. ``cbAsk({title, text, ok, cancel, danger})`` resolves to true or false; Gradio
# waits for it in an event's ``js``. Text goes in with textContent, never as HTML. Escape, the Cancel button
# and a click outside cancel; Tab stays inside; focus starts on Cancel so Enter never deletes by accident,
# and goes back where it was afterwards.
ASK_SCRIPT = """<script>
window.cbAsk = (o) => new Promise((resolve) => {
  o = o || {};
  const back = document.activeElement;
  const root = document.createElement('div');
  root.className = 'cb-dialog-backdrop';
  root.innerHTML = '<div class="cb-dialog" role="alertdialog" aria-modal="true" aria-labelledby="cb-dialog-title"'
    + ' aria-describedby="cb-dialog-text"><h2 id="cb-dialog-title"></h2><p id="cb-dialog-text"></p>'
    + '<div class="cb-dialog-actions"><button type="button" data-a="no"></button>'
    + '<button type="button" data-a="yes"></button></div></div>';
  root.querySelector('h2').textContent = o.title || 'Are you sure?';
  const text = root.querySelector('p');
  if (o.text) text.textContent = o.text; else text.remove();
  const no = root.querySelector('[data-a=no]'), yes = root.querySelector('[data-a=yes]');
  no.textContent = o.cancel || 'Cancel';
  yes.textContent = o.ok || 'OK';
  if (o.danger !== false) yes.classList.add('danger');
  let open = true;
  const close = (answer) => {
    if (!open) return;
    open = false;
    document.removeEventListener('keydown', keys, true);
    root.classList.remove('open');
    setTimeout(() => root.remove(), 160);
    if (back && back.focus) back.focus();
    resolve(answer);
  };
  const keys = (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(false); }
    else if (e.key === 'Tab') {
      e.preventDefault();
      (document.activeElement === no ? yes : no).focus();
    }
  };
  no.addEventListener('click', () => close(false));
  yes.addEventListener('click', () => close(true));
  root.addEventListener('mousedown', (e) => { if (e.target === root) close(false); });
  document.addEventListener('keydown', keys, true);
  document.body.appendChild(root);
  requestAnimationFrame(() => root.classList.add('open'));
  no.focus();
});
</script>"""

# Focus rings for keyboard users only: Tab marks the page (cb-kbd) until the next click or touch. Browsers
# treat every focused text input as :focus-visible, mouse or not, so that can't tell them apart.
# Dropdowns are read-only, but Gradio still filters the open list by the box's text on any other key, so
# a stray letter cut the list down to the chosen entry. Only the keys that move through the list get there.
KBD_SCRIPT = """<script>
(() => {
  const html = document.documentElement;
  const listKeys = new Set(['ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown', 'Enter', 'Escape', 'Tab']);
  const selectGpuCard = (card) => {
    const key = card.dataset.gpuKey;
    if (!key) return;
    document.querySelectorAll('.cb-card[data-gpu-key]').forEach((el) => {
      const on = el.dataset.gpuKey === key;
      el.classList.toggle('cb-card-selected', on);
      el.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    const radio = document.querySelector(`#cb-guide-gpu input[type="radio"][value="${CSS.escape(key)}"]`);
    if (radio && !radio.checked) radio.click();
    else if (!radio) {
      for (const lbl of document.querySelectorAll('#cb-guide-gpu label')) {
        if ((lbl.textContent || '').trim().startsWith(key)) { lbl.click(); break; }
      }
    }
  };
  document.addEventListener('click', (e) => {
    const starter = e.target.closest?.('.cb-starter[data-prompt]');
    if (starter) {
      const ta = document.querySelector('#cb-msg textarea');
      if (ta) {
        const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set;
        if (setter) setter.call(ta, starter.dataset.prompt || '');
        else ta.value = starter.dataset.prompt || '';
        ta.dispatchEvent(new Event('input', { bubbles: true }));
        ta.focus();
        ta.setSelectionRange(ta.value.length, ta.value.length);
      }
      return;
    }
    const card = e.target.closest?.('.cb-card[data-gpu-key]');
    if (card) selectGpuCard(card);
  });
  document.addEventListener('change', (e) => {
    if (e.target?.closest?.('#cb-guide-gpu') && e.target.matches?.('input[type="radio"]')) {
      const val = e.target.value;
      document.querySelectorAll('.cb-card[data-gpu-key]').forEach((el) => {
        const on = el.dataset.gpuKey === val || (e.target.closest('label')?.textContent || '').trim().startsWith(el.dataset.gpuKey);
        el.classList.toggle('cb-card-selected', on);
        el.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
    }
  });
  document.addEventListener('input', (e) => {
    if (e.target?.closest?.('#cb-search')) {
      document.querySelector('.cb-chats')?.classList.toggle('cb-searching', Boolean((e.target.value || '').trim()));
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Tab') html.classList.add('cb-kbd');
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 'k') {
      const search = document.querySelector('#cb-search input, #cb-search textarea');
      if (search && search.offsetParent !== null) {
        e.preventDefault();
        search.focus();
        search.select?.();
        return;
      }
    }
    if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey && e.key.toLowerCase() === 'n') {
      const btn = document.querySelector('#cb-new-chat');
      if (btn) { e.preventDefault(); btn.click(); return; }
    }
    const card = e.target?.closest?.('.cb-card[data-gpu-key]');
    if (card && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      selectGpuCard(card);
      return;
    }
    const t = e.target;
    if (t instanceof HTMLInputElement && t.readOnly && t.getAttribute('role') === 'combobox'
        && !listKeys.has(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.stopPropagation();
      if (e.key !== ' ') e.preventDefault();
    }
  }, true);
  document.addEventListener('pointerdown', () => html.classList.remove('cb-kbd'), true);
})();
</script>"""

HEAD = (f'<link rel="preload" href="{STATIC_URL}/fonts/figtree-latin.woff2" as="font" type="font/woff2" '
        'crossorigin>' + ASK_SCRIPT + KBD_SCRIPT)


def ask_js(args: str, title: str, text: str, ok: str, *, extra: str = "") -> str:
    """An event's ``js``: pass ``args`` through, with the dialog's answer last.

    ``args`` names the event's inputs ("tid, q, ok"); the last one receives the answer. ``title``,
    ``text`` and ``ok`` are JavaScript expressions (string literals, or built from the inputs), and
    ``extra`` is a statement run first (to work out a count, say).
    """
    names = [a.strip() for a in args.split(",")]
    keep = ", ".join(names[:-1])
    return (f"async ({args}) => {{ {extra} return [{keep + ', ' if keep else ''}"
            f"await window.cbAsk({{title: {title}, text: {text}, ok: {ok}}})]; }}")



def _mask(svg_body: str) -> str:
    """A 24px line icon as a CSS mask URL (drawn in currentColor by the element's background)."""
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
           f"stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'>{svg_body}</svg>")
    return 'url("data:image/svg+xml;utf8,' + svg.replace("#", "%23").replace('"', "'") + '")'


ICONS = {
    "chat": _mask("<path d='M20 12.5a7.5 7.5 0 0 1-10.9 6.7L4 20.5l1.3-4.6A7.5 7.5 0 1 1 20 12.5Z'/>"),
    "guide": _mask("<rect x='6' y='6' width='12' height='12' rx='2.5'/><rect x='9.5' y='9.5' width='5' height='5' "
                   "rx='1'/><path d='M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3'/>"),
    "logs": _mask("<path d='m5 8 4 4-4 4M12 17h7'/><rect x='2.5' y='3.5' width='19' height='17' rx='3'/>"),
    "health": _mask("<path d='M3 12h4l2.5-6 5 12 2.5-6H21'/>"),
    "setup": _mask("<path d='M4 7h9M17 7h3M4 17h3M11 17h9'/><circle cx='15' cy='7' r='2'/><circle cx='9' cy='17' "
                   "r='2'/>"),
    "plus": _mask("<path d='M12 5v14M5 12h14'/>"),
    "search": _mask("<circle cx='11' cy='11' r='6.5'/><path d='m20 20-4.2-4.2'/>"),
}

NAV_ICON_CSS = "".join(
    f'#cb-nav label:nth-child({i}) span::before {{ -webkit-mask-image: {ICONS[k]}; mask-image: {ICONS[k]}; }}\n'
    for i, k in enumerate(("chat", "guide", "logs", "health", "setup"), start=1))

CSS = _font_faces() + NAV_ICON_CSS + f"""
#cb-new-chat::before {{ -webkit-mask-image: {ICONS["plus"]}; mask-image: {ICONS["plus"]}; }}
#cb-search {{ --cb-search-icon: {ICONS["search"]}; }}
""" + """
:root { --cb-ease: cubic-bezier(.2,.8,.2,1); --cb-ok: #23885a; --cb-busy: #b7791f; --cb-bad: #b3261e;
  --cb-glass: rgba(253,252,250,.74); --cb-glass-strong: rgba(253,252,250,.9);
  --cb-rim: rgba(255,255,255,.75);
  --cb-shadow: 0 1px 1px rgba(48,32,20,.03), 0 2px 6px -2px rgba(48,32,20,.06), 0 18px 36px -22px rgba(48,32,20,.22);
  --cb-radius: 18px; --cb-ink-panel: #1f1c19; --cb-ink-panel-text: #f2ede7; }
.dark { --cb-ok: #5fd39a; --cb-busy: #f0b552; --cb-bad: #ff8a7a; --color-accent: #e3925f;
  --cb-glass: rgba(30,27,25,.72); --cb-glass-strong: rgba(30,27,25,.92); --cb-rim: rgba(255,255,255,.05);
  --cb-shadow: 0 1px 1px rgba(0,0,0,.2), 0 18px 40px -22px rgba(0,0,0,.6); --cb-ink-panel: #2a2623; }

/* ---------------------------------------------------------------- ground: warm stone with soft light */
html { background: #e7e1d9; }
html:has(body.dark), html:has(.dark) { background: #12100f; }
body, gradio-app { background:
  radial-gradient(1100px 620px at 88% -8%, rgba(255,250,244,.95), transparent 62%),
  radial-gradient(900px 640px at -6% 108%, rgba(214,201,187,.65), transparent 60%),
  linear-gradient(160deg, #efeae4 0%, #e7e1d9 55%, #e4ddd4 100%) fixed !important; }
.dark body, body.dark, .dark gradio-app { background:
  radial-gradient(1000px 600px at 88% -8%, rgba(70,52,38,.35), transparent 62%),
  linear-gradient(160deg, #161412 0%, #12100f 100%) fixed !important; }
.gradio-container { font-feature-settings: "ss01" 0; -webkit-font-smoothing: antialiased; letter-spacing: -0.003em;
  background: transparent !important; padding: 16px !important; max-width: none !important;
  overflow: visible !important; overflow-x: clip !important; }  /* hidden would break the rail's sticky */
.gradio-container > .main, .gradio-container .wrap.contain { padding: 0 !important; }
footer { display: none !important; }
.toast-wrap { top: auto !important; bottom: 24px !important; }

/* focus: a 2px ring in the action colour, never animated */
button:focus-visible, a:focus-visible, [role="tab"]:focus-visible, label:focus-within:has(input:focus-visible) {
  outline: 2px solid var(--color-accent); outline-offset: 2px; transition: none; }

/* ---------------------------------------------------------------- panels: soft glass, no hard borders */
.cb-panel { background: var(--cb-glass) !important; border-radius: var(--cb-radius) !important;
  box-shadow: var(--cb-shadow), inset 0 0 0 1px var(--cb-rim) !important; border: 0 !important;
  -webkit-backdrop-filter: blur(18px) saturate(1.15); backdrop-filter: blur(18px) saturate(1.15);
  padding: 14px !important; gap: 12px !important; }
.cb-panel .block, .cb-panel .form { background: transparent !important; border: 0 !important; box-shadow: none !important; }
.cb-panel .form { gap: 12px !important; overflow: visible !important; }
.cb-panel-title { font-size: 13px; font-weight: 600; color: var(--body-text-color); letter-spacing: 0;
  display: flex; align-items: center; justify-content: space-between; padding: 2px 2px 0; }
.cb-panel-title small { font-weight: 500; color: var(--body-text-color-subdued); font-size: 12px; }
.cb-h { font-size: 15px; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 2px; }
.cb-sub { font-size: 13px; color: var(--body-text-color-subdued); margin: 0; line-height: 1.5; }
.cb-row-head { align-items: center !important; justify-content: space-between; gap: 12px !important; }
.cb-row-head > .block:first-child { flex: 1 1 auto !important; }
.gap, .form { gap: 12px; }

/* subtle warm scrollbars */
.cb-threads, .cb-chat .bubble-wrap, .options .option-list { scrollbar-width: thin;
  scrollbar-color: rgba(120,100,80,.26) transparent; }
.dark .cb-threads, .dark .cb-chat .bubble-wrap, .dark .options .option-list {
  scrollbar-color: rgba(255,255,255,.16) transparent; }
.cb-threads::-webkit-scrollbar, .cb-chat .bubble-wrap::-webkit-scrollbar,
.options .option-list::-webkit-scrollbar { width: 6px; height: 6px; }
.cb-threads::-webkit-scrollbar-track, .cb-chat .bubble-wrap::-webkit-scrollbar-track,
.options .option-list::-webkit-scrollbar-track { background: transparent; }
.cb-threads::-webkit-scrollbar-thumb, .cb-chat .bubble-wrap::-webkit-scrollbar-thumb,
.options .option-list::-webkit-scrollbar-thumb { background: rgba(120,100,80,.24); border-radius: 999px; }
.cb-threads::-webkit-scrollbar-thumb:hover, .cb-chat .bubble-wrap::-webkit-scrollbar-thumb:hover,
.options .option-list::-webkit-scrollbar-thumb:hover { background: rgba(120,100,80,.4); }
.dark .cb-threads::-webkit-scrollbar-thumb, .dark .cb-chat .bubble-wrap::-webkit-scrollbar-thumb,
.dark .options .option-list::-webkit-scrollbar-thumb { background: rgba(255,255,255,.14); }
.dark .cb-threads::-webkit-scrollbar-thumb:hover, .dark .cb-chat .bubble-wrap::-webkit-scrollbar-thumb:hover,
.dark .options .option-list::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,.26); }

/* ---------------------------------------------------------------- shell: rail | workspace */
#cb-shell { gap: 16px !important; align-items: flex-start; flex-wrap: nowrap; }
#cb-rail { position: sticky; top: 16px; height: calc(100vh - 32px); min-height: 560px; gap: 12px !important;
  flex: 0 0 240px !important; max-width: 240px; }
#cb-rail > *, #cb-side > * { flex: 0 0 auto !important; }
#cb-rail > .cb-gpu { margin-top: auto; }
#cb-side > .cb-chats { flex: 1 1 auto !important; min-height: 0; }
/* the rail's GPU button is the second action of the screen: ink, so New chat stays the one copper button */
.cb-ink { background: #1f1c19 !important; color: #f6f1eb !important;
  box-shadow: 0 1px 2px rgba(20,12,6,.3), 0 8px 18px -10px rgba(20,12,6,.6) !important; }
.cb-ink:hover { background: #332e2a !important; }
.dark .cb-ink { background: #f2ede7 !important; color: #1d1a17 !important; box-shadow: none !important; }
.dark .cb-ink:hover { background: #ffffff !important; }
#cb-main { min-width: 0 !important; gap: 14px !important; }

/* brand */
.cb-brand { display: flex; align-items: center; gap: 10px; padding: 2px 2px 4px; }
.cb-brand svg { width: 30px; height: 30px; flex: none; border-radius: 8px;
  box-shadow: 0 4px 10px -4px rgba(40,24,12,.5); }
.cb-brand-name { font-size: 16px; font-weight: 700; letter-spacing: -0.02em; color: var(--body-text-color); }
.cb-brand-tag { font-size: 12px; color: var(--body-text-color-subdued); font-weight: 500; margin-left: auto; }
#cb-new-chat { display: inline-flex; align-items: center; justify-content: center; gap: 8px; }
#cb-new-chat::before { content: ""; width: 16px; height: 16px; background: currentColor;
  -webkit-mask-size: contain; mask-size: contain; -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; }

/* nav: a radio list styled as menu items with line icons */
#cb-nav .wrap { flex-direction: column; flex-wrap: nowrap; gap: 2px !important; }
#cb-nav input[type="radio"] { position: absolute; opacity: 0; pointer-events: none; }
#cb-nav label { width: 100%; background: transparent !important; border: 0 !important; box-shadow: none !important;
  padding: 9px 10px !important; border-radius: 10px !important; cursor: pointer; margin: 0 !important;
  color: var(--body-text-color-subdued) !important; transition: background-color 160ms var(--cb-ease), color 160ms var(--cb-ease); }
#cb-nav label span { display: inline-flex; align-items: center; gap: 10px; font-size: 14px; font-weight: 500;
  color: inherit !important; margin: 0 !important; }
#cb-nav label span::before { content: ""; width: 18px; height: 18px; background: currentColor; flex: none;
  -webkit-mask-size: contain; mask-size: contain; -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; }
#cb-nav label:hover { background: rgba(120,100,80,.08) !important; color: var(--body-text-color) !important; }
#cb-nav label.selected { background: var(--cb-glass-strong) !important; color: var(--body-text-color) !important;
  box-shadow: 0 1px 2px rgba(48,32,20,.08), 0 0 0 1px rgba(48,32,20,.04) !important; }
.dark #cb-nav label:hover { background: rgba(255,255,255,.05) !important; }
.dark #cb-nav label.selected { background: rgba(255,255,255,.08) !important; box-shadow: none !important; }

/* GPU card at the foot of the rail */
.cb-gpu .cb-gpu-head { display: flex; flex-direction: column; gap: 2px; padding: 2px 2px 0; }
.cb-gpu .cb-gpu-head b { font-size: 14px; font-weight: 600; }
.cb-gpu .cb-gpu-head span { font-size: 12px; color: var(--body-text-color-subdued); line-height: 1.45; }

/* tabs are driven by the rail: Gradio's own tab bar is hidden */
#cb-tabs > .tab-wrapper, #cb-tabs > div > .tab-container, #cb-tabs [role="tablist"] { display: none !important; }
#cb-tabs { padding: 0 !important; border: 0 !important; background: transparent !important; }
#cb-tabs .tabitem { padding: 0 !important; border: 0 !important; background: transparent !important; }

/* ---------------------------------------------------------------- top bar: GPU state and figures */
.cb-topbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 32px; padding: 12px 18px;
  background: var(--cb-glass); border-radius: var(--cb-radius); box-shadow: var(--cb-shadow), inset 0 0 0 1px var(--cb-rim);
  -webkit-backdrop-filter: blur(18px) saturate(1.15); backdrop-filter: blur(18px) saturate(1.15); min-height: 60px; }
.cb-state { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; min-width: 220px; margin-right: auto; }
.cb-state-label { font-size: 16px; font-weight: 600; letter-spacing: -0.015em; }
.cb-dot { position: relative; width: 9px; height: 9px; border-radius: 50%; background: #a39a91; flex: none; }
.cb-ok .cb-dot { background: var(--cb-ok); box-shadow: 0 0 0 4px color-mix(in srgb, var(--cb-ok) 16%, transparent); }
.cb-bad .cb-dot { background: var(--cb-bad); }
.cb-busy .cb-dot { background: var(--cb-busy); }
.cb-busy .cb-dot::after { content: ""; position: absolute; inset: 0; border-radius: 50%; background: var(--cb-busy);
  animation: cb-ring 2.4s linear infinite; }
@keyframes cb-ring { 0% { transform: scale(1); opacity: .45; } 70%, 100% { transform: scale(2.6); opacity: 0; } }
.cb-detail { color: var(--body-text-color-subdued); font-size: 13px; }
.cb-stats { display: flex; flex-wrap: wrap; gap: 8px 28px; margin: 0; }
.cb-stat { display: flex; flex-direction: column; gap: 1px; line-height: 1.3; }
.cb-label { font-size: 12px; font-weight: 500; color: var(--body-text-color-subdued); }
.cb-value { font-size: 14px; font-weight: 600; font-variant-numeric: tabular-nums; display: flex;
  flex-direction: column; gap: 3px; }
.cb-vram-bar { display: block; width: 100%; min-width: 72px; height: 3px; border-radius: 99px;
  background: rgba(120,100,80,.16); overflow: hidden; }
.dark .cb-vram-bar { background: rgba(255,255,255,.1); }
.cb-vram-bar i { display: block; height: 100%; border-radius: inherit; background: var(--cb-ok);
  transition: width 360ms var(--cb-ease); }
.cb-vram-bar.warn i { background: var(--cb-busy); }
.cb-vram-bar.full i { background: var(--cb-bad); }
.cb-dim { color: var(--body-text-color-subdued); font-weight: 400; }
.cb-chip { font-size: 12px; font-weight: 500; line-height: 22px; padding: 0 9px; border-radius: 999px;
  background: rgba(120,100,80,.09); color: var(--body-text-color-subdued); white-space: nowrap; }
.dark .cb-chip { background: rgba(255,255,255,.06); }
.cb-sim { color: #8a4b0f; background: #fbe9cf; }
.dark .cb-sim { color: #f0b552; background: #3a2a12; }
.cb-ok-chip { color: var(--cb-ok); background: color-mix(in srgb, var(--cb-ok) 12%, transparent); }

/* ---------------------------------------------------------------- chat page */
#cb-chatrow { gap: 16px !important; align-items: stretch; flex-wrap: nowrap; }
#cb-convo { min-width: 0 !important; gap: 10px !important; }
#cb-side { flex: 0 0 280px !important; max-width: 280px; gap: 12px !important; }
.cb-chat, .cb-chat > .wrapper, .cb-chat .bubble-wrap { background: transparent !important; border: 0 !important;
  box-shadow: none !important; }
.cb-chat .message-wrap { padding: 4px 6px 12px !important; gap: 14px; }
.cb-chat .message-row { margin: 0 !important; }
.cb-chat .message-row .message { line-height: 1.62; border-radius: 16px !important; padding: 12px 16px !important; }
.cb-chat .message-row.user-row .message { background: var(--cb-glass-strong) !important; border: 0 !important;
  box-shadow: 0 1px 2px rgba(48,32,20,.06), 0 8px 20px -14px rgba(48,32,20,.3) !important; }
.cb-chat .message-row.bot-row .message { background: var(--cb-ink-panel) !important; border: 0 !important;
  box-shadow: 0 10px 28px -16px rgba(20,12,6,.55) !important;
  --body-text-color: var(--cb-ink-panel-text); --body-text-color-subdued: #b0a69c; --color-text-body: var(--cb-ink-panel-text);
  --link-text-color: #efa678; --link-text-color-hover: #f6be98; --link-text-color-visited: #efa678;
  --code-background-fill: #141210; --block-border-color: #35302c; --border-color-primary: #35302c;
  --table-border-color: #35302c; --table-even-background-fill: transparent; --table-odd-background-fill: rgba(255,255,255,.03);
  color: var(--cb-ink-panel-text) !important; }
.cb-chat .bot-row .message :is(p, li, h1, h2, h3, h4, td, th, span, strong, em) { color: inherit; }
/* only the outer bubble is a box: Gradio nests .message inside .message for grouped replies */
.cb-chat .message-row .message .message { background: transparent !important; box-shadow: none !important;
  padding: 0 !important; border-radius: 0 !important; }
.cb-chat .bot-row .message .message + .message { margin-top: 10px; }
.cb-chat .thought-group { background: rgba(255,255,255,.06) !important; border: 0 !important; border-radius: 10px !important;
  padding: 6px 12px !important; box-shadow: none !important; }
.cb-chat .thought-group .title { color: #b0a69c !important; font-size: 13px; }
.cb-chat .thought-group .title p { margin: 0; color: #b0a69c !important; font-weight: 500; }
.cb-chat .thought-group .icon-button { background: transparent !important; color: #b0a69c !important; }
.cb-chat .thought-group .prose, .cb-chat .thought-group .prose p { color: #c9bfb5 !important; font-size: 13.5px; }
.cb-chat .bot-row .message pre { background: #141210 !important; border-radius: 12px !important; border: 0 !important;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,.05); }
.cb-chat .bot-row .message code { color: #f2e3d6; }
.cb-chat .bot-row .message :not(pre) > code { background: rgba(255,255,255,.08); padding: 1px 5px; border-radius: 5px; }
.cb-chat .bot-row .message button { color: #b0a69c !important; }
.cb-chat .placeholder-content, .cb-chat .placeholder { background: transparent !important; }
.cb-empty { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 10px; max-width: 480px;
  margin: 0 auto; padding: 12px 8px; }
.cb-empty img { width: 44px; height: 44px; border-radius: 12px; box-shadow: 0 10px 24px -10px rgba(40,24,12,.55); }
.cb-empty h2 { font-size: 22px; font-weight: 600; letter-spacing: -0.02em; margin: 6px 0 0; }
.cb-empty p { margin: 0; color: var(--body-text-color-subdued); font-size: 14px; line-height: 1.55; max-width: 42ch; }
.cb-starters { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 8px; }
.cb-starter { font: inherit; font-size: 13px; font-weight: 500; padding: 7px 14px; border-radius: 999px;
  border: 0; cursor: pointer; background: var(--cb-glass-strong); color: var(--body-text-color);
  box-shadow: 0 1px 2px rgba(48,32,20,.06), inset 0 0 0 1px rgba(120,100,80,.14);
  transition: transform 160ms var(--cb-ease), background-color 160ms var(--cb-ease), box-shadow 160ms var(--cb-ease); }
.cb-starter:hover { transform: translateY(-1px); background: var(--background-fill-primary);
  box-shadow: 0 4px 12px -6px rgba(48,32,20,.2), inset 0 0 0 1px var(--color-accent); }
.dark .cb-starter { background: rgba(255,255,255,.06); box-shadow: inset 0 0 0 1px rgba(255,255,255,.1); }
.dark .cb-starter:hover { background: rgba(255,255,255,.11); box-shadow: inset 0 0 0 1px var(--color-accent); }
.cb-hints { display: flex; flex-wrap: wrap; justify-content: center; gap: 14px; margin-top: 8px;
  font-size: 12px; color: var(--body-text-color-subdued); opacity: .85; }
.cb-hints kbd { font-family: var(--font-mono); font-size: 11px; padding: 1px 5px; border-radius: 5px;
  background: rgba(120,100,80,.1); color: var(--body-text-color); }
.dark .cb-hints kbd { background: rgba(255,255,255,.08); }

/* composer: one glass card, model and thinking chips above the message box */
.cb-composer { padding: 10px 10px 8px !important; gap: 6px !important;
  transition: box-shadow 180ms var(--cb-ease); }
.cb-composer:focus-within { box-shadow: var(--cb-shadow), 0 0 0 1.5px color-mix(in srgb, var(--color-accent) 42%, transparent) !important; }
.cb-chips { gap: 6px !important; align-items: center; flex-wrap: wrap; }
.cb-chips > * { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
.cb-chip-select .wrap, .cb-chip-select .wrap-inner { min-height: 0 !important; }
.cb-chip-select .secondary-wrap { min-width: 0; overflow: hidden; }
.cb-chip-select input { font-size: 13px !important; font-weight: 500 !important; padding-right: 4px !important;
  text-overflow: ellipsis !important; overflow: hidden !important; white-space: nowrap !important; min-width: 0; }
.cb-chip-select .remove-button, .cb-chip-select .clear-button,
.cb-chip-select button[aria-label="Clear"] { display: none !important; }
.cb-chip-select .wrap { background: rgba(120,100,80,.08) !important; border-radius: 999px !important;
  padding: 0 10px 0 12px !important; height: 34px; box-shadow: none !important; border: 0 !important;
  transition: background-color 160ms var(--cb-ease); }
.cb-chip-select .wrap:hover { background: rgba(120,100,80,.14) !important; }
.dark .cb-chip-select .wrap { background: rgba(255,255,255,.06) !important; }
.dark .cb-chip-select .wrap:hover { background: rgba(255,255,255,.11) !important; }
#cb-model { width: 332px !important; }
#cb-think { width: 168px !important; }

/* Dropdowns are pickers, not text boxes. Every one is read-only (filterable=False), so: a pointer
   over the whole box, no caret, no text selection, and no box drawn round the text inside. */
.secondary-wrap, .secondary-wrap input, .secondary-wrap + .icon-wrap { cursor: pointer !important; }
.secondary-wrap input[readonly] { caret-color: transparent; user-select: none; -webkit-user-select: none; }
.secondary-wrap input, .secondary-wrap input:focus, .secondary-wrap input:focus-visible {
  outline: none !important; box-shadow: none !important; border: 0 !important; background: transparent !important;
  -webkit-appearance: none; appearance: none; }
/* A click opens the list, which is sign enough of which box is in use: no copper ring then. Someone
   moving with the keyboard (cb-kbd, set by KBD_SCRIPT) gets one, as everywhere else. */
html:not(.cb-kbd) .wrap:has(> .wrap-inner > .secondary-wrap):focus-within {
  border-color: transparent !important; box-shadow: none !important; }
.cb-kbd .wrap:has(> .wrap-inner > .secondary-wrap):focus-within {
  box-shadow: 0 0 0 2px var(--color-accent) !important; }
/* The option list is position: fixed, placed from the box's spot in the window. A blurred-glass panel
   (backdrop-filter) becomes the containing block of fixed children, so inside one the list opened far
   from its box and was cut to a row or two. Panels holding a dropdown go without the blur (their fill
   is nearly opaque anyway), and the list is capped and scrolls. */
.cb-panel:has(.secondary-wrap) { -webkit-backdrop-filter: none !important; backdrop-filter: none !important;
  background: var(--cb-glass-strong) !important; }
.options .option-list { max-height: 340px; overflow-y: auto !important; overscroll-behavior: contain;
  scrollbar-width: thin; }
/* Gradio outlines every output of a running event in the accent colour. A chat reply writes to the
   chat, the message box, the chat list and the context meter, so four copper frames flashed up while
   a model thought, half of them cut off by scrolling. The reply has its own signs (the Thinking
   spinner, the Stop button), so the frames go, everywhere. */
.wrap.generating { border-color: transparent !important; }
/* Clicking a pill, a step or a chat quickly mustn't select its text. */
label:has(> input[type="radio"]), label:has(> input[type="checkbox"]) { user-select: none; -webkit-user-select: none; }
.cb-composer textarea { background: transparent !important; box-shadow: none !important; border: 0 !important;
  font-size: 15px !important; padding: 8px 8px !important; }
.cb-composer .block, .cb-composer label { background: transparent !important; }
.cb-composer .submit-button, .cb-composer button.submit-button { background: var(--color-accent) !important;
  color: #fff !important; border-radius: 10px !important; width: 36px; height: 36px; }
.dark .cb-composer .submit-button { color: #1d1a17 !important; }
.cb-composer .stop-button { background: transparent !important; color: var(--body-text-color-subdued) !important;
  border-radius: 10px !important; width: 36px; height: 36px; }
.cb-composer .stop-button:hover { background: rgba(120,100,80,.1) !important; color: var(--body-text-color) !important; }
.cb-status { min-height: 1.2em; color: var(--body-text-color-subdued); font-size: 12.5px; padding: 0 6px; }
.cb-status p { margin: 0; }
.cb-status-compact { min-height: 0; }
.cb-status-compact:has(.prose:empty), .cb-status-compact:empty { display: none; }

/* right rail: chats, parameters, context */
#cb-search input, #cb-search textarea { padding-left: 34px !important; }
#cb-search { position: relative; }
#cb-search::before { content: ""; position: absolute; left: 11px; top: 50%; width: 15px; height: 15px; z-index: 2;
  transform: translateY(-50%); background: var(--body-text-color-subdued); pointer-events: none;
  -webkit-mask: var(--cb-search-icon) center / contain no-repeat; mask: var(--cb-search-icon) center / contain no-repeat; }
.cb-list .wrap { flex-direction: column; flex-wrap: nowrap; gap: 2px !important; }
.cb-list input[type="radio"] { position: absolute; opacity: 0; pointer-events: none; }
.cb-list label { width: 100%; background: transparent !important; border: 0 !important; box-shadow: none !important;
  color: var(--body-text-color) !important; padding: 8px 10px !important; border-radius: 10px !important;
  cursor: pointer; margin: 0 !important; transition: background-color 160ms var(--cb-ease); }
.cb-list label:hover { background: rgba(120,100,80,.08) !important; }
.cb-list label.selected { background: var(--cb-glass-strong) !important;
  box-shadow: 0 1px 2px rgba(48,32,20,.08), 0 0 0 1px rgba(48,32,20,.04) !important; }
.dark .cb-list label:hover { background: rgba(255,255,255,.05) !important; }
.dark .cb-list label.selected { background: rgba(255,255,255,.08) !important; box-shadow: none !important; }
.cb-list label span { white-space: pre-line; line-height: 1.4; font-weight: 400; font-size: 12px; margin: 0 !important;
  color: var(--body-text-color-subdued); }
.cb-list label span::first-line { font-size: 13.5px; font-weight: 500; color: var(--body-text-color); }
.cb-threads { max-height: calc(100vh - 420px); min-height: 80px; overflow-y: auto; }
/* select mode: the same list with a tick box on each chat */
.cb-chats-head { align-items: center !important; gap: 8px !important; flex-wrap: nowrap !important; }
.cb-chats-head > .block:first-child { flex: 1 1 auto !important; }
#cb-pick-mode { background: transparent !important; box-shadow: none !important; border: 0 !important;
  padding: 2px 8px !important; min-height: 0 !important; height: 26px; font-size: 12.5px !important;
  font-weight: 500 !important; color: var(--body-text-color-subdued) !important; border-radius: 8px !important; }
#cb-pick-mode:hover { background: rgba(120,100,80,.1) !important; color: var(--body-text-color) !important; }
.dark #cb-pick-mode:hover { background: rgba(255,255,255,.07) !important; }
.cb-picks label { display: flex !important; align-items: flex-start; gap: 10px; }
.cb-picks input[type="checkbox"] { flex: 0 0 auto; margin: 3px 0 0 !important; width: 15px; height: 15px;
  border-radius: 5px; accent-color: var(--color-accent); cursor: pointer; }
.cb-picks label.selected { background: color-mix(in srgb, var(--color-accent) 10%, transparent) !important; }
.cb-pick-actions { gap: 6px !important; }
.cb-pick-actions .row { gap: 6px !important; flex-wrap: nowrap !important; }
#cb-pick-wipe { background: transparent !important; box-shadow: none !important; color: var(--cb-bad) !important;
  font-weight: 500 !important; }
#cb-pick-wipe:hover { background: color-mix(in srgb, var(--cb-bad) 10%, transparent) !important; }
/* while choosing chats, the single-chat and export buttons step aside */
.cb-chats:has(.cb-picks) #cb-export-all, .cb-chats:has(.cb-picks) #cb-thread-actions { display: none !important; }
.cb-threads:not(:has(label))::after { content: "No chats yet. Conversations from here and from your apps appear in this list.";
  display: block; font-size: 13px; line-height: 1.5; color: var(--body-text-color-subdued); padding: 4px 2px; }
.cb-chats.cb-searching .cb-threads:not(:has(label))::after { content: "No matching chats."; }
.cb-steps label span::first-line { font-size: 14px; }
.cb-empty-list { font-size: 13px; color: var(--body-text-color-subdued); padding: 6px 4px; }
.cb-meter-card { display: flex; flex-direction: column; gap: 8px; }
.cb-meter-row { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; font-size: 13px; }
.cb-meter-row b { font-weight: 600; font-variant-numeric: tabular-nums; }
.cb-meter-row span { color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.cb-bar { height: 5px; border-radius: 99px; background: rgba(120,100,80,.14); overflow: hidden; }
.dark .cb-bar { background: rgba(255,255,255,.08); }
.cb-bar i { display: block; height: 100%; border-radius: inherit; background: var(--color-accent);
  transition: width 400ms var(--cb-ease); }
.cb-bar.warn i { background: var(--cb-busy); }
.cb-bar.full i { background: var(--cb-bad); }

/* accordions: quiet headers with a chevron */
.cb-panel .label-wrap { padding: 2px 2px !important; border: 0 !important; background: transparent !important; }
.label-wrap span:first-child { font-size: 13px; font-weight: 600; }
.label-wrap .icon { font-size: 0 !important; width: 16px; height: 16px; display: inline-grid; place-items: center;
  color: var(--body-text-color-subdued); transition: transform 200ms var(--cb-ease); }
.label-wrap .icon::before { content: ""; width: 7px; height: 7px; border-right: 1.5px solid currentColor;
  border-bottom: 1.5px solid currentColor; transform: translateY(2px) rotate(-135deg); }
.cb-nested .label-wrap span:first-child { font-weight: 500; color: var(--body-text-color-subdued); }

/* ---------------------------------------------------------------- segmented radios: no circles */
.cb-seg .wrap { gap: 4px !important; background: rgba(120,100,80,.08); padding: 3px; border-radius: 12px;
  display: inline-flex !important; width: auto !important; }
.dark .cb-seg .wrap { background: rgba(255,255,255,.05); }
.cb-seg input[type="radio"] { display: none; }
.cb-seg label { border-radius: 9px !important; background: transparent !important; margin: 0 !important; }
.cb-seg label.selected { background: var(--cb-glass-strong) !important; color: var(--body-text-color) !important;
  box-shadow: 0 1px 2px rgba(48,32,20,.12) !important; }
.cb-seg label.selected span { color: var(--body-text-color) !important; }
.dark .cb-seg label.selected { background: rgba(255,255,255,.12) !important; }

/* ---------------------------------------------------------------- pages: guide, API & logs, setup */
.cb-page { gap: 14px !important; }
.cb-cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 1100px) { .cb-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 560px) { .cb-cards { grid-template-columns: 1fr; } }
.cb-card { border-radius: 16px; padding: 16px; background: var(--cb-glass); display: flex; flex-direction: column;
  gap: 4px; font-size: 13.5px; box-shadow: var(--cb-shadow), inset 0 0 0 1px var(--cb-rim);
  -webkit-backdrop-filter: blur(18px); backdrop-filter: blur(18px); cursor: pointer;
  transition: transform 180ms var(--cb-ease), box-shadow 180ms var(--cb-ease), background-color 180ms var(--cb-ease); }
.cb-card:hover { transform: translateY(-2px); background: var(--cb-glass-strong); }
.cb-card:focus-visible { outline: 2px solid var(--color-accent); outline-offset: 2px; }
.cb-card.cb-card-selected { background: var(--cb-glass-strong);
  box-shadow: var(--cb-shadow), inset 0 0 0 1.5px var(--color-accent); }
.cb-card-title { font-weight: 600; font-size: 16px; letter-spacing: -0.01em; display: flex; gap: 8px; align-items: center; }
.cb-grade { display: flex; align-items: center; gap: 8px; font-size: 12.5px; font-weight: 500; margin-bottom: 6px;
  color: var(--body-text-color-subdued); }
.cb-meter { display: inline-flex; gap: 3px; align-items: flex-end; }
.cb-meter i { width: 5px; height: 12px; border-radius: 2px; background: rgba(120,100,80,.18); }
.dark .cb-meter i { background: rgba(255,255,255,.1); }
.cb-meter i.on { background: var(--color-accent); }
.cb-card-facts { display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; margin: 0; }
.cb-card-facts dt { color: var(--body-text-color-subdued); }
.cb-card-facts dd { margin: 0; font-weight: 600; font-variant-numeric: tabular-nums; }
.cb-note { font-size: 12.5px; color: var(--body-text-color-subdued); margin-top: 8px; line-height: 1.45; }

/* tables read in the text face; tags and numbers stay aligned */
.cb-table table, .cb-table th, .cb-table td, .cb-table th *, .cb-table td * { font-family: var(--font) !important; }
.cb-table th, .cb-table th * { font-size: 12.5px !important; font-weight: 500 !important;
  color: var(--body-text-color-subdued) !important; }
.cb-table td, .cb-table td *, .cb-table .body-cell, .cb-table .body-cell * { font-family: var(--font) !important;
  font-size: 13.5px !important; font-variant-numeric: tabular-nums; }
.cb-tags td:nth-child(2), .cb-tags td:nth-child(2) *, .cb-tags .body-cell:nth-child(2),
.cb-tags .body-cell:nth-child(2) * { font-family: var(--font-mono) !important; font-size: 12.5px !important; }
.cb-selectable tbody tr { cursor: pointer; }
.cb-table .table-wrap, .cb-table table { border-radius: 12px !important; }

/* code views (snippets, log) sit in a soft well */
.cb-panel .code_wrap, .cb-panel .cm-editor { border-radius: 12px !important; }
.cb-panel .cm-editor { background: var(--background-fill-secondary) !important; }
.cb-panel .cm-gutters { background: transparent !important; border: 0 !important; }

/* setup */
.cb-checks { list-style: none; padding: 0; margin: 4px 0 0; display: grid; gap: 8px; }
.cb-checks li { display: flex; align-items: baseline; gap: 10px; font-size: 14px; }
.cb-mark { flex: none; width: 18px; height: 18px; border-radius: 50%; display: inline-grid; place-items: center;
  font-size: 11px; font-weight: 700; transform: translateY(3px); }
.cb-mark.yes { background: var(--cb-ok); color: #fff; }
.cb-mark.no { box-shadow: inset 0 0 0 1.5px var(--border-color-accent-subdued); }
.dark .cb-mark.yes { color: #12100f; }
.cb-callout { padding: 10px 14px; border-radius: 12px; background: rgba(120,100,80,.08); font-size: 13.5px;
  margin-bottom: 12px; }
.dark .cb-callout { background: rgba(255,255,255,.05); }
.cb-callout-ok { background: color-mix(in srgb, var(--cb-ok) 11%, transparent); color: var(--body-text-color);
  margin: 12px 0 0; }
.cb-callout-ok b { color: var(--cb-ok); }
.cb-step code { white-space: pre-wrap; word-break: break-all; }

.cb-hidden { display: none !important; }

/* the app's own confirm dialog (ASK_SCRIPT) */
.cb-dialog-backdrop { position: fixed; inset: 0; z-index: 1000; display: grid; place-items: center; padding: 20px;
  background: rgba(28,22,17,.28); -webkit-backdrop-filter: blur(3px); backdrop-filter: blur(3px);
  opacity: 0; transition: opacity 160ms var(--cb-ease); }
.cb-dialog-backdrop.open { opacity: 1; }
.cb-dialog { width: min(420px, 100%); background: var(--cb-glass-strong); border-radius: var(--cb-radius);
  box-shadow: var(--cb-shadow), 0 24px 60px -24px rgba(28,22,17,.45), inset 0 0 0 1px var(--cb-rim);
  -webkit-backdrop-filter: blur(18px) saturate(1.15); backdrop-filter: blur(18px) saturate(1.15);
  padding: 20px 20px 16px; transform: translateY(6px) scale(.98); transition: transform 180ms var(--cb-ease);
  font-family: var(--font); color: var(--body-text-color); }
.cb-dialog-backdrop.open .cb-dialog { transform: none; }
.cb-dialog h2 { font-size: 16px; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 6px; }
.cb-dialog p { font-size: 13.5px; line-height: 1.55; color: var(--body-text-color-subdued); margin: 0; }
.cb-dialog-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 18px; }
.cb-dialog button { font: inherit; font-size: 13.5px; font-weight: 500; border: 0; border-radius: 10px;
  padding: 8px 14px; cursor: pointer; background: rgba(120,100,80,.1); color: var(--body-text-color);
  transition: background-color 140ms var(--cb-ease); }
.cb-dialog button:hover { background: rgba(120,100,80,.17); }
.cb-dialog button:focus-visible { outline: 2px solid color-mix(in srgb, var(--color-accent) 55%, transparent);
  outline-offset: 2px; }
.cb-dialog button[data-a=yes] { background: var(--color-accent); color: #fff; }
.cb-dialog button[data-a=yes]:hover { filter: brightness(1.06); }
.cb-dialog button.danger { background: var(--cb-bad); color: #fff; }
.dark .cb-dialog-backdrop { background: rgba(0,0,0,.45); }
.dark .cb-dialog button { background: rgba(255,255,255,.07); }
.dark .cb-dialog button:hover { background: rgba(255,255,255,.12); }
.dark .cb-dialog button[data-a=yes] { background: var(--color-accent); }
.dark .cb-dialog button.danger { background: #c4473c; }
@media (prefers-reduced-motion: reduce) { .cb-dialog-backdrop, .cb-dialog { transition: none; } }

/* health */
.cb-hhead { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin: 2px 2px 10px;
  flex-wrap: wrap; }
.cb-hsum { display: inline-flex; align-items: center; gap: 8px; font-size: 13.5px; font-weight: 600; margin: 0;
  padding: 4px 12px; border-radius: 999px; background: rgba(120,100,80,.09); }
.cb-hsum .cb-hdot { transform: none; }
.cb-hsum-ok { color: var(--cb-ok); background: color-mix(in srgb, var(--cb-ok) 12%, transparent); }
.cb-hsum-ok .cb-hdot { background: var(--cb-ok); }
.cb-hsum-warn { color: var(--cb-busy); background: color-mix(in srgb, var(--cb-busy) 14%, transparent); }
.cb-hsum-warn .cb-hdot { background: var(--cb-busy); }
.cb-hsum-bad { color: var(--cb-bad); background: color-mix(in srgb, var(--cb-bad) 12%, transparent); }
.cb-hsum-bad .cb-hdot { background: var(--cb-bad); }
.cb-htime { font-size: 12px; color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.cb-health { list-style: none; margin: 0; padding: 0; display: grid; }
.cb-hrow { display: grid; grid-template-columns: 14px minmax(140px, 180px) minmax(160px, 1fr) minmax(0, 2fr);
  align-items: baseline; gap: 4px 14px; padding: 11px 4px; font-size: 14px; }
.cb-hrow + .cb-hrow { box-shadow: inset 0 1px 0 rgba(120,100,80,.10); }
.dark .cb-hrow + .cb-hrow { box-shadow: inset 0 1px 0 rgba(255,255,255,.05); }
.cb-hdot { width: 8px; height: 8px; border-radius: 50%; background: #a39a91; transform: translateY(-1px); }
.cb-h-ok .cb-hdot { background: var(--cb-ok); }
.cb-h-warn .cb-hdot { background: var(--cb-busy); }
.cb-h-bad .cb-hdot { background: var(--cb-bad); }
.cb-hname { font-weight: 600; }
.cb-hval { font-variant-numeric: tabular-nums; }
.cb-h-off .cb-hval { color: var(--body-text-color-subdued); }
.cb-hnote { color: var(--body-text-color-subdued); font-size: 13px; }
@media (max-width: 860px) { .cb-hrow { grid-template-columns: 14px 1fr; } .cb-hval, .cb-hnote { grid-column: 2; } }

/* ---------------------------------------------------------------- narrow windows */
@media (max-width: 1240px) {
  #cb-side { flex-basis: 244px !important; max-width: 244px; min-width: 244px !important; }
  #cb-model { width: 260px !important; }
}
@media (max-width: 1000px) {
  #cb-chatrow { flex-wrap: wrap; }
  #cb-side { min-width: 0 !important; }
  #cb-side { flex: 1 1 100% !important; max-width: none; }
  .cb-threads { max-height: 280px; }
}
@media (max-width: 860px) {
  #cb-shell { flex-wrap: wrap; }
  #cb-rail { position: static; height: auto; min-height: 0; flex: 1 1 100% !important; max-width: none; }
  #cb-nav .wrap { flex-direction: row; flex-wrap: wrap; }
  #cb-nav label { width: auto; }
  #cb-rail > .cb-gpu { margin-top: 0; }
  .cb-topbar { gap: 10px 20px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition-property: color, background-color, border-color, opacity !important;
    animation: none !important; }
  button, .cb-card { transform: none !important; }
}
"""
