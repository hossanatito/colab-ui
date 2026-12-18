"""Pure functions that turn controller state into what the dashboard shows.

Kept free of Gradio so they can be unit-tested.
"""

from __future__ import annotations

import html
import re
import time
from typing import TYPE_CHECKING, Any

import gradio as gr

from .. import attachments
from ..catalog.catalog import GRADE_MAX, GpuTier, GpuVariant
from ..catalog.fit import CONTEXT_CHOICES, DEFAULT_CONTEXT, FitVerdict
from ..runtime.state import RuntimeState as S

if TYPE_CHECKING:
    from ..controller import AppController, Snapshot
    from ..drive_cache import CacheStatus
    from ..health import Check

STATE_STYLE: dict[S, tuple[str, str]] = {
    S.DISCONNECTED: ("GPU off", "off"),
    S.QUEUED: ("Waiting for a GPU", "busy"),
    S.PROVISIONING: ("Starting GPU", "busy"),
    S.INSTALLING: ("Installing Ollama", "busy"),
    S.PULLING: ("Downloading model", "busy"),
    S.READY: ("Ready", "ok"),
    S.STOPPING: ("Stopping", "busy"),
    S.ERROR: ("Error", "bad"),
    S.RECLAIMED: ("Reclaimed by Colab", "bad"),
    S.AUTH_EXPIRED: ("Signed out", "bad"),
}

E = html.escape
SUMMARY_AT = 0.85  # the share of the context window at which the chat warns and offers a summary


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fmt_gb(n_bytes: float | None) -> str:
    return "?" if n_bytes is None else f"{n_bytes / 1e9:.1f} GB"


def _stat(label: str, value: str, title: str = "") -> str:
    t = f' title="{E(title)}"' if title else ""
    return f'<div class="cb-stat"{t}><span class="cb-label">{E(label)}</span><span class="cb-value">{value}</span></div>'


def header_html(snap: Snapshot, *, auto_start: bool) -> str:
    """The top bar: GPU state and figures. The local API lives on the API & Logs page."""
    label, cls = STATE_STYLE.get(snap.state, (str(snap.state), "off"))
    detail = E(snap.detail) if snap.detail and snap.state is not S.READY else ""
    running = snap.session_started is not None
    grade = snap.extra.get("gpu_grade")
    gpu = E(snap.gpu_name or snap.accelerator or "-")
    if grade:
        gpu += f' <span class="cb-dim">· {E(grade)}</span>'
    m = snap.metrics
    if m and m.vram_total_gb:
        vram_pct = min(100.0, 100.0 * m.vram_used_gb / m.vram_total_gb)
        vram_cls = " full" if vram_pct >= 95 else (" warn" if vram_pct >= 85 else "")
        vram = (f'{m.vram_used_gb:.1f} / {m.vram_total_gb:.0f} GB'
                f'<span class="cb-vram-bar{vram_cls}" aria-hidden="true">'
                f'<i style="width:{vram_pct:.1f}%"></i></span>')
    else:
        vram = "-"
    tok = f"{snap.last_tok_s:.1f} tok/s" if snap.last_tok_s else "-"
    session = fmt_duration(snap.session_seconds) if snap.session_started else "-"
    used = snap.extra.get("session_units")
    used_s = "-" if not snap.session_started else (
        f"{'~' if snap.extra.get('session_units_estimated') else ''}{used:.2f}")
    bal = snap.balance
    if bal and bal.units is not None:
        balance = f"{bal.units:.1f}"
        if bal.burn_per_hour and snap.session_started:
            balance += f' <span class="cb-dim">({bal.units / bal.burn_per_hour:.0f} h left at {bal.burn_per_hour:g}/h)</span>'
    elif bal and bal.burn_per_hour:
        balance = f'<span class="cb-dim">unknown · ~{bal.burn_per_hour:g}/h</span>'
    else:
        balance = '<span class="cb-dim">unknown</span>'
    idle = snap.extra.get("idle_seconds")
    activity = ""
    if snap.extra.get("in_flight"):
        activity = f'<span class="cb-chip">{snap.extra["in_flight"]} request(s) running</span>'
    elif snap.state is S.READY and idle is not None and idle > 60:
        activity = f'<span class="cb-chip cb-dim">idle {fmt_duration(idle)}</span>'
    auto = "" if auto_start else '<span class="cb-chip cb-dim">auto-start off</span>'
    if snap.extra.get("simulated"):
        auto += ('<span class="cb-chip cb-sim" title="No real GPU is used: replies are canned test text. '
                 'Colab is off (--backend fake) or its parts failed to load: see API &amp; Logs.">simulated GPU</span>')
    return (
        f'<div class="cb-topbar cb-{cls}" role="status">'
        f'<div class="cb-state"><span class="cb-dot" aria-hidden="true"></span>'
        f'<span class="cb-state-label">{E(label)}</span>'
        f'<span class="cb-detail">{detail}</span>{activity}{auto}</div>'
        '<div class="cb-stats">'
        # GPU figures only mean something while one runs: hidden when it's off, speed once measured.
        + (_stat("GPU", gpu) if running else "") + (_stat("VRAM", vram) if running and m else "")
        + (_stat("Speed", tok, "Last measured generation speed") if running and snap.last_tok_s else "")
        + (_stat("Session", session) + _stat("Units used", used_s, "This session; ~ means estimated from the "
                                             "hourly rate") if running else "")
        + _stat("Balance", balance, "Compute units left on your Colab plan")
        + "</div></div>"
    )


def pull_status_md(ctrl: AppController, selected_model: str | None = None) -> str:
    """Live status line under the chat composer: GPU startup, download progress, or loaded model."""
    st = ctrl.runtime.state
    detail = safe_md(ctrl.runtime.sm.detail)
    sel = (selected_model or "").strip()
    if st is S.DISCONNECTED:
        return ""
    if st is S.QUEUED:
        return f"Waiting for a Colab GPU{f' ({detail})' if detail else ''} — no compute units spent while waiting."
    if st is S.PROVISIONING:
        return f"Starting GPU{f': {detail}' if detail else '…'}"
    if st is S.INSTALLING:
        return f"Installing Ollama on the GPU{f': {detail}' if detail else '…'}"
    if st is S.PULLING:
        return f"Downloading **{detail}**…" if detail else "Downloading model…"
    if st is S.STOPPING:
        return "Stopping and releasing the GPU…"
    if st is S.READY:
        loaded = ctrl.metrics.loaded_models if ctrl.metrics else ()
        active = (loaded[0] if loaded else None) or ctrl.runtime.model
        gpu = ctrl.runtime.handle.gpu_name if ctrl.runtime.handle else ""
        on_gpu = f" on {safe_md(gpu)}" if gpu else ""
        if active and (not sel or sel == active):
            return f"**{safe_md(active)}** is loaded and ready{on_gpu}."
        if active and sel:
            return (f"Loaded: **{safe_md(active)}**{on_gpu} · Click **Download model** or send a message to "
                    f"switch to **{safe_md(sel)}**.")
        if sel:
            return f"GPU ready{on_gpu} · Send a message or click **Download model** to load **{safe_md(sel)}**."
        return f"GPU ready{on_gpu}."
    if st in (S.ERROR, S.RECLAIMED, S.AUTH_EXPIRED):
        return f"⚠ {detail or STATE_STYLE[st][0]}"
    return ""


# ---------------------------------------------------------------------------- model cache

def cache_status_html(st: CacheStatus | None, note: str = "") -> str:
    """The Drive cache's state on the Setup page."""
    if st is None:
        return f'<p class="cb-sub">{E(note)}</p>'
    free = f" · {fmt_gb(st.free_bytes)} free on Drive" if st.free_bytes is not None else ""
    if st.state == "ok":
        names = ", ".join(st.models)
        return (f'<p class="cb-sub"><b>{len(st.models)} model{"s" if len(st.models) != 1 else ""} cached</b> '
                f"({fmt_gb(st.used_bytes)}){free}: {E(names)}</p>")
    if st.state == "empty":
        return (f'<p class="cb-sub"><b>Ready.</b> Nothing cached yet: the next model the GPU downloads is saved '
                f"here{free}.</p>")
    return f'<p class="cb-sub">⚠ {E(st.detail)}</p>'


# ---------------------------------------------------------------------------- health

def health_html(checks: list[Check]) -> str:
    """The Health page's list: a status dot, the part, what it's doing now, and a line of detail."""
    rows = "".join(
        f'<li class="cb-hrow cb-h-{c.level}"><span class="cb-hdot" aria-hidden="true"></span>'
        f'<span class="cb-hname">{E(c.name)}</span><span class="cb-hval">{E(c.value)}</span>'
        f'<span class="cb-hnote">{E(c.note)}</span></li>' for c in checks)
    bad = sum(c.level == "bad" for c in checks)
    warn = sum(c.level == "warn" for c in checks)
    level = "bad" if bad else ("warn" if warn else "ok")
    summary = (f"{bad} problem{'s' if bad != 1 else ''}" if bad else
               f"{warn} thing{'s' if warn != 1 else ''} to watch" if warn else "All good")
    checked = time.strftime("%H:%M:%S")
    return (f'<div class="cb-hhead"><p class="cb-hsum cb-hsum-{level}">'
            f'<span class="cb-hdot" aria-hidden="true"></span>{E(summary)}</p>'
            f'<span class="cb-htime">Checked {checked}</span></div>'
            f'<ul class="cb-health" role="list">{rows}</ul>')


# ---------------------------------------------------------------------------- brand

def brand_svg(title: str = "", uid: str = "a") -> str:
    """The GC-Labs mark (the same drawing as the tray and app icon), as inline SVG."""
    label = f'role="img" aria-label="{E(title)}"' if title else 'aria-hidden="true"'
    return (
        f'<svg viewBox="0 0 64 64" {label} xmlns="http://www.w3.org/2000/svg">'
        f'<defs><linearGradient id="cbT{uid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2e2a26"/>'
        '<stop offset="1" stop-color="#141210"/></linearGradient>'
        f'<linearGradient id="cbG{uid}" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="64"><stop offset="0" stop-color="#f6b886"/>'
        '<stop offset="1" stop-color="#c8693a"/></linearGradient></defs>'
        f'<rect width="64" height="64" rx="15.4" fill="url(#cbT{uid})"/>'
        f'<path d="M48 32A16 16 0 1 1 41.18 18.89M32.64 32H48" fill="none" stroke="url(#cbG{uid})" '
        'stroke-width="6.4" stroke-linecap="round"/></svg>')


STARTER_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Explain a concept", "Explain how KV cache quantization affects LLM memory and speed, in plain language."),
    ("Write & review code", "Write a clean Python async rate limiter using a token bucket, with type hints and usage."),
    ("Summarise notes", "Help me distil these rough notes into clear action items and key decisions:\n\n"),
)


def empty_chat_html() -> str:
    chips = "".join(
        f'<button type="button" class="cb-starter" data-prompt="{E(prompt)}">{E(label)}</button>'
        for label, prompt in STARTER_PROMPTS)
    return ('<div class="cb-empty"><img src="/cb-static/mark.png" alt="" width="44" height="44">'
            "<h2>Chat with your Colab GPU</h2>"
            "<p>Send a message and the GPU starts by itself, usually in 2 to 4 minutes. "
            "Choose the model and how much it thinks just above the message box.</p>"
            f'<div class="cb-starters" role="group" aria-label="Suggested prompts">{chips}</div>'
            '<div class="cb-hints"><span><kbd>Ctrl</kbd>+<kbd>K</kbd> Search chats</span>'
            '<span><kbd>Alt</kbd>+<kbd>N</kbd> New chat</span></div></div>')


def context_used(ctrl: AppController, thread_id: int | None) -> int:
    """Tokens the chat's next turn re-sends: the last reply's prompt plus its answer (0 if unknown)."""
    return 0 if thread_id is None else ctrl.store.last_context(thread_id)


def needs_summary(ctrl: AppController, thread_id: int | None, num_ctx: int | None) -> bool:
    """Offer "Summarise and continue" once a chat fills most of its context window."""
    return context_used(ctrl, thread_id) >= SUMMARY_AT * int(num_ctx or DEFAULT_CONTEXT)


def context_meter_html(ctrl: AppController, thread_id: int | None, num_ctx: int | None) -> str:
    """How much of the context window this chat fills, from the last reply's token counts."""
    limit = int(num_ctx or DEFAULT_CONTEXT)
    used = context_used(ctrl, thread_id)
    pct = min(100.0, 100 * used / limit) if limit else 0.0
    warn = " warn full" if pct >= 95 else (" warn" if pct >= 80 else "")
    if not used:
        note = "Nothing sent yet"
    elif used >= 0.98 * limit:
        note = "Full: the oldest messages are cut"  # Ollama drops them without an error
    else:
        note = f"{pct:.0f}% used" + (", nearly full" if pct >= 85 else "")
    return ('<div class="cb-meter-card">'
            f'<div class="cb-meter-row"><b>Context</b><span>{used:,} / {context_label(limit)} tokens</span></div>'
            f'<div class="cb-bar{warn}" role="meter" aria-label="Context used" aria-valuemin="0" '
            f'aria-valuemax="{limit}" aria-valuenow="{used}"><i style="width:{pct:.1f}%"></i></div>'
            f'<div class="cb-meter-row"><span>{note}</span><span>this chat</span></div></div>')


THINK_LABELS = {"off": "Thinking off", "on": "Thinking on", "low": "Think: low", "medium": "Think: medium",
                "high": "Think: high"}


def think_choices(options: list[str]) -> list[tuple[str, str]]:
    return [(THINK_LABELS[o], o) for o in options]


def think_default(options: list[str], current: str | None = None) -> str | None:
    if not options:
        return None
    if current in options:
        return current
    return "medium" if "medium" in options else "on"


# ---------------------------------------------------------------------------- models and GPUs

def grade_meter(grade: int) -> str:
    """Five short bars, ``grade`` of them filled: strength at a glance."""
    bars = "".join(f'<i class="{"on" if i < grade else ""}"></i>' for i in range(GRADE_MAX))
    return f'<span class="cb-meter" role="img" aria-label="Strength {grade} of {GRADE_MAX}">{bars}</span>'


def gpu_choice_label(tier: GpuTier) -> str:
    """Sidebar GPU list entry: 'L4 · Standard · ~3 units/h', 'G4 (RTX PRO 6000) · ...', 'A100 (40/80 GB) · ...'."""
    name = tier.accelerator
    short = tier.display.removeprefix("NVIDIA ").strip()
    if short != name:
        extra = short.replace(f"({name})", "").strip()
        if extra and extra != name:
            name = f"{name} ({extra})"
    if len(tier.variants) > 1:
        sizes = "/".join(str(v.vram_mib // 1024) for v in tier.variants)
        name = f"{name} ({sizes} GB)"
    grade = f" · {tier.grade_label}" if tier.grade_label else ""
    return f"{name}{grade} · ~{tier.units_per_hour:g} units/h"


def variant_choices(ctrl: AppController) -> list[tuple[str, str]]:
    """Guide 'Show models for' entries: ('A100-80 · Very strong', 'A100-80')."""
    return [(f"{key} · {v.grade_label}" if v.grade_label else key, key) for key, _t, v in variant_columns(ctrl)]


def context_label(n: int) -> str:
    return f"{n // 1024}k"


def preset_choices(ctrl: AppController, variant: GpuVariant | None,
                   context: int = DEFAULT_CONTEXT) -> list[tuple[str, str]]:
    """Dropdown entries (label, tag) for models that fit ``variant`` at ``context``."""
    if variant is None:
        return [(m.name, m.tag) for m in ctrl.catalog.models if not m.embedding]
    out = []
    for m in ctrl.catalog.presets_for(variant, context):
        mc = m.max_context(variant, ctrl.catalog.reserve_mib)
        size = f"{m.size_gb:.0f} GB" if m.size_gb else "?"
        ctx = f" · {context_label(mc)} ctx" if mc else ""
        out.append((f"{m.name} · {size}{ctx}", m.tag))
    return out


def variant_columns(ctrl: AppController) -> list[tuple[str, GpuTier, GpuVariant]]:
    return [(tier.key_for(v), tier, v) for tier in ctrl.catalog.gpus.values() for v in tier.variants]


def throughput_table(ctrl: AppController, context: int = DEFAULT_CONTEXT) -> tuple[list[str], list[list[Any]]]:
    """Estimated (and measured) tok/s per model per card. '-' where the model doesn't fit."""
    cols = variant_columns(ctrl)
    measured = ctrl.store.best_measured()
    headers = ["Model", "Size", *(k for k, _, _ in cols)]
    rows = []
    for m in ctrl.catalog.models:
        if m.embedding:
            continue
        row: list[Any] = [m.name, f"{m.size_gb:.1f} GB" if m.size_gb else "?"]
        for key, _tier, v in cols:
            fit = m.fit(v, context, ctrl.catalog.reserve_mib)
            if fit is None or fit.verdict is FitVerdict.OFFLOAD:
                row.append("-")
                continue
            est = m.tok_s(v, ctrl.catalog.efficiency, ctrl.catalog.overhead_ms)
            cell = f"{est[0]:.0f}-{est[1]:.0f}" if est else "?"
            if (got := measured.get((m.tag, key))) is not None:
                cell = f"{got:.1f} measured ({cell} est.)"
            if fit.verdict is FitVerdict.TIGHT:
                cell += " tight"
            row.append(cell)
        rows.append(row)
    return headers, rows


FIT_HEADERS = ["Model", "Tag", "Use", "Memory at {ctx}", "Fits?", "Est. tok/s"]


def fit_table(ctrl: AppController, variant: GpuVariant, context: int) -> tuple[list[str], list[list[Any]]]:
    headers = [h.replace("{ctx}", context_label(context)) for h in FIT_HEADERS]
    rows = []
    for m in ctrl.catalog.models:
        if m.embedding or m.facts is None:
            continue
        fit = m.fit(variant, context, ctrl.catalog.reserve_mib)
        mc = m.max_context(variant, ctrl.catalog.reserve_mib)
        est = m.tok_s(variant, ctrl.catalog.efficiency, ctrl.catalog.overhead_ms)
        verdict = {FitVerdict.FITS: "Yes", FitVerdict.TIGHT: "Tight",
                   FitVerdict.OFFLOAD: "No (too big)"}[fit.verdict] if fit else "?"
        if fit and fit.verdict is FitVerdict.OFFLOAD and mc:
            verdict = f"Up to {context_label(mc)}"  # fits with a shorter context
        rows.append([m.name, m.tag, m.use_case, fmt_gb(fit.need_bytes) if fit else "?", verdict,
                     f"{est[0]:.0f}-{est[1]:.0f}" if est and fit and fit.verdict is not FitVerdict.OFFLOAD else "-"])
    order = {"Yes": 0, "Tight": 1, "?": 3, "No (too big)": 4}
    rows.sort(key=lambda r: (order.get(r[4], 2), -_num(r[5])))
    return headers, rows


def _num(cell: str) -> float:
    try:
        return float(str(cell).split("-")[0])
    except ValueError:
        return 0.0


def gpu_cards_html(ctrl: AppController, eligible: set[str] | None, selected: str | None = None) -> str:
    snap_bal = ctrl.balance
    running = ctrl.runtime.handle.accelerator if ctrl.runtime.handle else None
    cards = []
    for key, tier, v in variant_columns(ctrl):
        live = running == tier.accelerator and snap_bal is not None and snap_bal.burn_per_hour
        rate = snap_bal.burn_per_hour if live else tier.units_per_hour  # type: ignore[union-attr]
        hours = ""
        if snap_bal and snap_bal.units is not None and rate:
            hours = f"<dt>Your balance</dt><dd>about {snap_bal.units / rate:.0f} h</dd>"
        badge = ""
        if eligible is not None and tier.accelerator not in eligible:
            badge = '<span class="cb-chip cb-dim">not on your plan</span>'
        elif running == tier.accelerator:
            badge = '<span class="cb-chip cb-ok-chip">running</span>'
        sel_cls = " cb-card-selected" if selected == key else ""
        pressed = "true" if selected == key else "false"
        cards.append(
            f'<div class="cb-card{sel_cls}" data-gpu-key="{E(key)}" role="button" tabindex="0" '
            f'aria-pressed="{pressed}" title="Show models for {E(key)}">'
            f'<div class="cb-card-title" title="{E(v.gpu_name)}">{E(key)} {badge}</div>'
            f'<div class="cb-grade">{grade_meter(v.grade)}<span>{E(v.grade_label)}</span></div>'
            '<dl class="cb-card-facts">'
            f"<dt>Memory</dt><dd>{v.vram_label}</dd><dt>Bandwidth</dt><dd>{v.bandwidth_gbs:,.0f} GB/s</dd>"
            f"<dt>Cost</dt><dd>{rate:g} units/hour{' (live)' if live else ''}</dd>{hours}</dl>"
            f'<div class="cb-note">{E(tier.notes)}</div></div>')
    return f'<div class="cb-cards">{"".join(cards)}</div>'


def fit_warning(ctrl: AppController, model: str | None, num_ctx: int | None) -> str:
    """One line under the context picker: will this model + context fit the current card?"""
    variant = ctrl.gpu_variant()
    m = ctrl.catalog.model(model) if model else None
    if not model or m is None or variant is None or not num_ctx:
        return ""
    fit = m.fit(variant, num_ctx, ctrl.catalog.reserve_mib)
    if fit is None:
        return ""
    need, have = fmt_gb(fit.need_bytes), fmt_gb(fit.usable_bytes)
    if fit.verdict is FitVerdict.OFFLOAD:
        mc = m.max_context(variant, ctrl.catalog.reserve_mib)
        hint = f" Use {context_label(mc)} or less." if mc else " Pick a smaller model or a bigger GPU."
        return f"⚠ Needs {need} but {variant.gpu_name} has {have} usable: it would spill to CPU and be very slow.{hint}"
    if fit.verdict is FitVerdict.TIGHT:
        return f"Tight fit: needs {need} of {have} usable on {variant.gpu_name}."
    return f"Fits: needs {need} of {have} usable on {variant.gpu_name}."


CONTEXT_DROPDOWN = [(context_label(c), c) for c in CONTEXT_CHOICES]


# ---------------------------------------------------------------------------- history

SOURCE_NAMES = {"ui": "Dashboard"}


def thread_choices(ctrl: AppController, search: str = "") -> list[tuple[str, int]]:
    out = []
    for t in ctrl.store.list_threads(search.strip()):
        src = SOURCE_NAMES.get(t.source, t.source)
        when = time.strftime("%d %b %H:%M", time.localtime(t.updated_at))
        title = t.title if len(t.title) <= 34 else t.title[:33].rstrip() + "…"  # one line in the list
        out.append((f"{title}\n{src} · {when}", t.id))  # second line styled as meta
    return out


# What counts as code. The chat's Markdown renderer shows code literally, so ``<`` is left alone there and
# escaped everywhere else. Getting this wrong one way only over-escapes (a "&lt;" shows in odd code); the
# other way lets HTML through, so every rule below errs towards "not code" when the renderer might disagree.
_FENCE_OPEN = re.compile(r"( {0,3})(`{3,}(?=[^`]*$)|~{3,})")  # backtick fences take no backticks after them
_BAD_LINK = re.compile(r"\]\(\s*<?\s*(?:javascript|vbscript|data)\s*:", re.I)
# A bare URL (www.x.com/`...) runs to the next space, so the renderer links a backtick inside one.
_URLISH = re.compile(r"www\.|://", re.I)
_ESCAPABLE = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _code_mask(text: str) -> list[bool]:
    """Per character: True where the renderer certainly shows it as code."""
    mask = [False] * len(text)
    pos = 0
    fence: tuple[str, int, int] | None = None  # (char, length, indent) of the open fence
    fences_ok = True  # stops trusting fences once their end is ambiguous (see below)
    pending_tick = False  # an unpaired backtick run earlier in this paragraph
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        start, pos = pos, pos + len(line)
        if fence is not None:
            char, n, k = fence
            stripped = body.strip()
            # Generous on purpose: any line the renderer might take as the closer ends the code here.
            closes = _indent(body) <= k + 3 and stripped[:n] == char * n and not stripped.strip("`~")
            if closes:
                fence, pending_tick = None, False
                fences_ok = _indent(body) >= k  # a closer left of the opener: in a list, it opens a new fence
                for i in range(start, pos):
                    mask[i] = True
                continue
            if body.strip() and _indent(body) < k:
                # Less indented than the opener: in a list item the renderer has closed the fence here,
                # at the top level it hasn't. Neither can be told apart, so stop treating text as code.
                fence, fences_ok = None, False
            else:
                for i in range(start, pos):
                    mask[i] = True
                continue
        if fences_ok and (m := _FENCE_OPEN.match(body)):
            fence = (m.group(2)[0], len(m.group(2)), len(m.group(1)))
            for i in range(start, pos):
                mask[i] = True
            pending_tick = False
            continue
        if not body.strip():
            pending_tick = False  # code spans don't cross a blank line
            continue
        if pending_tick:
            continue  # the renderer may pair that backtick with one on this line: nothing here is code
        pending_tick = _mark_spans(body, start, mask)
    return mask


def _mark_spans(line: str, offset: int, mask: list[bool]) -> bool:
    """Mark the inline code spans on one line. Returns True if a backtick run was left unpaired."""
    # A link's address or title (after its "](") can hold a backtick the renderer won't pair. Code before
    # the first "](" pairs as usual; from there on nothing counts, and a backtick there taints the rest.
    link = line.find("](")
    if link >= 0:
        tail, line = line[link:], line[:link]
        return _mark_spans(line, offset, mask) or "`" in tail
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line) and line[i + 1] in _ESCAPABLE:
            i += 2  # an escaped character, backticks included
            continue
        if c != "`":
            i += 1
            continue
        j = i
        while j < len(line) and line[j] == "`":
            j += 1
        run = j - i
        close = _closing_run(line, j, run)
        if close is None:
            return True
        word = line[:i].rsplit(None, 1)[-1] if line[:i].strip() else ""
        if not _URLISH.search(word) and "|" not in line[j:close]:  # "|" may split table cells
            for x in range(offset + i, offset + close + run):
                mask[x] = True
        i = close + run
    return False


def _closing_run(line: str, k: int, run: int) -> int | None:
    while k < len(line):
        if line[k] != "`":
            k += 1
            continue
        e = k
        while e < len(line) and line[e] == "`":
            e += 1
        if e - k == run:
            return k
        k = e
    return None


def err(text: object) -> gr.Error:
    """An error toast for text from outside (Colab, Ollama, what the user typed): toasts render HTML."""
    return gr.Error(html.escape(str(text), quote=False))


def safe_md(text: str | None) -> str:
    """Text from a model, an API client or Ollama, made safe for a Chatbot or Markdown component.

    Gradio's sanitiser lets ``javascript:`` links inside SVG through, and loads remote images (a way
    to send chat text to another site). So outside code: every ``<`` is escaped (no HTML at all),
    script and data link targets are dropped, and images become plain links. Code is left as it is,
    so ``#include <stdio.h>`` still reads right.
    """
    text = text or ""
    if "<" not in text and "![" not in text and "](" not in text:
        return text
    mask = _code_mask(text)
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and mask[j] == mask[i]:
            j += 1
        part = text[i:j]
        if not mask[i]:
            part = _BAD_LINK.sub("](#", part.replace("<", "&lt;")).replace("![", "!\\[")
        out.append(part)
        i = j
    return "".join(out)


def chat_layout(ctrl: AppController, thread_id: int | None) -> list[tuple[dict[str, Any], int | None]]:
    """Stored messages in the Chatbot's format, each with which of your messages (0-based) it shows, or None
    for the model's. Thinking becomes a collapsed block; each file you sent is a message of its own."""
    if thread_id is None:
        return []
    out: list[tuple[dict[str, Any], int | None]] = []
    n = -1
    for m in ctrl.store.messages(thread_id):
        if m.role == "system":
            continue
        if m.role == "user":
            n += 1
            out += [(e, n) for e in attachments.chatbot_entries(safe_md(m.content), m.files)]
            continue
        if m.thinking:
            out.append(({"role": "assistant", "content": safe_md(m.thinking),
                         "metadata": {"title": "Thinking", "status": "done"}}, None))
        if m.role == "assistant" and (m.content or not m.thinking):
            out.append(({"role": "assistant", "content": safe_md(m.content)}, None))
    return out


def chat_messages(ctrl: AppController, thread_id: int | None) -> list[dict[str, Any]]:
    return [entry for entry, _ in chat_layout(ctrl, thread_id)]


def user_turn_at(ctrl: AppController, thread_id: int, index: Any) -> int | None:
    """Which of your messages the Chatbot message at ``index`` belongs to (for retry and edit)."""
    i = index[0] if isinstance(index, (list, tuple)) else int(index)
    layout = chat_layout(ctrl, thread_id)
    return layout[i][1] if 0 <= i < len(layout) else None


def requests_rows(ctrl: AppController, limit: int = 200) -> list[list[Any]]:
    rows = []
    for r in ctrl.store.recent_requests(limit):
        tok = r.get("tok_per_s")
        tok_s = f"{tok:.1f}" if isinstance(tok, (int, float)) else (tok or "")
        rows.append([time.strftime("%H:%M:%S", time.localtime(r["at"])), r.get("client") or "",
                     f'{r["method"]} {r["path"]}', r.get("model") or "", r.get("eval_count") or "",
                     tok_s, r.get("status") or "", r.get("error") or ""])
    return rows


REQUEST_HEADERS = ["Time", "Client", "Request", "Model", "Tokens", "tok/s", "Status", "Error"]


# ---------------------------------------------------------------------------- client snippets

def client_snippet(client: str, url: str, key: str | None, model: str) -> tuple[str, str]:
    """(code, language) showing how to point ``client`` at the local API."""
    k = key or "not-needed"
    auth_curl = f' \\\n  -H "Authorization: Bearer {k}"' if key else ""
    snippets = {
        "Continue (VS Code)": (f"""# ~/.continue/config.yaml
models:
  - name: {model} (Colab)
    provider: ollama
    model: {model}
    apiBase: {url}
    requestOptions:
      headers:
        Authorization: Bearer {k}
""", "yaml"),
        "Cline / Roo Code": (f"""API Provider:  OpenAI Compatible
Base URL:      {url}/v1
API Key:       {k}
Model ID:      {model}
""", "markdown"),
        "Open WebUI": (f"""Admin Settings > Connections > OpenAI API > Add connection
  URL:   {url}/v1
         (Open WebUI in Docker: {url.replace("127.0.0.1", "host.docker.internal")}/v1)
  Key:   {k}
  Model: {model}
""", "markdown"),
        "Python (openai)": (f"""from openai import OpenAI

client = OpenAI(base_url="{url}/v1", api_key="{k}")
stream = client.chat.completions.create(
    model="{model}",
    messages=[{{"role": "user", "content": "Hello!"}}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
""", "python"),
        "Python (ollama)": (f"""from ollama import Client

client = Client(host="{url}", headers={{"Authorization": "Bearer {k}"}})
for part in client.chat(model="{model}", messages=[{{"role": "user", "content": "Hello!"}}], stream=True):
    print(part.message.content, end="", flush=True)
""", "python"),
        "curl": (f"""curl {url}/api/chat{auth_curl} \\
  -d '{{"model": "{model}", "messages": [{{"role": "user", "content": "Hello!"}}]}}'
""", "shell"),
    }
    return snippets.get(client, snippets["curl"])


CLIENTS = ["Continue (VS Code)", "Cline / Roo Code", "Open WebUI", "Python (openai)", "Python (ollama)", "curl"]
