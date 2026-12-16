"""Look and feel: Gradio's Soft theme plus a compact status header."""

from __future__ import annotations

import gradio as gr


def make_theme() -> gr.themes.Base:
    return gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", radius_size="md",
                          font=["Segoe UI", "system-ui", "sans-serif"],
                          font_mono=["Cascadia Mono", "Consolas", "ui-monospace", "monospace"])


CSS = """
.cb-header { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 24px;
  padding: 10px 14px; border: 1px solid var(--border-color-primary); border-radius: var(--radius-lg);
  background: var(--background-fill-secondary); }
.cb-state { display: flex; align-items: center; gap: 8px; font-size: 1.05rem; min-width: 220px; flex-wrap: wrap; }
.cb-dot { width: 11px; height: 11px; border-radius: 50%; background: #94a3b8; display: inline-block; }
.cb-ok .cb-dot { background: #16a34a; box-shadow: 0 0 0 3px rgba(22,163,74,.18); }
.cb-busy .cb-dot { background: #d97706; animation: cb-pulse 1.2s ease-in-out infinite; }
.cb-bad .cb-dot { background: #dc2626; }
@keyframes cb-pulse { 50% { opacity: .35; } }
.cb-detail { color: var(--body-text-color-subdued); font-size: .9rem; }
.cb-stats { display: flex; flex-wrap: wrap; gap: 6px 22px; }
.cb-stat { display: flex; flex-direction: column; line-height: 1.25; }
.cb-label { font-size: .72rem; text-transform: uppercase; letter-spacing: .04em; color: var(--body-text-color-subdued); }
.cb-value { font-weight: 600; font-variant-numeric: tabular-nums; }
.cb-value code { font-size: .85rem; }
.cb-dim { color: var(--body-text-color-subdued); font-weight: 400; }
.cb-chip { font-size: .78rem; padding: 1px 8px; border-radius: 999px; border: 1px solid var(--border-color-primary); }
.cb-sim { color: #b45309; border-color: #f59e0b; background: rgba(245, 158, 11, .12); }
.cb-ok-chip { border-color: #16a34a; color: #16a34a; }
.cb-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px; }
.cb-card { border: 1px solid var(--border-color-primary); border-radius: var(--radius-lg); padding: 10px 12px;
  background: var(--background-fill-primary); display: flex; flex-direction: column; gap: 3px; }
.cb-card-title { font-weight: 700; font-size: 1.05rem; display: flex; gap: 6px; align-items: center; }
.cb-note { font-size: .82rem; color: var(--body-text-color-subdued); margin-top: 4px; }
.cb-threads { max-height: 62vh; overflow-y: auto; }
.cb-threads label { width: 100%; }
.cb-status { min-height: 1.4em; color: var(--body-text-color-subdued); }
.cb-step code { white-space: pre-wrap; word-break: break-all; }
footer { display: none !important; }
"""
