"""GPUs & Models: what each GPU costs, which models fit, how fast they run."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr

from ..backends.base import BackendError
from ..catalog.benchmark import speed_test
from ..catalog.fit import DEFAULT_CONTEXT
from . import views

if TYPE_CHECKING:
    from ..controller import AppController

# An Ollama model name: library ("qwen3:8b"), namespaced ("user/model:tag") or Hugging Face
# ("hf.co/org/repo:Q4_K_M"). No spaces, no leading punctuation.
TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-/:]{0,199}")


def _variant_by_key(ctrl: AppController, key: str):
    for k, _tier, v in views.variant_columns(ctrl):
        if k == key:
            return v
    return None


def _tier_by_key(ctrl: AppController, key: str):
    for k, tier, _v in views.variant_columns(ctrl):
        if k == key:
            return tier
    return None


async def apply_guide_gpu(ctrl: AppController, gpu_key: str) -> str | None:
    """Select the guide tab's GPU before starting a runtime, if idle and eligible."""
    if ctrl.runtime.handle is not None or ctrl.runtime.state.is_busy:
        return None
    tier = _tier_by_key(ctrl, gpu_key)
    if tier is None:
        return None
    opts = await ctrl.accelerator_options()
    if opts and not any(o.eligible and o.accelerator == tier.accelerator for o in opts):
        return None
    ctrl.update_settings(accelerator=tier.accelerator)
    return tier.accelerator


def _default_key(ctrl: AppController) -> str:
    v = ctrl.gpu_variant()
    for k, _tier, var in views.variant_columns(ctrl):
        if var == v:
            return k
    return views.variant_columns(ctrl)[0][0]


def build(ctrl: AppController, ui: SimpleNamespace) -> None:
    default_key = _default_key(ctrl)
    ui.guide_cards = gr.HTML(views.gpu_cards_html(ctrl, None, selected=default_key))
    with gr.Column(elem_classes="cb-panel"):
        gr.HTML('<p class="cb-h">Models for a GPU</p><p class="cb-sub">Which models fit, how much memory they '
                "need and how fast they answer. Click a GPU card or a row to choose it.</p>")
        with gr.Row(equal_height=False):
            ui.guide_gpu = gr.Radio(label="GPU", choices=views.variant_choices(ctrl), value=default_key,
                                    scale=3, elem_id="cb-guide-gpu", elem_classes="cb-seg")
            ui.guide_ctx = gr.Dropdown(label="Context length", choices=views.CONTEXT_DROPDOWN,
                                       value=DEFAULT_CONTEXT, scale=1, min_width=160, filterable=False)
        headers, rows = views.fit_table(ctrl, _variant_by_key(ctrl, default_key), DEFAULT_CONTEXT)
        ui.guide_fit = gr.Dataframe(value=rows, headers=headers, interactive=False, wrap=True, show_label=False,
                                    label="Models (click a row to select it)", max_height=420,
                                    elem_classes=["cb-table", "cb-tags", "cb-selectable"],
                                    column_widths=["22%", "20%", "24%", "12%", "10%", "12%"])
        ui.guide_selected = gr.State(None)
        with gr.Row(equal_height=True):
            ui.guide_sel_md = gr.Markdown("Click a model row above to select it.", elem_classes="cb-status")
            ui.guide_load = gr.Button("Load selected model", variant="primary", size="md", scale=0, min_width=200,
                                      interactive=False)
            ui.guide_speed = gr.Button("Run speed test", size="md", scale=0, min_width=160, visible=False)
        ui.guide_speed_md = gr.Markdown("", elem_classes="cb-status")
        # Models outside the table: the chat's picker only lists the catalog, so any other tag goes here.
        with gr.Row(equal_height=True, elem_classes="cb-other-model"):
            ui.guide_tag = gr.Textbox(label="Another Ollama model", max_lines=1, scale=3,
                                      placeholder="Any tag from ollama.com/library, e.g. llama3.2:3b")
            ui.guide_tag_load = gr.Button("Load this model", size="md", scale=0, min_width=200)
    with gr.Column(elem_classes="cb-panel"):
        with gr.Accordion("Speed on every GPU (tokens/second)", open=False):
            gr.Markdown("Estimates come from each card's memory bandwidth and the model's size; real speed is "
                        "usually within ±20%. Your own speed-test results replace them as you run tests. "
                        "'-' means the model doesn't fit at 8k context.")
            h2, r2 = views.throughput_table(ctrl)
            ui.guide_speeds = gr.Dataframe(value=r2, headers=h2, interactive=False, wrap=True,
                                           elem_classes="cb-table", show_label=False)


def wire(ctrl: AppController, ui: SimpleNamespace) -> None:
    def refresh(key: str, ctx: int) -> tuple[Any, None, str, Any]:
        v = _variant_by_key(ctrl, key)
        headers, rows = views.fit_table(ctrl, v, int(ctx)) if v else ([], [])
        return (gr.update(value=rows, headers=headers), None, "Click a model row above to select it.",
                gr.update(interactive=False))

    fit_outs = [ui.guide_fit, ui.guide_selected, ui.guide_sel_md, ui.guide_load]
    ui.guide_gpu.change(refresh, [ui.guide_gpu, ui.guide_ctx], fit_outs, show_progress="hidden")
    ui.guide_ctx.change(refresh, [ui.guide_gpu, ui.guide_ctx], fit_outs, show_progress="hidden")

    async def refresh_cards(selected: str | None = None) -> tuple[str, Any]:
        opts = await ctrl.accelerator_options()
        eligible = {o.accelerator for o in opts if o.eligible} if opts else None
        h2, r2 = views.throughput_table(ctrl)
        return views.gpu_cards_html(ctrl, eligible, selected=selected), gr.update(value=r2, headers=h2)

    ui.demo.load(refresh_cards, ui.guide_gpu, [ui.guide_cards, ui.guide_speeds])
    ui.tab_guide.select(refresh_cards, ui.guide_gpu, [ui.guide_cards, ui.guide_speeds])

    def select(evt: gr.SelectData, table: Any) -> tuple[str | None, str, Any]:
        row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        try:
            values = table.values.tolist() if hasattr(table, "values") else table
            tag = values[row][1]
            name = values[row][0]
        except (IndexError, TypeError, KeyError):
            return None, "Click a model row above to select it.", gr.update(interactive=False)
        return tag, f"Selected **{name}** (`{tag}`)", gr.update(interactive=True)

    ui.guide_fit.select(select, ui.guide_fit, [ui.guide_selected, ui.guide_sel_md, ui.guide_load])

    async def use_selected(tag: str | None, num_ctx: int, gpu_key: str) -> tuple[Any, Any, Any, Any, str]:
        """Switch to Chat with the table's GPU, model and context length, which the download then loads."""
        if not tag:
            raise gr.Error("Click a model in the table first.")
        picked = await apply_guide_gpu(ctrl, gpu_key)
        accel_upd = gr.update(value=picked) if picked else gr.update()
        return accel_upd, gr.update(value=tag), gr.update(value=num_ctx), gr.Tabs(selected="chat"), "chat"

    to_chat = [ui.accel, ui.model, ui.num_ctx, ui.tabs, ui.nav]
    # .success, not .then: with nothing chosen, the error must not go on to load the chat's current model.
    ui.guide_load.click(use_selected, [ui.guide_selected, ui.guide_ctx, ui.guide_gpu], to_chat).success(
        ui.load_model_fn, [ui.model, ui.num_ctx], ui.pull_status)

    async def use_tag(tag: str | None, num_ctx: int, gpu_key: str) -> tuple[Any, Any, Any, Any, str]:
        tag = (tag or "").strip()
        if not TAG_RE.fullmatch(tag):
            raise gr.Error("Enter an Ollama model tag, such as llama3.2:3b or qwen3:8b.")
        return await use_selected(tag, num_ctx, gpu_key)

    for trigger in (ui.guide_tag_load.click, ui.guide_tag.submit):
        trigger(use_tag, [ui.guide_tag, ui.guide_ctx, ui.guide_gpu], to_chat).success(
            ui.load_model_fn, [ui.model, ui.num_ctx], ui.pull_status)

    async def run_speed(model: str):
        """Tests the model loaded on the GPU, not the table's selection (which may not be downloaded)."""
        if not ctrl.runtime.ready:
            raise gr.Error("Start the GPU and load the model first.")
        loaded = ctrl.metrics.loaded_models if ctrl.metrics else ()  # what Ollama has in memory now
        tag = (loaded[0] if loaded else None) or ctrl.runtime.model or (model or "").strip() \
            or ctrl.settings.default_model
        shown = views.safe_md(tag)
        yield f"Testing **{shown}** for 10 seconds..."
        try:
            result = await speed_test(ctrl, tag)
        except BackendError as exc:
            yield f"⚠ {views.safe_md(str(exc))}"
            return
        yield views.safe_md(result.summary())

    ui.guide_speed.click(run_speed, ui.model, ui.guide_speed_md).then(
        refresh_cards, ui.guide_gpu, [ui.guide_cards, ui.guide_speeds])
