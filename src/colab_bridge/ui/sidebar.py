"""The left rail: brand, New chat, page menu, and the GPU card (start and stop).

Also builds the GPU protections, which the Setup page shows, and wires GPU, model and protection controls
wherever they sit.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr

from .. import APP_TITLE
from ..backends.base import BackendError
from ..runtime.state import RuntimeState as S
from . import views

if TYPE_CHECKING:
    from ..controller import AppController

IDLE_CHOICES = [("15 min", 15), ("30 min", 30), ("60 min", 60), ("Off", 0)]
WAIT_CHOICES = [("3 min", 3), ("15 min", 15), ("30 min", 30), ("2 hours", 120), ("Until I stop", 0)]
PAGES = [("Chat", "chat"), ("GPUs & Models", "guide"), ("API & Logs", "logs"), ("Health", "health"),
         ("Setup", "setup")]
BRAND_HTML = (f'<div class="cb-brand">{views.brand_svg()}<span class="cb-brand-name">{APP_TITLE}</span></div>')
GPU_HEAD_HTML = ('<div class="cb-gpu-head"><b>Colab GPU</b><span>Starts in 2 to 4 minutes. Released when you '
                 'stop it, go idle or quit.</span></div>')


def _accel_value(ctrl: AppController) -> str:
    return ctrl.settings.accelerator


def auto_label(ctrl: AppController) -> str:
    """Dropdown label for Auto, naming whichever GPU it tries first."""
    first = next((a for a in ctrl.settings.auto_preference if a), None)
    return f"Auto ({first} first)" if first else "Auto"


def build(ctrl: AppController, ui: SimpleNamespace, page: str) -> None:
    """The rail's panels. Call inside the rail column."""
    with gr.Column(elem_classes="cb-panel"):
        gr.HTML(BRAND_HTML)
        ui.new_chat = gr.Button("New chat", variant="primary", size="md", elem_id="cb-new-chat")
    with gr.Column(elem_classes="cb-panel"):
        ui.nav = gr.Radio(choices=PAGES, value=page, show_label=False, container=False, elem_id="cb-nav",
                          label="Page")
    with gr.Column(elem_classes=["cb-panel", "cb-gpu"]):
        gr.HTML(GPU_HEAD_HTML)
        # Hidden while a GPU runs (button_states): it can't be changed then, and the top bar names the card.
        ui.accel = gr.Dropdown(label="GPU", show_label=False, choices=[(auto_label(ctrl), "auto")],
                               value=_accel_value(ctrl), interactive=True, container=False,
                               filterable=False)
        # One of the two shows at a time (button_states): one clear action for the GPU's state.
        ui.start_btn = gr.Button("Start GPU", variant="primary", size="md", elem_classes="cb-ink")
        ui.stop_btn = gr.Button("Stop & release GPU", variant="stop", size="md", visible=False)
        ui.cancel_btn = gr.Button("Stop waiting", size="sm", visible=False)


def build_protections(ctrl: AppController, ui: SimpleNamespace) -> None:
    """Spending guards (shown on the Setup page)."""
    s = ctrl.settings
    ui.auto_start = gr.Checkbox(label="Start the GPU when an app sends a request", value=s.auto_start_on_request)
    ui.stop_on_sleep = gr.Checkbox(label="Stop the GPU when this PC sleeps", value=s.stop_on_sleep)
    ui.high_ram = gr.Checkbox(label="Use high-RAM machines (T4, A100)", value=s.high_ram,
                              info="More system memory for a few more units an hour. Helps only with models "
                                   "too big for the GPU. Applies from the next start.")
    ui.idle = gr.Radio(label="Stop when idle for", choices=IDLE_CHOICES, value=s.idle_timeout_minutes
                       if s.idle_timeout_minutes in (15, 30, 60, 0) else 30, elem_classes="cb-seg")
    ui.queue_wait = gr.Radio(label="When every GPU is taken, keep trying for", choices=WAIT_CHOICES,
                             value=_wait_value(s.queue_wait_minutes), elem_classes="cb-seg",
                             info="Waiting costs nothing: units are only spent once Colab assigns a machine.")
    ui.max_rate = gr.Number(label="Auto: skip GPUs costing more than this many units an hour (0 = any)",
                            value=s.auto_max_units_per_hour or 0, minimum=0, precision=1)
    with gr.Row():
        ui.cap = gr.Number(label="Stop after this many units per session (0 = no limit)",
                           value=s.session_unit_cap, minimum=0, precision=1)
        ui.floor = gr.Number(label="Don't start below this balance (units)", value=s.min_balance_units,
                             minimum=0, precision=1)
    ui.settings_msg = gr.Markdown("", elem_classes="cb-status")


def _wait_value(minutes: int) -> int:
    return minutes if minutes in {v for _, v in WAIT_CHOICES} else 30


async def accelerator_choices(ctrl: AppController) -> tuple[list[tuple[str, str]], str]:
    """The GPU dropdown: Auto, then each eligible GPU type in catalog order; and the value to select."""
    opts = await ctrl.accelerator_options()
    order = {k: i for i, k in enumerate(ctrl.catalog.gpus)}
    eligible = sorted((o for o in opts if o.eligible and o.accelerator != "NONE"),
                      key=lambda o: (order.get(o.accelerator, len(order)), o.accelerator))
    choices = [(auto_label(ctrl), "auto")]
    for o in eligible:
        tier = ctrl.catalog.gpu(o.accelerator)
        label = views.gpu_choice_label(tier) if tier else o.accelerator
        choices.append((label, o.accelerator))
    value = ctrl.settings.accelerator if any(c[1] == ctrl.settings.accelerator for c in choices) else "auto"
    return choices, value


def wire(ctrl: AppController, ui: SimpleNamespace) -> None:
    async def load_accelerators() -> Any:
        choices, value = await accelerator_choices(ctrl)
        return gr.update(choices=choices, value=value)

    ui.load_accelerators = load_accelerators  # the Setup tab reloads the list after a sign-in
    ui.demo.load(load_accelerators, outputs=ui.accel)

    def presets_for(value: str) -> Any:
        return gr.update(choices=views.preset_choices(ctrl, ctrl.gpu_variant(value)))

    def guide_key_for(value: str) -> Any:
        v = ctrl.gpu_variant(value)
        for key, _tier, var in views.variant_columns(ctrl):
            if var == v:
                return gr.update(value=key)
        return gr.update()

    def on_accel(value: str) -> tuple[Any, Any]:
        if value:  # only a choice the user made is saved: a list refilled while signed out mustn't overwrite it
            ctrl.update_settings(accelerator=value)
        return presets_for(value), guide_key_for(value)

    ui.accel.input(on_accel, ui.accel, [ui.model, ui.guide_gpu])
    ui.accel.change(presets_for, ui.accel, ui.model)

    async def start(accel: str, model: str, num_ctx: int | None) -> None:
        try:
            ctrl.launch_start(accel, model or None, _ctx(num_ctx))
        except BackendError as exc:
            raise views.err(exc) from None
        if model:
            ctrl.update_settings(default_model=model)
        gr.Info("Starting the GPU. This usually takes 2-4 minutes; the top bar shows progress.")

    ui.start_btn.click(start, [ui.accel, ui.model, ui.num_ctx], None)

    async def stop() -> None:
        if ctrl.runtime.handle is None and not ctrl.runtime.state.is_busy:
            gr.Info("The GPU is already off.")
            return
        ctrl.runtime.cancel_start()
        try:
            await ctrl.stop_runtime("user")
        except BackendError as exc:
            raise views.err(f"Couldn't release the GPU: {exc}. It will be retried; check colab.research.google.com "
                           "if this persists.") from None
        gr.Info("GPU released.")

    ui.stop_btn.click(stop, None, None)
    ui.cancel_btn.click(lambda: ctrl.runtime.cancel_start(), None, None)

    async def load_model(model: str, num_ctx: int | None = None):
        """Download ``model`` and load it with the chat's context length (``num_ctx``)."""
        model, num_ctx = (model or "").strip(), _ctx(num_ctx)
        if not model:
            raise gr.Error("Choose a model first.")
        ctrl.update_settings(default_model=model)
        if not ctrl.runtime.ready:
            if ctrl.runtime.handle is None and not ctrl.runtime.state.is_busy:
                try:
                    ctrl.launch_start(ctrl.settings.accelerator, model, num_ctx)
                except BackendError as exc:
                    raise views.err(exc) from None
                yield f"Starting the GPU, then downloading **{views.safe_md(model)}**..."
            else:
                yield "The GPU is busy; try again when it's Ready."
            return
        shown = views.safe_md(model)
        yield f"Downloading **{shown}**..."
        try:
            async for p in ctrl.pull_model(model, num_ctx):
                if p.get("total"):
                    pct = 100 * p.get("completed", 0) / p["total"]
                    yield f"Downloading **{shown}**: {pct:.0f}% of {views.fmt_gb(p['total'])}"
                elif p.get("status"):
                    yield f"**{shown}**: {views.safe_md(str(p['status']))}"
        except BackendError as exc:
            yield f"⚠ {views.safe_md(str(exc))}"
            return
        yield f"**{shown}** is ready" + (f", with a {views.context_label(num_ctx)} context." if num_ctx else ".")

    ui.load_model_fn = load_model
    ui.load_btn.click(load_model, [ui.model, ui.num_ctx], ui.pull_status)

    # ---- protections: each control saves its own setting
    def saver(name: str, convert=lambda v: v):
        def save(value: Any) -> str:
            try:
                ctrl.update_settings(**{name: convert(value)})
            except ValueError as exc:
                return f"⚠ {exc}"
            return "Saved."
        return save

    # .input, not .change: the page-load refresh below sets these too, and that isn't a change to save.
    ui.auto_start.input(saver("auto_start_on_request", bool), ui.auto_start, ui.settings_msg)
    ui.idle.input(saver("idle_timeout_minutes", int), ui.idle, ui.settings_msg)
    ui.stop_on_sleep.input(saver("stop_on_sleep", bool), ui.stop_on_sleep, ui.settings_msg)
    ui.high_ram.input(saver("high_ram", bool), ui.high_ram, ui.settings_msg)
    ui.queue_wait.input(saver("queue_wait_minutes", int), ui.queue_wait, ui.settings_msg)
    ui.max_rate.input(saver("auto_max_units_per_hour", lambda v: float(v) if v else None), ui.max_rate,
                      ui.settings_msg)
    ui.cap.input(saver("session_unit_cap", lambda v: float(v) if v else None), ui.cap, ui.settings_msg)
    ui.floor.input(saver("min_balance_units", lambda v: float(v or 0)), ui.floor, ui.settings_msg)

    def current_protections() -> tuple[Any, ...]:
        """Built once at server start: re-read on every page load, so a reload shows what's saved."""
        s = ctrl.settings
        idle = s.idle_timeout_minutes if s.idle_timeout_minutes in (15, 30, 60, 0) else 30
        return (s.auto_start_on_request, s.stop_on_sleep, s.high_ram, idle, _wait_value(s.queue_wait_minutes),
                s.auto_max_units_per_hour or 0, s.session_unit_cap, s.min_balance_units)

    ui.demo.load(current_protections, None,
                 [ui.auto_start, ui.stop_on_sleep, ui.high_ram, ui.idle, ui.queue_wait, ui.max_rate, ui.cap,
                  ui.floor])


def button_states(ctrl: AppController) -> tuple[Any, Any, Any, Any, Any]:
    """(start, stop, cancel, GPU picker, load model) updates: only what the GPU's state lets you use."""
    st = ctrl.runtime.state
    running = ctrl.runtime.handle is not None
    starting = st.is_busy or st is S.PULLING
    idle = not running and not starting
    return (gr.update(visible=idle, interactive=idle),
            gr.update(visible=not idle, interactive=st is not S.STOPPING),
            gr.update(visible=st is S.QUEUED),
            gr.update(visible=idle),
            gr.update(visible=st is S.READY))


def _ctx(num_ctx: Any) -> int | None:
    """The context length a dropdown sent, as tokens (None: Ollama's default)."""
    try:
        return int(num_ctx) or None
    except (TypeError, ValueError):
        return None
