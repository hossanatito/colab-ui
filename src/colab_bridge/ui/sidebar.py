"""Sidebar: GPU start/stop, model, local API details, protections."""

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
BRAND_HTML = ('<div class="cb-brand"><span class="cb-mark-logo" aria-hidden="true"></span>'
              f'<span class="cb-brand-name">{APP_TITLE}</span></div>')


def _accel_value(ctrl: AppController) -> str:
    return ctrl.settings.accelerator


def build(ctrl: AppController, ui: SimpleNamespace) -> None:
    s = ctrl.settings
    with gr.Sidebar(width=350, open=True):
        gr.HTML(BRAND_HTML)
        # Hidden while a GPU runs (button_states): it can't be changed then, and the header names the card.
        ui.accel = gr.Dropdown(label="GPU", choices=[("Auto (best available)", "auto")],
                               value=_accel_value(ctrl), interactive=True)
        # One of the two shows at a time (button_states): one clear action for the GPU's state.
        ui.start_btn = gr.Button("Start GPU", variant="primary", size="md")
        ui.stop_btn = gr.Button("Stop & release GPU", variant="stop", size="md", visible=False)
        ui.cancel_btn = gr.Button("Stop waiting", size="sm", visible=False)

        ui.model = gr.Dropdown(label="Model", choices=views.preset_choices(ctrl, ctrl.gpu_variant()),
                               value=s.default_model, allow_custom_value=True, interactive=True,
                               info="Models that fit this GPU. Or type any Ollama tag.")
        ui.load_btn = gr.Button("Load model", size="md", visible=False)  # once the GPU is ready
        ui.pull_status = gr.Markdown("", elem_classes="cb-status")

        with gr.Accordion("Local API", open=False):
            url = ctrl.proxy_url or f"http://127.0.0.1:{s.proxy_port}"
            ui.api_url = gr.Textbox(label="Ollama URL", value=url, interactive=False, buttons=["copy"])
            ui.api_v1 = gr.Textbox(label="OpenAI-compatible URL", value=f"{url}/v1", interactive=False,
                                   buttons=["copy"])
            ui.api_key = gr.Textbox(label="API key", value=ctrl.api_key, type="password", interactive=False,
                                    buttons=["copy"], visible=s.require_api_key)
            with gr.Row():
                ui.show_key = gr.Checkbox(label="Show key", value=False, visible=s.require_api_key)
                ui.rotate_key = gr.Button("New key", size="sm", visible=s.require_api_key)
            with gr.Accordion("Advanced", open=False, elem_classes="cb-nested"):
                ui.require_key = gr.Checkbox(label="Require API key", value=s.require_api_key,
                                             info="Turn off only for clients that can't send one. Any program on "
                                                  "this PC can then use your GPU.")
                ui.origins = gr.Textbox(label="Allowed browser origins", value=", ".join(s.allowed_origins),
                                        placeholder="e.g. http://localhost:3000",
                                        info="Web pages that may call the local API from your browser. Apps "
                                             "that aren't web pages don't need this.")

        with gr.Accordion("Protections", open=False):
            ui.auto_start = gr.Checkbox(label="Start the GPU when an app sends a request",
                                        value=s.auto_start_on_request)
            ui.idle = gr.Radio(label="Stop when idle for", choices=IDLE_CHOICES, value=s.idle_timeout_minutes
                               if s.idle_timeout_minutes in (15, 30, 60, 0) else 30, elem_classes="cb-seg")
            ui.stop_on_sleep = gr.Checkbox(label="Stop the GPU when this PC sleeps", value=s.stop_on_sleep)
            ui.cap = gr.Number(label="Stop after this many units per session (0 = no limit)",
                               value=s.session_unit_cap, minimum=0, precision=1)
            ui.floor = gr.Number(label="Don't start below this balance (units)", value=s.min_balance_units,
                                 minimum=0, precision=1)
            ui.settings_msg = gr.Markdown("", elem_classes="cb-status")


async def accelerator_choices(ctrl: AppController) -> tuple[list[tuple[str, str]], str]:
    """The GPU dropdown: Auto, then each GPU type the account can use; and the value to select."""
    opts = await ctrl.accelerator_options()
    choices = [("Auto (best available)", "auto")]
    for o in opts:
        if o.eligible and o.accelerator != "NONE":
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

    async def on_accel(value: str) -> Any:
        if value:
            ctrl.update_settings(accelerator=value)
        return gr.update(choices=views.preset_choices(ctrl, ctrl.gpu_variant(value)))

    ui.accel.change(on_accel, ui.accel, ui.model)

    async def start(accel: str, model: str) -> None:
        try:
            ctrl.launch_start(accel, model or None)
        except BackendError as exc:
            raise gr.Error(str(exc)) from None
        if model:
            ctrl.update_settings(default_model=model)
        gr.Info("Starting the GPU. This usually takes 2-4 minutes; the status bar shows progress.")

    ui.start_btn.click(start, [ui.accel, ui.model], None)

    async def stop() -> None:
        if ctrl.runtime.handle is None and not ctrl.runtime.state.is_busy:
            gr.Info("The GPU is already off.")
            return
        ctrl.runtime.cancel_start()
        try:
            await ctrl.stop_runtime("user")
        except BackendError as exc:
            raise gr.Error(f"Couldn't release the GPU: {exc}. It will be retried; check colab.research.google.com "
                           "if this persists.") from None
        gr.Info("GPU released.")

    ui.stop_btn.click(stop, None, None)
    ui.cancel_btn.click(lambda: ctrl.runtime.cancel_start(), None, None)

    async def load_model(model: str):
        model = (model or "").strip()
        if not model:
            raise gr.Error("Choose or type a model first.")
        ctrl.update_settings(default_model=model)
        if not ctrl.runtime.ready:
            if ctrl.runtime.handle is None and not ctrl.runtime.state.is_busy:
                try:
                    ctrl.launch_start(ctrl.settings.accelerator, model)
                except BackendError as exc:
                    raise gr.Error(str(exc)) from None
                yield f"Starting the GPU, then downloading **{model}**..."
            else:
                yield "The GPU is busy; try again when it's Ready."
            return
        yield f"Downloading **{model}**..."
        try:
            async for p in ctrl.pull_model(model):
                if p.get("total"):
                    pct = 100 * p.get("completed", 0) / p["total"]
                    yield f"Downloading **{model}**: {pct:.0f}% of {views.fmt_gb(p['total'])}"
                elif p.get("status"):
                    yield f"**{model}**: {p['status']}"
        except BackendError as exc:
            yield f"⚠ {exc}"
            return
        yield f"**{model}** is ready."

    ui.load_model_fn = load_model
    ui.load_btn.click(load_model, ui.model, ui.pull_status)

    # ---- local API
    ui.show_key.change(lambda show: gr.update(type="text" if show else "password"), ui.show_key, ui.api_key)

    def rotate() -> Any:
        key = ctrl.rotate_api_key()
        gr.Info("New API key created. Update it in your apps; the old one no longer works.")
        return gr.update(value=key)

    ui.rotate_key.click(rotate, None, ui.api_key)

    def require_key(on: bool):
        ctrl.update_settings(require_api_key=bool(on))
        if not on:
            gr.Warning("API key turned off: any program on this PC can now use your GPU through the local API.")
        vis = gr.update(visible=bool(on))
        return vis, vis, vis

    ui.require_key.change(require_key, ui.require_key, [ui.api_key, ui.show_key, ui.rotate_key])

    def save_origins(text: str) -> None:
        origins = [o.strip().rstrip("/") for o in (text or "").replace("\n", ",").split(",") if o.strip()]
        bad = [o for o in origins if not o.startswith(("http://", "https://"))]
        if bad:
            raise gr.Error(f"Origins look like http://host:port; not valid: {', '.join(bad)}")
        ctrl.update_settings(allowed_origins=origins)
        gr.Info("Allowed origins saved.")

    ui.origins.blur(save_origins, ui.origins, None)
    ui.origins.submit(save_origins, ui.origins, None)

    # ---- protections: each control saves its own setting
    def saver(name: str, convert=lambda v: v):
        def save(value: Any) -> str:
            try:
                ctrl.update_settings(**{name: convert(value)})
            except ValueError as exc:
                return f"⚠ {exc}"
            return "Saved."
        return save

    ui.auto_start.change(saver("auto_start_on_request", bool), ui.auto_start, ui.settings_msg)
    ui.idle.change(saver("idle_timeout_minutes", int), ui.idle, ui.settings_msg)
    ui.stop_on_sleep.change(saver("stop_on_sleep", bool), ui.stop_on_sleep, ui.settings_msg)
    ui.cap.change(saver("session_unit_cap", lambda v: float(v) if v else None), ui.cap, ui.settings_msg)
    ui.floor.change(saver("min_balance_units", lambda v: float(v or 0)), ui.floor, ui.settings_msg)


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
