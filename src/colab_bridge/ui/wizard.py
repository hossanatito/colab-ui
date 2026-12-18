"""Setup page: connect a Google account with gcloud, one visible step at a time (plan §3.1), and the GPU
protections."""

from __future__ import annotations

import asyncio
import html
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr

from ..auth.gcloud_wizard import GcloudWizard, adc_path, new_project_id, read_adc
from ..config import BackendKind
from ..drive_cache import CacheStatus, DriveCache
from . import sidebar, views
from .theme import ask_js

if TYPE_CHECKING:
    from ..controller import AppController

SECURITY_NOTE = """
**What this does to your PC, plainly:**

- Every step is a normal command of Google's own `gcloud` tool, shown before it runs. You sign in on Google's
  page in your browser; this app never sees your password.
- `gcloud` keeps a sign-in token in `%APPDATA%\\gcloud\\`. Like any `gcloud` install, other programs running
  as your Windows user could read it. The token's permission covers your Google Cloud projects in general.
- This app only uses it to create tokens limited to **Colab + your email address**, and anything sent to the
  Colab machine expires within an hour.
- **Sign out** below revokes the app's access at Google and deletes the token.
- This avoids the alternative "own OAuth client" setup, whose sign-in expires every 7 days.
"""


def status_md(wiz: GcloudWizard, account: str | None, project: str | None, ctrl: AppController) -> str:
    """The checklist at the top of the Setup tab, as HTML."""
    adc = read_adc()
    E = html.escape

    def row(ok: bool, text: str) -> str:
        mark = '<span class="cb-mark yes">&#10003;</span>' if ok else '<span class="cb-mark no"></span>'
        return f"<li>{mark}<span>{text}</span></li>"

    parts = []
    if ctrl.settings.backend != BackendKind.COLAB:
        parts.append(f'<div class="cb-callout">The app is using the <b>{E(ctrl.settings.backend.value)}</b> backend, '
                     "which doesn't need a Google account. This setup is for the real Colab GPU.</div>")
    quota = f" (quota project <code>{E(adc.quota_project)}</code>)" if adc.quota_project else ""
    parts.append('<ul class="cb-checks">'
                 + row(bool(wiz.gcloud), "Google Cloud CLI " + ("installed" if wiz.gcloud else
                                                                 "not installed (the first step installs it)"))
                 + row(bool(account), f"Signed in to gcloud as {E(account)}" if account else "Not signed in to gcloud")
                 + row(bool(project), f"Project <code>{E(project)}</code>" if project else "No project yet")
                 + row(adc.usable, ("App access approved" + quota) if adc.usable else "App access not approved yet")
                 + "</ul>")
    if adc.usable and adc.quota_project:
        parts.append('<div class="cb-callout cb-callout-ok"><b>All set.</b> Pick a GPU in the Colab GPU card and '
                     "press Start GPU.</div>")
    return "".join(parts)


def needs_setup(ctrl: AppController) -> bool:
    return ctrl.settings.backend == BackendKind.COLAB and not read_adc().usable


def build(ctrl: AppController, ui: SimpleNamespace) -> None:
    ui.wiz = GcloudWizard()
    with gr.Column(elem_classes="cb-panel"):
        gr.HTML('<p class="cb-h">Connect your Google account</p><p class="cb-sub">The Colab GPU runs on your '
                "Google AI Pro plan. Each step runs one command of Google's own gcloud tool.</p>")
        ui.wiz_status = gr.HTML("Checking...")
        with gr.Row(equal_height=False) as ui.wiz_steps_row:  # hidden once everything is done
            with gr.Column(scale=1, min_width=240):
                ui.wiz_step = gr.Radio(label="Steps", choices=[], type="value", elem_classes=["cb-list", "cb-steps"])
            with gr.Column(scale=2):
                ui.wiz_cmd = gr.Markdown("", elem_classes="cb-step")
                with gr.Row():
                    ui.wiz_run = gr.Button("Run this step", variant="primary", scale=0, min_width=160)
                    ui.wiz_check = gr.Button("Check again", scale=0, min_width=140)
                ui.wiz_out = gr.Code(label="Output", language=None, interactive=False, lines=8, max_lines=20,
                                     visible=False)  # shown once a step runs
        with gr.Accordion("Google Cloud project", open=False):
            with gr.Row():
                ui.wiz_project = gr.Textbox(label="Project for the app", value=new_project_id(), scale=3,
                                            info="A new free project is created unless you tick 'use existing'.")
                ui.wiz_existing = gr.Checkbox(label="Use an existing project", value=False, scale=1)
        with gr.Accordion("Security notes", open=False):
            gr.Markdown(SECURITY_NOTE)
        with gr.Accordion("Sign out", open=False):
            gr.Markdown("Revokes this app's Google access and deletes the credential from this PC "
                        f"(`{adc_path()}`). The GPU is released first.")
            ui.wiz_signout = gr.Button("Sign out and revoke", variant="stop", size="sm")
    with gr.Column(elem_classes="cb-panel"):
        gr.HTML('<p class="cb-h">Model cache on Google Drive</p><p class="cb-sub">A fresh GPU machine copies '
                "models from your Drive instead of downloading them again from the internet.</p>")
        ui.drive_cache = gr.Checkbox(
            label="Keep downloaded models on Google Drive", value=ctrl.settings.drive_cache,
            info="Uses your Drive storage: a 27B model takes about 17 GB, and free accounts have 15 GB. Turning it "
                 "on adds two steps above. The app can only see the files it creates there.")
        ui.cache_status = gr.HTML("")
        with gr.Row():
            ui.cache_check = gr.Button("Check the cache", size="sm", scale=0, min_width=150)
            ui.cache_clear = gr.Button("Empty the cache", size="sm", variant="stop", scale=0, min_width=150)
            ui.cache_ok = gr.Checkbox(value=False, visible=False)  # the confirm dialog's answer
            ui.signout_ok = gr.Checkbox(value=False, visible=False)
    with gr.Column(elem_classes="cb-panel"):
        gr.HTML('<p class="cb-h">GPU protections</p><p class="cb-sub">Guards on compute units. Each change '
                "saves at once.</p>")
        sidebar.build_protections(ctrl, ui)


def wire(ctrl: AppController, ui: SimpleNamespace) -> None:
    wiz: GcloudWizard = ui.wiz

    def steps_for(project: str, existing: bool):
        try:
            return wiz.steps(project.strip(), create_project=not existing, drive=ctrl.settings.drive_cache)
        except ValueError as exc:
            raise views.err(exc) from exc

    def cache() -> DriveCache | None:
        creds = getattr(ctrl.backend, "creds", None)  # only the Colab backend has a Google sign-in
        return DriveCache(creds) if creds is not None and hasattr(creds, "drive_token") else None

    async def cache_state() -> CacheStatus | None:
        dc = cache()
        if not ctrl.settings.drive_cache or dc is None or not read_adc().usable:
            return None
        return await dc.status()

    async def check(project: str, existing: bool) -> tuple[str, Any, Any, Any, Any]:
        account, current = await asyncio.gather(wiz.current_account(), wiz.current_project())
        if current and not existing and project.startswith(("gc-labs-", "colab-bridge-")) and read_adc().quota_project == current:
            project, existing = current, True
        steps = steps_for(project, existing)
        done = _done_keys(account, current, project, await cache_state())
        next_key = next((st.key for st in steps if st.key not in done), steps[-1].key if steps else None)
        choices = [(f"{i + 1}. {st.title}" + ("\nDone" if st.key in done else "\nNext" if st.key == next_key else ""),
                    st.key) for i, st in enumerate(steps)]
        complete = bool(steps) and all(st.key in done for st in steps)
        return (status_md(wiz, account, current, ctrl), gr.update(choices=choices, value=next_key),
                gr.update(value=project), gr.update(value=existing), gr.update(visible=not complete))

    def _done_keys(account: str | None, current: str | None, project: str, drive: CacheStatus | None) -> set[str]:
        done = set()
        if wiz.gcloud:
            done.add("install")
        if account:
            done.add("login")
        if current == project:
            done.add("project")
        adc = read_adc()
        drive_ok = drive is not None and drive.state in ("ok", "empty")
        if adc.usable and (not ctrl.settings.drive_cache or drive_ok or (drive and drive.state == "api-off")):
            done.add("adc")  # with the cache on, the sign-in must include Drive too
        if adc.usable and adc.quota_project == project:
            done.update({"quota", "enable"})
        if drive_ok:
            done.add("drive_api")
        return done

    outs = [ui.wiz_status, ui.wiz_step, ui.wiz_project, ui.wiz_existing, ui.wiz_steps_row]

    async def gpus_after_sign_in() -> Any:
        """Reload the GPU card's list if the Google sign-in changed (here or in a terminal)."""
        if await ctrl.refresh_sign_in():
            return await ui.load_accelerators()
        return gr.update()

    if getattr(ui, "page", "setup") == "setup":  # elsewhere, opening Setup runs the check (gcloud is slow)
        ui.demo.load(check, [ui.wiz_project, ui.wiz_existing], outs)
    ui.wiz_check.click(check, [ui.wiz_project, ui.wiz_existing], outs).then(gpus_after_sign_in, None, ui.accel)
    ui.tab_setup.select(check, [ui.wiz_project, ui.wiz_existing], outs).then(gpus_after_sign_in, None, ui.accel)

    def describe(key: str, project: str, existing: bool) -> str:
        step = next((s for s in steps_for(project, existing) if s.key == key), None)
        if step is None:
            return ""
        browser = "\n\nThis opens your web browser. Come back here when it says you're signed in." \
            if step.opens_browser else ""
        return f"### {step.title}\n{step.why}\n\n```\n{step.command_line()}\n```{browser}"

    for comp in (ui.wiz_step, ui.wiz_project, ui.wiz_existing):
        comp.change(describe, [ui.wiz_step, ui.wiz_project, ui.wiz_existing], ui.wiz_cmd)

    async def run(key: str, project: str, existing: bool):
        step = next((s for s in steps_for(project, existing) if s.key == key), None)
        if step is None:
            raise gr.Error("Choose a step first.")
        out = [f"> {step.command_line()}"]
        yield gr.update(value="\n".join(out), visible=True)
        async for line in wiz.run(step):
            out.append(line)
            yield gr.update(value="\n".join(out[-400:]), visible=True)

    ui.wiz_run.click(run, [ui.wiz_step, ui.wiz_project, ui.wiz_existing], ui.wiz_out).then(
        check, [ui.wiz_project, ui.wiz_existing], outs).then(gpus_after_sign_in, None, ui.accel)

    async def show_cache() -> str:
        if ctrl.settings.backend != BackendKind.COLAB:
            return views.cache_status_html(None, "The model cache works with the Colab GPU only.")
        if not ctrl.settings.drive_cache:
            return views.cache_status_html(None, "Off. Models are downloaded from the internet on every new GPU.")
        if not read_adc().usable:
            return views.cache_status_html(None, "Finish connecting your Google account above first.")
        return views.cache_status_html(await cache_state())

    async def toggle_cache(on: bool) -> str:
        ctrl.update_settings(drive_cache=bool(on))
        return await show_cache()

    async def empty_cache(ok: bool) -> str:
        dc = cache()
        if not ok or dc is None:
            return await show_cache()
        try:
            await dc.clear()
        except Exception as exc:
            raise views.err(f"Couldn't empty the cache: {exc}") from None
        gr.Info("Emptied the model cache on your Drive.")
        return await show_cache()

    ui.drive_cache.input(toggle_cache, ui.drive_cache, ui.cache_status).then(
        check, [ui.wiz_project, ui.wiz_existing], outs)
    ui.cache_check.click(show_cache, None, ui.cache_status)
    ui.cache_clear.click(empty_cache, ui.cache_ok, ui.cache_status, show_progress="hidden",
                         js=ask_js("ok", json.dumps("Empty the model cache?"),
                                   json.dumps("Every model in the cache on your Drive is deleted. New GPUs download "
                                              "them from the internet again."), json.dumps("Empty the cache")))
    ui.tab_setup.select(show_cache, None, ui.cache_status)
    ui.demo.load(lambda: ctrl.settings.drive_cache, None, ui.drive_cache)

    async def signout(ok: bool):
        if not ok:
            return
        if ctrl.runtime.handle is not None:
            await ctrl.stop_runtime("sign out")
        step = wiz.signout_step()
        out = [f"> {step.command_line()}"]
        async for line in wiz.run(step):
            out.append(line)
            yield gr.update(value="\n".join(out), visible=True)

    ui.wiz_signout.click(
        signout, ui.signout_ok, ui.wiz_out, show_progress="hidden",
        js=ask_js("ok", json.dumps("Sign out and revoke?"),
                  json.dumps("The GPU is released if it's running, and the app's Google sign-in is cancelled with "
                             "Google. To use the Colab GPU again, run the setup steps again."),
                  json.dumps("Sign out"))).then(check, [ui.wiz_project, ui.wiz_existing], outs).then(
        gpus_after_sign_in, None, ui.accel)
