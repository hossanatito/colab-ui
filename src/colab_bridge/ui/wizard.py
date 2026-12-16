"""Setup tab: connect a Google account with gcloud, one visible step at a time (plan §3.1)."""

from __future__ import annotations

import html
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr

from ..auth.gcloud_wizard import GcloudWizard, adc_path, new_project_id, read_adc
from ..config import BackendKind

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
    adc = read_adc()
    lines = []
    if ctrl.settings.backend != BackendKind.COLAB:
        lines.append(f"ℹ The app is using the **{ctrl.settings.backend.value}** backend, which doesn't need a "
                     "Google account. This setup is for the real Colab GPU.")
    lines.append(f"- {'✅' if wiz.gcloud else '❌'} Google Cloud CLI: "
                 f"{'found' if wiz.gcloud else 'not installed (step 1 installs it)'}")
    lines.append(f"- {'✅' if account else '❌'} Signed in to gcloud: {html.escape(account) if account else 'no'}")
    lines.append(f"- {'✅' if project else '❌'} Project: {f'`{project}`' if project else 'none yet'}")
    lines.append(f"- {'✅' if adc.usable else '❌'} App access approved: "
                 f"{'yes' if adc.usable else 'no'}{' (quota project ' + adc.quota_project + ')' if adc.quota_project else ''}")
    if adc.usable and adc.quota_project:
        lines.append("\n**All set.** Pick a GPU in the sidebar and press Start.")
    return "\n".join(lines)


def needs_setup(ctrl: AppController) -> bool:
    return ctrl.settings.backend == BackendKind.COLAB and not read_adc().usable


def build(ctrl: AppController, ui: SimpleNamespace) -> None:
    ui.wiz = GcloudWizard()
    gr.Markdown("## Connect your Google account")
    ui.wiz_status = gr.Markdown("Checking...")
    with gr.Row():
        ui.wiz_project = gr.Textbox(label="Google Cloud project for the app", value=new_project_id(), scale=3,
                                    info="A new free project is created unless you tick 'use existing'.")
        ui.wiz_existing = gr.Checkbox(label="Use an existing project", value=False, scale=1)
    ui.wiz_step = gr.Radio(label="Steps", choices=[], type="value")
    ui.wiz_cmd = gr.Markdown("", elem_classes="cb-step")
    with gr.Row():
        ui.wiz_run = gr.Button("Run this step", variant="primary")
        ui.wiz_check = gr.Button("Check again")
    ui.wiz_out = gr.Code(label="Output", language=None, interactive=False, lines=10, max_lines=20)
    with gr.Accordion("Security notes", open=False):
        gr.Markdown(SECURITY_NOTE)
    with gr.Accordion("Sign out", open=False):
        gr.Markdown("Revokes this app's Google access and deletes the credential from this PC "
                    f"(`{adc_path()}`). The GPU is released first.")
        ui.wiz_signout = gr.Button("Sign out and revoke", variant="stop", size="sm")


def wire(ctrl: AppController, ui: SimpleNamespace) -> None:
    wiz: GcloudWizard = ui.wiz

    def steps_for(project: str, existing: bool):
        return wiz.steps(project.strip(), create_project=not existing)

    async def check(project: str, existing: bool) -> tuple[str, Any, Any, Any]:
        account = await wiz.current_account()
        current = await wiz.current_project()
        if current and not existing and project.startswith("colab-bridge-") and read_adc().quota_project == current:
            project, existing = current, True
        steps = steps_for(project, existing)
        done = _done_keys(account, current, project)
        choices = [(f"{i + 1}. {st.title}{'  ✓' if st.key in done else ''}", st.key) for i, st in enumerate(steps)]
        next_key = next((st.key for st in steps if st.key not in done), steps[-1].key if steps else None)
        return (status_md(wiz, account, current, ctrl), gr.update(choices=choices, value=next_key),
                gr.update(value=project), gr.update(value=existing))

    def _done_keys(account: str | None, current: str | None, project: str) -> set[str]:
        done = set()
        if wiz.gcloud:
            done.add("install")
        if account:
            done.add("login")
        if current == project:
            done.add("project")
        adc = read_adc()
        if adc.usable:
            done.add("adc")
            if adc.quota_project == project:
                done.update({"quota", "enable"})
        return done

    outs = [ui.wiz_status, ui.wiz_step, ui.wiz_project, ui.wiz_existing]
    ui.demo.load(check, [ui.wiz_project, ui.wiz_existing], outs)
    ui.wiz_check.click(check, [ui.wiz_project, ui.wiz_existing], outs)
    ui.tab_setup.select(check, [ui.wiz_project, ui.wiz_existing], outs)

    def describe(key: str, project: str, existing: bool) -> str:
        step = next((s for s in steps_for(project, existing) if s.key == key), None)
        if step is None:
            return ""
        browser = "\n\n🌐 This opens your web browser. Come back here when it says you're signed in." \
            if step.opens_browser else ""
        return f"**{step.title}.** {step.why}\n\nCommand:\n```\n{step.command_line()}\n```{browser}"

    for comp in (ui.wiz_step, ui.wiz_project, ui.wiz_existing):
        comp.change(describe, [ui.wiz_step, ui.wiz_project, ui.wiz_existing], ui.wiz_cmd)

    async def run(key: str, project: str, existing: bool):
        step = next((s for s in steps_for(project, existing) if s.key == key), None)
        if step is None:
            raise gr.Error("Choose a step first.")
        out = [f"> {step.command_line()}"]
        yield "\n".join(out)
        async for line in wiz.run(step):
            out.append(line)
            yield "\n".join(out[-400:])

    ui.wiz_run.click(run, [ui.wiz_step, ui.wiz_project, ui.wiz_existing], ui.wiz_out).then(
        check, [ui.wiz_project, ui.wiz_existing], outs)

    async def signout():
        if ctrl.runtime.handle is not None:
            await ctrl.stop_runtime("sign out")
        step = wiz.signout_step()
        out = [f"> {step.command_line()}"]
        async for line in wiz.run(step):
            out.append(line)
            yield "\n".join(out)

    ui.wiz_signout.click(signout, None, ui.wiz_out).then(check, [ui.wiz_project, ui.wiz_existing], outs)
