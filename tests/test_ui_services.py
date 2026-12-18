"""Speed test, settings, the gcloud wizard and the dashboard's display functions (no browser)."""

import json

import pytest

from colab_bridge.auth.gcloud_wizard import GcloudWizard, read_adc
from colab_bridge.backends.base import BackendError, Balance, GpuMetrics
from colab_bridge.catalog.benchmark import speed_test
from colab_bridge.config import Settings
from colab_bridge.ui import views

# ---------------------------------------------------------------- controller services


async def test_speed_test_records_benchmark(make_ctrl):
    ctrl = make_ctrl()
    with pytest.raises(BackendError, match="Start the GPU"):
        await speed_test(ctrl, "qwen3:8b")
    await ctrl.start_runtime("A100")
    result = await speed_test(ctrl, "qwen3:8b", seconds=1)
    assert result.tok_per_s == 50.0 and "tokens/s" in result.summary()
    # A100 measurements are filed under the memory size actually assigned
    assert ctrl.store.best_measured() == {("qwen3:8b", "A100-40"): 50.0}


async def test_update_settings_validates_saves_and_keeps_object(make_ctrl):
    ctrl = make_ctrl()
    same = ctrl.settings
    ctrl.update_settings(idle_timeout_minutes=60, session_unit_cap=12.5)
    assert ctrl.settings is same and same.idle_timeout_minutes == 60
    assert Settings.load().session_unit_cap == 12.5
    with pytest.raises(ValueError):
        ctrl.update_settings(deadman_minutes=1)
    assert ctrl.settings.deadman_minutes == 10


async def test_gpu_variant_follows_running_card(make_ctrl):
    ctrl = make_ctrl()
    assert ctrl.gpu_variant("T4").gpu_name == "Tesla T4"
    assert ctrl.gpu_variant("auto").gpu_name == "NVIDIA L4"  # first preference
    await ctrl.start_runtime("G4")
    assert "RTX PRO 6000" in ctrl.gpu_variant("T4").gpu_name


async def test_launch_start_refuses_below_floor_at_once(make_ctrl):
    from colab_bridge.controller import BudgetRefused

    ctrl = make_ctrl()
    ctrl.balance = Balance(2.0, None, estimated=False)
    with pytest.raises(BudgetRefused):
        ctrl.launch_start()
    assert ctrl.runtime.handle is None


# ---------------------------------------------------------------- views


async def test_header_shows_state_gpu_and_units(make_ctrl):
    ctrl = make_ctrl()
    html = views.header_html(ctrl.snapshot(), auto_start=False)
    assert "GPU off" in html and "auto-start off" in html and "11434" not in html  # API details: API & Logs
    assert "VRAM" not in html and "Speed" not in html and "Balance" in html  # GPU figures hidden while off
    await ctrl.start_runtime("L4")
    ctrl.metrics = GpuMetrics("NVIDIA L4", 18.2, 22.5)
    ctrl.balance = Balance(150.0, 3.0, estimated=False)
    ctrl.last_tok_s = 12.3
    html = views.header_html(ctrl.snapshot(), auto_start=True)
    assert "Ready" in html and "NVIDIA L4" in html and "18.2 / 22 GB" in html and "12.3 tok/s" in html
    assert "Standard" in html  # strength grade next to the card
    assert "50 h left" in html


def test_header_escapes_detail():
    from colab_bridge.controller import Snapshot
    from colab_bridge.runtime.state import RuntimeState as S

    html = views.header_html(Snapshot(S.ERROR, "<script>x</script>"), auto_start=True)
    assert "<script>" not in html and "&lt;script&gt;" in html


async def test_presets_and_fit_table_follow_the_card(make_ctrl):
    ctrl = make_ctrl()
    t4 = ctrl.catalog.gpu("T4").smallest
    g4 = ctrl.catalog.gpu("G4").smallest
    t4_tags = {tag for _, tag in views.preset_choices(ctrl, t4)}
    g4_tags = {tag for _, tag in views.preset_choices(ctrl, g4)}
    assert "qwen3:8b" in t4_tags and "llama3.3:70b" not in t4_tags and "llama3.3:70b" in g4_tags
    headers, rows = views.fit_table(ctrl, t4, 8192)
    assert headers[3] == "Memory at 8k" and "Download" not in headers
    verdicts = [r[4] for r in rows]
    assert verdicts[0] == "Yes" and verdicts[-1] == "No (too big)"  # fitting models first


async def test_throughput_table_marks_measured_and_missing(make_ctrl):
    ctrl = make_ctrl()
    ctrl.store.add_benchmark(accelerator="L4", model="qwen3:8b", tok_per_s=31.5)
    headers, rows = views.throughput_table(ctrl)
    assert headers[:3] == ["Model", "Size", "T4"] and "A100-40" in headers and "A100-80" in headers
    row = next(r for r in rows if r[0] == "Qwen3 8B")
    assert "31.5 measured" in row[headers.index("L4")]
    big = next(r for r in rows if r[0].startswith("Llama 3.3"))
    assert big[headers.index("T4")] == "-"


async def test_gpu_cards_show_decimal_memory_and_eligibility(make_ctrl):
    ctrl = make_ctrl()
    ctrl.balance = Balance(100.0, None, estimated=False)
    html = views.gpu_cards_html(ctrl, {"L4", "T4"})
    assert "43 GB" in html and "86 GB" in html and "not on your plan" in html  # A100-40, A100-80 (decimal GB) and "50 h" in html
    assert "Very strong" in html and "Maximum" in html and 'aria-label="Strength 5 of 5"' in html
    assert 'title="NVIDIA L4"' in html  # full card name as a tooltip, not a line


def test_gpu_labels_name_their_strength(make_ctrl):
    ctrl = make_ctrl()
    assert views.gpu_choice_label(ctrl.catalog.gpu("L4")) == "L4 · Standard · ~3 units/h"
    assert views.gpu_choice_label(ctrl.catalog.gpu("G4")) == "G4 (RTX PRO 6000) · Very strong · ~7.8 units/h"
    assert views.gpu_choice_label(ctrl.catalog.gpu("A100")) == "A100 (40/80 GB) · Strong · ~11 units/h"
    choices = dict(views.variant_choices(ctrl))
    assert choices["T4 · Basic"] == "T4" and choices["A100-80 · Very strong"] == "A100-80"
    assert views.grade_meter(2).count('class="on"') == 2


async def test_chat_messages_put_thinking_in_collapsible_block(make_ctrl):
    ctrl = make_ctrl()
    tid = ctrl.store.create_thread("t")
    ctrl.store.add_message(tid, "user", "q")
    ctrl.store.add_message(tid, "assistant", "a", thinking="hmm")
    msgs = views.chat_messages(ctrl, tid)
    assert msgs == [{"role": "user", "content": "q"},
                    {"role": "assistant", "content": "hmm", "metadata": {"title": "Thinking", "status": "done"}},
                    {"role": "assistant", "content": "a"}]
    assert views.thread_choices(ctrl)[0][1] == tid


async def test_fit_warning(make_ctrl):
    ctrl = make_ctrl(accelerator="L4")
    assert views.fit_warning(ctrl, "qwen3:8b", 8192).startswith("Fits")
    assert views.fit_warning(ctrl, "llama3.3:70b", 8192).startswith("⚠")
    assert views.fit_warning(ctrl, "not-in-catalog:1b", 8192) == ""


@pytest.mark.parametrize("client", views.CLIENTS)
def test_client_snippets_include_url_and_key(client):
    code, lang = views.client_snippet(client, "http://127.0.0.1:11434", "cob_k", "qwen3:8b")
    assert "127.0.0.1:11434" in code and "cob_k" in code and "qwen3:8b" in code and lang


def test_snippet_without_key():
    code, _ = views.client_snippet("curl", "http://127.0.0.1:11434", None, "m")
    assert "Authorization" not in code


# ---------------------------------------------------------------- gcloud wizard


class FakeGcloud:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    async def __call__(self, argv, timeout_s):
        self.calls.append(argv)
        key = " ".join(argv[1:3])
        lines, code = self.outputs.get(key, ([], 0))
        for line in lines:
            yield line
        yield f"[exit {code}]"


async def test_wizard_steps_and_redacted_output():
    runner = FakeGcloud({"auth login": (["You are now logged in as [me@example.com].",
                                         "token ya29.SECRETSECRETSECRET"], 0),
                         "projects create": (["ERROR: quota exceeded"], 1)})
    wiz = GcloudWizard(runner, gcloud="/usr/bin/gcloud")
    steps = wiz.steps("gc-labs-abc123")
    assert [s.key for s in steps] == ["login", "project", "enable", "adc", "quota"]
    assert [s.key for s in wiz.steps("gc-labs-abc123", create_project=False)] == ["login", "enable", "adc", "quota"]
    adc = next(s for s in steps if s.key == "adc")
    assert "colaboratory" in adc.command_line() and adc.opens_browser
    assert '"--scopes=openid,' in adc.command_line()  # quoted: PowerShell splits bare commas
    out = [line async for line in wiz.run(steps[0])]
    assert out[-1] == "[ok]" and "SECRET" not in " ".join(out)
    out = [line async for line in wiz.run(steps[1])]
    assert out[-1].startswith("[failed")
    assert runner.calls[0] == ["/usr/bin/gcloud", "auth", "login"]


async def test_wizard_without_gcloud_offers_install(monkeypatch):
    monkeypatch.setattr("colab_bridge.auth.gcloud_wizard.find_gcloud", lambda: None)
    wiz = GcloudWizard(FakeGcloud({}))
    steps = wiz.steps("gc-labs-abc123")
    assert steps[0].key == "install" and steps[0].program == "winget"
    out = [line async for line in wiz.run(steps[1])]
    assert out[-1].startswith("[failed: gcloud not found")


async def test_wizard_reads_account_and_project():
    wiz = GcloudWizard(FakeGcloud({"config get-value": (["(unset)"], 0)}), gcloud="g")
    assert await wiz.current_account() is None and await wiz.current_project() is None
    wiz = GcloudWizard(FakeGcloud({"config get-value": (["me@example.com"], 0)}), gcloud="g")
    assert await wiz.current_account() == "me@example.com"


def test_read_adc(tmp_path):
    p = tmp_path / "adc.json"
    assert not read_adc(p).present
    p.write_text(json.dumps({"type": "authorized_user", "refresh_token": "1//x", "quota_project_id": "proj"}))
    st = read_adc(p)
    assert st.usable and st.quota_project == "proj"
    p.write_text("not json")
    assert not read_adc(p).usable


async def test_sidebar_shows_only_what_the_gpu_state_allows(make_ctrl):
    from colab_bridge.ui.sidebar import button_states

    ctrl = make_ctrl()
    start, stop, cancel, accel, load = button_states(ctrl)
    assert start["visible"] and not stop["visible"] and accel["visible"] and not load["visible"]
    await ctrl.start_runtime("L4")
    start, stop, cancel, accel, load = button_states(ctrl)
    assert not start["visible"] and stop["visible"] and not accel["visible"] and load["visible"]


# ---------------------------------------------------------------- sign-in changes
class SignInGatedBackend:
    """FakeBackend whose GPU list needs a Google sign-in file, like the Colab backend."""

    def __new__(cls, adc):
        from colab_bridge.backends.base import AuthExpired
        from colab_bridge.backends.fake import FakeBackend

        backend = FakeBackend(eligible=("T4", "L4"))
        backend.forgets = 0
        real = backend.accelerators

        async def accelerators():
            if not adc.exists():
                raise AuthExpired("Not signed in to Google")
            return await real()

        def forget_sign_in():
            backend.forgets += 1

        backend.accelerators, backend.forget_sign_in = accelerators, forget_sign_in
        return backend


async def test_new_sign_in_reloads_gpus_and_clears_signed_out(make_ctrl, tmp_path, monkeypatch):
    from colab_bridge.runtime.state import RuntimeState as S
    from colab_bridge.ui.sidebar import accelerator_choices

    adc = tmp_path / "application_default_credentials.json"
    monkeypatch.setattr("colab_bridge.controller.adc_path", lambda: adc)
    backend = SignInGatedBackend(adc)
    ctrl = make_ctrl(backend=backend, accelerator="L4")
    ctrl.runtime.sm.to(S.AUTH_EXPIRED, "Not signed in to Google")

    assert await accelerator_choices(ctrl) == ([("Auto (L4 first)", "auto")], "auto")
    assert await ctrl.refresh_sign_in() is False  # nothing changed: no reload, no Google call

    adc.write_text('{"type": "authorized_user"}')  # signed in, here or with gcloud in a terminal
    assert await ctrl.refresh_sign_in() is True
    assert backend.forgets == 1 and ctrl.runtime.state is S.DISCONNECTED
    choices, value = await accelerator_choices(ctrl)
    assert [c[1] for c in choices] == ["auto", "T4", "L4"] and value == "L4"
    assert await ctrl.refresh_sign_in() is False

    adc.unlink()  # signed out
    assert await ctrl.refresh_sign_in() is True
    assert backend.forgets == 2 and await accelerator_choices(ctrl) == ([("Auto (L4 first)", "auto")], "auto")


async def test_sign_in_change_keeps_a_running_gpu_state(make_ctrl, tmp_path, monkeypatch):
    adc = tmp_path / "adc.json"
    monkeypatch.setattr("colab_bridge.controller.adc_path", lambda: adc)
    ctrl = make_ctrl()
    await ctrl.start_runtime("L4")
    adc.write_text("{}")
    assert await ctrl.refresh_sign_in() is True
    assert ctrl.runtime.ready  # only a stale "Signed out" is cleared, never a running GPU


async def test_apply_guide_gpu_selects_eligible_gpu_when_idle(make_ctrl):
    from colab_bridge.backends.fake import FakeBackend
    from colab_bridge.ui.guide_tab import apply_guide_gpu

    backend = FakeBackend(eligible=("L4", "A100"))
    ctrl = make_ctrl(backend=backend, accelerator="auto")

    # Selecting an eligible variant updates the saved accelerator to its tier.
    assert await apply_guide_gpu(ctrl, "A100-80") == "A100"
    assert ctrl.settings.accelerator == "A100"

    # Ineligible GPUs are ignored so we don't try to start an unavailable tier.
    assert await apply_guide_gpu(ctrl, "H100") is None
    assert ctrl.settings.accelerator == "A100"

    # While a GPU is already running, switching tabs/models does not overwrite the setting.
    await ctrl.start_runtime("A100")
    assert await apply_guide_gpu(ctrl, "L4") is None
    assert ctrl.settings.accelerator == "A100"


async def test_context_meter_reads_the_last_reply(make_ctrl):
    ctrl = make_ctrl()
    assert "0 / 8k tokens" in views.context_meter_html(ctrl, None, 8192)
    tid = ctrl.store.create_thread("t")
    ctrl.store.add_message(tid, "user", "q")
    ctrl.store.add_message(tid, "assistant", "a", prompt_tokens=3000, eval_count=1096)
    html = views.context_meter_html(ctrl, tid, 8192)
    assert "4,096 / 8k tokens" in html and "50% used" in html and "warn" not in html
    assert "warn" in views.context_meter_html(ctrl, tid, 4096)


def test_think_choices_and_default():
    assert views.think_choices(["low", "medium", "high"])[0] == ("Think: low", "low")
    assert views.think_default(["low", "medium", "high"]) == "medium"
    assert views.think_default(["off", "on"], "off") == "off" and views.think_default([]) is None


async def test_pull_status_tracks_lifecycle_and_loaded_model(make_ctrl):
    from colab_bridge.runtime.state import RuntimeState as S

    ctrl = make_ctrl()
    assert views.pull_status_md(ctrl, "qwen3:8b") == ""
    ctrl.runtime.sm.to(S.PROVISIONING, "Requesting L4")
    assert "Starting GPU" in views.pull_status_md(ctrl, "qwen3:8b")
    ctrl.runtime.sm.to(S.INSTALLING, "Installing Ollama")
    assert "Installing Ollama" in views.pull_status_md(ctrl, "qwen3:8b")
    ctrl.runtime.sm.to(S.PULLING, "qwen3:8b · 42% of 5.2 GB")
    assert "42% of 5.2 GB" in views.pull_status_md(ctrl, "qwen3:8b")
    ctrl.runtime.sm.to(S.ERROR, "capacity full")
    assert views.pull_status_md(ctrl, "qwen3:8b").startswith("⚠")

    ctrl2 = make_ctrl()
    await ctrl2.start_runtime("L4")
    assert "loaded and ready" in views.pull_status_md(ctrl2, "qwen3:8b")
    assert "switch to" in views.pull_status_md(ctrl2, "qwen3-coder:30b")
