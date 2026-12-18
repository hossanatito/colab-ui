# GC-Labs — Implementation Plan

**Status:** All phases done (0, 1, 2A, 2B, 2C, 3, 4 and 5) ([`SPIKE_RESULTS.md`](SPIKE_RESULTS.md) for the spike; 2A follows its decisions: SSH tunnel, one detached agent job on the VM, self-deleting dead-man's switch, warm-up before Ready, retries for dropped connections). Phase 5 done: all 14 acceptance checks pass on Windows with a real Google AI Pro account (results under Phase 5). Not done, by choice: the Google credential stays in gcloud's file rather than Credential Manager, and a runtime left by a crash is released rather than re-attached. After acceptance (PRs #2–#11, §6–§11): a dashboard redesign and thinking levels, review fixes, new features, Windows polish, read-only pickers and a starting page, then a security review with speed-ups. The real-Colab check run on Windows passed (December 2026, §12.1). **What's left is in §12:** nothing required, only known limits kept on purpose; no further features are planned · **Requirements:** [`docs/PRD_v1.2.md`](PRD_v1.2.md) (v1.1 plus the review decisions below)
**Repo layout:** the app lives at the root of this repository.
**Name:** renamed from Colab-Ollama Bridge to **GC-Labs** (window, tray, shortcuts, `gc-labs` command, `%APPDATA%\GC-Labs`, moved from the old folder on first start). Kept on purpose: the Python package `colab_bridge`, the `colab-bridge` command as an alias, the `COLAB_BRIDGE_*` environment variables and the Credential Manager entry, so the API key survives the update.

---

## 0. Decision log (from the PRD review)

| # | Topic | Decision |
|---|---|---|
| D1 | GPU tiers | Drop the fixed "A100 40/80" split. Show only the accelerators `runtimespecs.list` marks as eligible (T4 / L4 / A100 / G4 / H100). After boot, detect the exact card with `nvidia-smi`. L4 is the default; G4 is recommended for models over 24 GB. |
| D2 | Colab client | Build on **`fastcolab`** (plus `jupyasyncclient`), wrapped behind our own `Backend` interface so the dependency stays swappable. |
| D3 | Packaging | **`uv`-based launcher** (`run_windows.bat` installs `uv`, which installs Python 3.12 and the locked dependencies). PyInstaller is dropped from v1. |
| D4 | UI framework | **Gradio 6.x**. |
| D5 | Auto-start on request | **On by default, can be turned off** (toggle in the sidebar and tray). Only inference calls wake the GPU, and the budget guard limits it (see §3.3). |
| D6 | Dead-man's switch | The VM terminates itself after **10 min** without a desktop heartbeat. When the PC goes to sleep, the app **stops the runtime** (a setting can change this). |
| D7 | External API traffic | **Saved to chat history**, tagged with its source. Chat-style requests are grouped into threads. Autocomplete and fill-in-the-middle requests go only to the API log, because they would flood history (see §3.4). |
| D8 | Proxy API key | **Required by default**. Generated on first run and stored in Windows Credential Manager. Can be turned off in settings. |
| D9 | Google setup | The **setup wizard automates it with `gcloud`**, showing each command before running it. Security notes are in §3.1. |
| D10 | Real-Colab testing | The user runs Phase 0 and Phase 5 on their Windows PC with their Google AI Pro account. |

Corrections taken from the review (they override the PRD):
- **Compute-unit burn:** use the live rate and balance from Colab's `/tun/m/ccu-info`, not hard-coded numbers. Static values (L4 ≈3, G4 ≈7–9, A100 ≈10–13, H100 ≈18 units/hr) are only a fallback.
- **70B models:** these require a card with 80 GB or more (A100-80, H100, G4). A100-40 no longer lists them.
- **Model memory is read, not guessed** (found in Phase 1): exact download sizes and per-layer attention layouts come from the Ollama registry's GGUF headers. Newer models (Qwen 3.5/3.6 hybrid attention, Gemma 4 sliding window) need far less memory per token of context than older ones, so `qwen3.6:27b` runs at 64k context on an L4. `qwen3.5:122b` is 81 GB: comfortable only on the 96 GB G4.
- **Proxying:** forward every path. This covers `/api/embed`, `/api/version`, `/api/ps`, `/api/pull`, `/v1/embeddings` and `HEAD /`. Ollama's native endpoints stream NDJSON and the `/v1/*` endpoints stream SSE; both pass through unbuffered.
- **Thinking mode:** use Ollama's `think` parameter and the `message.thinking` field. Parsing `<think>` tags is only a fallback.
- **Keep-alive:** `ollama serve` runs inside a long-running ("busy") kernel cell, which stops Colab from reclaiming an idle runtime. The dead-man's switch (D6) then protects the budget if the desktop disappears.
- **Ollama on Colab:** no systemd. Start `ollama serve` directly with `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_KEEP_ALIVE=-1` and `OLLAMA_MAX_LOADED_MODELS=1`. Install `zstd` first.
- **Error states:** the PRD omitted them. Added: `Queued/Retrying` (GPU tier full), `Error`, `Reclaimed`, `Auth expired`.
- **Proxy security:** Host-header allowlist and an Origin/CORS allowlist on `:11434`, plus detection of a local Ollama already using port 11434 (offer 11435 instead).

---

## 1. Target architecture

```
One Python process (asyncio)
├── uvicorn #1  127.0.0.1:7860   FastAPI + Gradio 6 (mounted via gr.mount_gradio_app)
├── uvicorn #2  127.0.0.1:11434  Proxy (catch-all reverse proxy, API key, Host/CORS checks)
├── AppController (facade; the UI, tray and proxy only talk to this)
│   ├── RuntimeManager  – state machine: Disconnected → Provisioning → Installing → Pulling → Ready (+ error states)
│   ├── Backend (interface)
│   │     ├── ColabBackend      (fastcolab: create/get/list/delete, token refresh, kernel, transport)
│   │     ├── LocalOllamaBackend (dev: points at a real local Ollama)
│   │     └── FakeBackend        (tests: scripted states + fake token streams, zero cost)
│   ├── Guardians – idle watchdog, budget guard, heartbeat sender, CCU poller, telemetry poller
│   ├── Store     – SQLite (%APPDATA%\GC-Labs\history.db)
│   └── Catalog   – models.json / gpus.json + VRAM-fit calculator + benchmark results
├── Tray thread (pystray)
└── Windows lifecycle (hidden message window: shutdown / logoff / sleep)

On the Colab VM (remote agent, uploaded at boot, runs in a busy kernel cell)
├── ollama serve supervisor (restart on crash, logs to /content/ollama.log)
├── heartbeat listener  → dead-man's switch (10 min)
└── metrics endpoint    (nvidia-smi + /api/ps, returned with the heartbeat)
```

### 1.1 Repository layout

```
colab-ui/
├── pyproject.toml · uv.lock · .gitignore · README.md
├── run_windows.bat              # bootstrap uv → uv sync → start windowless
├── install_shortcut.ps1         # desktop / start-menu shortcut
├── spikes/colab_spike.py        # Phase 0 go/no-go script
├── src/colab_bridge/
│   ├── __main__.py              # entry: single-instance lock, start servers, tray, open browser
│   ├── config.py                # settings model, %APPDATA% paths, defaults
│   ├── controller.py            # AppController facade + event bus
│   ├── auth/  gcloud_wizard.py · credentials.py (keyring + DPAPI fallback)
│   ├── backends/  base.py · colab.py · local.py · fake.py
│   ├── runtime/  manager.py · transport.py · bootstrap.py · remote_agent.py
│   ├── guardians/  idle.py · budget.py · heartbeat.py · ccu.py · telemetry.py
│   ├── proxy/  server.py · security.py · capture.py · metrics.py · wake.py
│   ├── catalog/  models.json · gpus.json · catalog.py · fit.py · benchmark.py
│   ├── store/  db.py · schema.sql · export.py
│   ├── ui/  app.py · header.py · sidebar.py · chat_tab.py · guide_tab.py · logs_tab.py · wizard.py
│   └── win/  tray.py · lifecycle.py · single_instance.py
├── tests/  (unit + integration against FakeBackend / LocalOllamaBackend)
└── docs/  PRD_v1.1_original.md · PLAN.md · PRD_v1.2.md
```

---

## 2. Phases and parallel groups

```
Phase 0 (spike, user-run) ───────────────┐
Phase 1 (foundations) ── 1A ║ 1B ║ 1C ║ 1D┤
                                          ▼
Phase 2 (core services) ─────── 2A ║ 2B ║ 2C      (2A needs Phase 0 results)
                                          ▼
Phase 3 (UI) ──────────── 3A ║ 3B ║ 3C ║ 3D
                                          ▼
Phase 4 (Windows) ────────────── 4A ║ 4B ║ 4C
                                          ▼
Phase 5 (end-to-end acceptance, user-run)
```
`║` means the tracks can run in parallel. Phase 0 and Phase 1 run at the same time, because Phase 1 needs no Colab access.

---

### Phase 0 — Feasibility spike (go/no-go) · *user runs it on Windows*

**Goal:** prove the risky assumptions before any of the product code depends on them. Budget: **at most ~1.5 compute units**. The script uses the cheapest eligible GPU (T4, otherwise L4) and hard-deletes the runtime after 25 minutes whatever happens.

`spikes/colab_spike.py` checks the following and writes `spike_report.json` for you to send back:

| # | Check | Pass criterion |
|---|---|---|
| S1 | `fastcolab` installs and runs on Windows (paths, SSH helper, asyncio loop) | Import plus `Colab.connect()` succeed |
| S2 | Auth via `gcloud auth application-default login` (colaboratory + userinfo.email scopes, quota project) | `get_subscription` returns a paid tier |
| S3 | `runtimespecs.list` and `/tun/m/ccu-info` | Eligible GPUs, balance and burn rate are returned |
| S4 | Provision, install Ollama in a busy cell, pull `qwen3:0.6b` (or a similar tiny model) | `GET /api/version` answers on the VM |
| S5a | **Transport A:** `connectionInfo.url + /proxy/11434/` | Streaming `/api/chat` works |
| S5b | **Transport B:** SSH over `wss://…/colab/ssh` with a local port forward (`asyncssh`) | Streaming works, latency measured |
| S5c | **Transport C:** relay through the kernel (fallback) | Streaming works, latency measured |
| S6 | Proxy-token refresh during an active stream | The stream survives, or the failure mode is known |
| S7 | Dead-man's switch options: (i) `google.colab.runtime.unassign()` from a headless kernel; (ii) the VM calls `runtimes.delete` on itself with a short-lived, **colaboratory-only** access token pushed with each heartbeat | At least one ends the runtime |
| S8 | `runtimes.delete` and `runtimes.list` show zero runtimes afterwards | Clean |

**Exit:** choose the transport (prefer A, then B, then C) and the dead-man mechanism, and record the results in `docs/SPIKE_RESULTS.md`. If S5a–c all fail, stop and re-plan; ngrok-style tunnels would need a new decision.

---

### Phase 1 — Foundations · *parallel, no Colab needed*

| Track | Scope | Done when |
|---|---|---|
| **1A Skeleton** | `pyproject.toml` (Gradio 6, FastAPI, uvicorn, httpx, fastcolab, keyring, pystray, pywin32, asyncssh), uv lock, ruff, pytest, GitHub Actions CI on `windows-latest`, `config.py` (settings stored as JSON in `%APPDATA%`), structured logging to a rotating file, single-instance lock | `uv run pytest` is green on Windows CI |
| **1B Contracts** | `Backend` protocol (`provision`, `status`, `endpoint`, `exec`, `heartbeat`, `metrics`, `delete`, `list_orphans`), the `RuntimeState` state machine, the `AppController` facade and event bus, `FakeBackend`, `LocalOllamaBackend` | The state-machine tests pass and the FakeBackend streams tokens |
| **1C Catalog** | `models.json` (tag, family, params, quant, size_gb, min_vram, use-case, notes), `gpus.json` (VRAM, bandwidth, fallback burn rate), VRAM-fit calculator (weights + KV cache for `num_ctx` with a q8 KV cache + overhead), tag existence check against the Ollama registry | The fit calculator agrees with known cases (e.g. `deepseek-r1:32b` fits 24 GB at 8k context but not at 64k) |
| **1D Store** | SQLite schema (`threads`, `messages`, `requests_log`, `benchmarks`, `runtime_sessions`), migrations, search, Markdown export | CRUD, search and export tests pass |

The catalog tags (qwen3.6, gemma4 and others from the PRD) are checked against the Ollama registry by `scripts/refresh_catalog.py`, which fails on any missing tag. All 15 tags in the catalog exist as of 2026-12-16.

---

### Phase 2 — Core services · *parallel*

| Track | Scope | Depends on |
|---|---|---|
| **2A Colab backend** ✅ | `auth/credentials.py` (ADC from the Setup tab's gcloud sign-in, refresh, quota project required, colaboratory-only token for the VM); `backends/colab.py` `ColabBackend` over fastcolab (discovery documents fetched anonymously); **Auto** provisioning in the manager; `backends/colab_agent.py`, one detached job that installs zstd and Ollama, supervises `ollama serve`, writes `metrics.json` and runs the dead-man's switch; `backends/colab_transport.py` (SSH tunnel on a fixed local port, reopened by the heartbeat; retries for dropped connections); proxy-token refresh 10 min before expiry; runtime ID persisted, **orphans** released at startup. Not done: keeping the credential in Windows Credential Manager (it stays in gcloud's ADC file) and re-attaching to a runtime still running after a crash (it is released instead) | Phase 0, 1B |
| **2B Proxy** | Catch-all reverse proxy with unbuffered NDJSON/SSE passthrough; **API key** (`Authorization: Bearer` or `x-api-key`); Host and Origin allowlists; port-conflict detection; in-flight request counter; tok/s and TTFT measurement (from Ollama's native nanosecond durations, or timed at the proxy for `/v1`); **history capture** (§3.4); **wake-on-request** (§3.3); Ollama-shaped 503 responses while offline; `/api/tags` and `/v1/models` served from cache when the GPU is off (0 units) | 1B, 1D |
| **2C Guardians** | Idle watchdog (inference requests and pulls count as activity; never kills while a request is in flight; 60 s warning event); **budget guard** (a per-session cap in units, and a "don't start below N units" floor); CCU poller (`ccu-info` every 60 s, with an estimated fallback); heartbeat sender (every 60 s, carries the metrics request, plus the downscoped token if S7-ii wins); telemetry poller | 1B |

Built so far (2B + 2C), and where they differ from the table above:
- **Heartbeat every 15 s, not 60 s.** The same call reads VRAM for the header bar. The dead-man's switch still allows 10 minutes.
- **`wake_wait_seconds` (default 300).** This setting is how long an API request waits for a GPU it woke. At 0 the request gets a 503 with `Retry-After` and the GPU still starts.
- **Keep-alive bytes only for OpenAI SSE streams** (`: waking the GPU` comments). Ollama's NDJSON clients fail on blank lines, so native and non-streaming requests are held open silently instead.
- **Offline answers** cover `/api/tags`, `/v1/models`, `/api/version`, `/api/ps` and `/api/show` (cached per model). If nothing is cached yet, the default model is listed.
- **A crashed run's runtime is released at start-up.** Other runtimes on the account, such as a notebook open in the browser, are only reported, never deleted.
- **Headless mode:** `uv run gc-labs --headless [--backend local|fake] [--start]`. Verified with `ollama-python`, the `openai` SDK and `curl`, all streaming through the proxy with the API key.

Integration checkpoint at the end of Phase 2: run everything headless against `LocalOllamaBackend`. `curl`, the `openai` SDK and the `ollama` Python library all stream through `:11434` with the API key.

---

### Phase 3 — Gradio 6 UI · *parallel; all tracks talk only to `AppController`*

| Track | Scope |
|---|---|
| **3A Shell, header and sidebar** | Status header (`gr.Timer`, 5 s): state, GPU, VRAM, tok/s, session time, **live units used and balance**. Sidebar: account and sign-out, accelerator picker (eligible GPUs + Auto), Start and **Stop & Release GPU**, model preset (filtered by VRAM fit) plus a custom tag field with a streamed pull progress bar, local endpoint display with copy buttons (URL, `/v1` URL, API key), toggles (keep-alive, **auto-start on request**, stop on sleep), idle timeout (15/30/60/off), budget caps |
| **3B Chat tab** | Streaming chat; collapsible thinking block from `message.thinking`; parameter accordion (system prompt presets, temperature, `num_ctx` with a fit warning, think toggle); history list with search, new, delete and export to `.md`; source badges (UI / VS Code / API client) |
| **3C GPU & Model Guide tab** | GPU filter pills built from eligible GPUs; spec cards (VRAM, bandwidth, **live** burn rate, hours left on the current balance); throughput table with T4, L4, A100, G4 and H100 columns, labeled "estimates", next to **your measured results**; best-fit models table → **Load Selected Model** (fills in the tag, switches to Chat, pulls); **Run 10s Speed Test** (TTFT + tok/s, saved to the `benchmarks` table) |
| **3D API & Logs tab + Setup Wizard** | Request log (time, client, path, model, tokens, tok/s, status); runtime and Ollama log tail; client config snippets (Continue, Cline, Open WebUI, Python `openai`, `curl`) with the API key filled in; **Setup Wizard** (§3.1) shown on first run or when credentials are invalid |

---

Built (Phase 3), and where it differs from the table above:
- **One model box:** the preset list and the custom tag are a single dropdown that also accepts typing.
- **Header refresh:** every 5 s. Notifications (idle warning, auto-start, budget) appear as toasts on the next refresh.
- **Chat:** a model missing from the GPU is downloaded on first use. If a model doesn't support thinking, the chat retries without it. A reply stopped half-way is still saved.
- **Speed test:** A100 results are filed as A100-40 or A100-80, depending on the card Colab assigned.
- **Setup tab:** opens first when the Colab backend has no approved credential. It uses a fake `gcloud` runner in tests; the real run is on the user's PC.
- **Open WebUI in Docker:** the proxy accepts the Host `host.docker.internal`. This fixed name isn't a DNS-rebinding risk. There's a field for allowed browser origins.
- **No phoning home:** Gradio analytics and Hugging Face telemetry are off, and fonts are local, so the dashboard makes no outside requests.
- **Not built:** the "keep-alive" toggle. The heartbeat always runs, because the dead-man's switch depends on it.
- **Since replaced:** the sidebar and tab bar gave way to a left rail with a page menu, and the local API details moved to API & Logs (§6).

### Phase 4 — Windows integration and polish · *parallel*

| Track | Scope |
|---|---|
| **4A Tray and lifecycle** | `pystray` icon whose color reflects the state. Menu: Open Dashboard · GPU status · Auto-start on/off · **Kill Runtime & Quit**. A hidden message window handles `WM_QUERYENDSESSION`/`WM_ENDSESSION` (call delete first, within ~5 s) and `WM_POWERBROADCAST`/`PBT_APMSUSPEND` (stop the runtime on sleep, per D6). `atexit` and the console handler cover runs from the terminal. Toast notifications for idle warnings, auto-start and budget stops |
| **4B Launcher** | `run_windows.bat`: installs `uv` if missing (via `winget install astral-sh.uv`, falling back to the official installer at a pinned version), runs `uv sync --frozen` and starts the app windowless with `pythonw`. `install_shortcut.ps1` creates the desktop and start-menu shortcuts. The tray appears immediately and the browser opens once both servers pass their health checks |
| **4C Docs** | README (quick start, wizard, client setup, safety features, FAQ); `docs/PRD_v1.2.md` with every decision and correction folded in |

Built (Phase 4), and where it differs from the table above:
- **Lifecycle window:** a hidden *top-level* window, because message-only windows don't receive
  shutdown and power broadcasts. Release budgets: about 20 s at sign-out or shutdown (with a block
  reason shown), 4.5 s when the console closes, and 1.8 s before sleep.
- **Sleep:** if the release doesn't finish before Windows sleeps, it is retried on resume (up to 6
  times). The dead-man's switch is the backstop.
- **No `atexit` hook.** It doesn't run on shutdown or when the process is killed. Release happens
  in the runner's `finally`, in the Windows handlers, at the next launch (the saved runtime ID) and
  by the dead-man's switch. A failed release at exit is logged and doesn't stop shutdown.
- **Tray:** the default menu item (on click) opens the dashboard. The icon is generated with Pillow
  and also written to `.venv\gc-labs.ico` for the shortcuts (`--make-icon`). Notifications
  cover wake, idle warning, budget warning and stop, reclaim, and Google sign-out.
- **Launcher:** `run_windows.bat` pins uv 0.11.32 for the fallback installer and supports
  `--console` (with further options, e.g. `--console --headless`) and `--setup-only`. Shortcuts
  point straight at `pythonw -m colab_bridge`, so after an update run `run_windows.bat` once. CI on
  Windows runs the launcher, the shortcut script and real window-message tests.
- **Browser opens after health checks** of both servers. A second launch opens the running dashboard.
- **Broken install:** if the Colab backend can't be imported (a missing dependency), the app falls
  back to the simulated GPU with an orange "simulated GPU" chip in the top bar and logs why, rather
  than crash at launch, invisibly under `pythonw`.

---

### Phase 5 — End-to-end acceptance · *user runs it on real Colab (~10–15 units)*

Revised acceptance criteria:
1. `run_windows.bat` on a clean machine: the tray icon appears in under 3 s and the browser opens to `127.0.0.1:7860` when ready (target 10 s).
2. On first run the wizard completes Google setup from inside the app.
3. **Start GPU Runtime** (Auto or L4) reaches `Ready` with the default model and no Colab tab open. The header shows the live balance and burn rate.
4. The Guide tab lists only eligible GPUs. **Load Selected Model** pulls and activates the model. **Speed Test** stores a result.
5. A UI prompt streams, the thinking block renders, and the header updates VRAM and tok/s.
6. VS Code Continue (or the `openai` SDK) on `http://localhost:11434/v1` **with the API key** streams completions, and the conversation appears in history tagged with its source. Without the key the request gets a 401.
7. With the runtime stopped and auto-start on, an external request wakes the GPU. With auto-start off, it gets a clear 503.
8. **Fault injection.** In each case Colab must show zero runtimes:
   - (a) idle timeout;
   - (b) tray **Quit**;
   - (c) the process is killed in Task Manager, and the runtime is gone within 10 min (dead-man's switch);
   - (d) the PC sleeps;
   - (e) after a crash, a restart within 10 minutes (before the dead-man's switch) releases the runtime left behind on its own; the log says "Releasing runtime … left running by a previous session". Runtimes the app didn't start are only reported.
9. A request from a web page origin to `localhost:11434` is rejected.

**Results (December 2026, Windows, Google AI Pro): all 14 checks pass.**

| # | Check | Result |
|---|---|---|
| 1 | Launch: tray icon within 3 s, browser within ~10 s | ✅ passed |
| 2 | Google setup from inside the app (sign out and back in from the Setup tab; GPU list refills) | ✅ passed |
| 3 | Live balance and burn rate in the header | ✅ passed |
| 4 | Guide: load a model, Speed Test stores a result | ✅ passed |
| 5 | Chat in the dashboard streams | ✅ passed |
| 6 | External client on `/v1` with the API key; 401 without it | ✅ passed |
| 7 | Request wakes a stopped GPU (auto-start on); clear 503 with auto-start off | ✅ passed |
| 8a | Idle timeout (15 min): warning, then the GPU stops itself | ✅ passed |
| 8b | Tray **Quit** with the GPU running: runtime released | ✅ passed |
| 8c | Process killed in Task Manager: runtime gone (dead-man's switch) | ✅ passed |
| 8d | PC sleeps with the GPU running: runtime gone | ✅ passed |
| 8e | Restart within 10 min of a crash releases the runtime left behind | ✅ passed |
| 9 | Request with a web page's `Origin` refused (403) | ✅ passed |

---

## 3. Design details for the new decisions

### 3.1 Setup Wizard with `gcloud` (D9) — security notes
Steps, each shown to you before it runs:
1. Check for `gcloud`. If it is missing, offer `winget install Google.CloudSDK` (Google's official package).
2. `gcloud auth login`.
3. Create or select a project (`colab-ollama-bridge-<random>`).
4. `gcloud services enable colaboratory.googleapis.com`.
5. `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`
6. `gcloud auth application-default set-quota-project <project>`.

**Risk assessment.** This is acceptable for personal use, with these caveats shown in the wizard:
- `gcloud` stores a refresh token that includes the broad **`cloud-platform`** scope. It lives in `%APPDATA%\gcloud\`, readable by programs running as your Windows user. This is the same as any developer who uses `gcloud`.
- **Mitigations:**
  - The app copies the credential into Windows Credential Manager.
  - Every access token it mints is **downscoped to `colaboratory` + `userinfo.email`**.
  - Any token sent to the VM (dead-man option S7-ii) is colaboratory-only and expires within an hour.
  - The wizard offers `gcloud auth application-default revoke` on sign-out.
- **Benefit:** this avoids the PRD's "Testing"-mode OAuth client, whose refresh tokens **expire every 7 days**.
- **Advanced option:** "Use my own OAuth client (least privilege)". This is the PRD's manual `credentials.json` path, for users who prefer minimal scopes.

### 3.2 Dead-man's switch (D6)
The desktop sends a heartbeat every 60 s. The remote agent ends the runtime after 10 min of silence, using the mechanism Phase 0 proves:
- (i) `runtime.unassign()`; or
- (ii) a self-`DELETE` with the downscoped token from the last heartbeat.

Last resort: the agent stops Ollama and ends the busy cell, so Colab's ~90 min idle reclaim applies. The UI shows which protection level is active.

### 3.3 Wake-on-request (D5)
- **What wakes the GPU:** only inference paths (`/api/chat`, `/api/generate`, `/api/embed`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`). Model listing is served from cache at 0 units.
- **What blocks it:** the budget guard (session cap, balance floor). It also does not re-wake within 5 min after an idle kill, unless the request comes from the UI.
- **While it boots (~2–4 min):** the request is held with keep-alive bytes if the client allows it, otherwise it gets a 503 with `Retry-After`. A toast and a tray notification say "GPU starting because <client> sent a request".
- **Turning it off:** one toggle on the Setup page (GPU protections) and in the tray.

### 3.4 Saving external traffic (D7)
- **Chat requests** (`/api/chat`, `/v1/chat/completions`) are saved. The client resends the whole history each turn, so a request is matched to an existing thread when its message prefix matches. That way one VS Code conversation becomes one thread, not N.
- **Fill-in-the-middle and autocomplete requests** (`/api/generate` with `suffix`, `/v1/completions`, raw-mode requests) are written only to `requests_log`, because they would bury real conversations. A setting can save them too.
- **Source detection:** the source is detected from `User-Agent`, and you can rename sources.

### 3.5 API key (D8)
- **Generation:** created on first run (32 random bytes) and stored in Credential Manager.
- **Accepted headers:** `Authorization: Bearer` and `x-api-key`.
- **Exempt:** the Gradio UI calls the controller in-process, so it never needs the key.
- **Clients that can't send headers:** a setting turns the key off, with a warning.

---

## 4. How the build will be executed
- Each Phase 1–4 track is a self-contained unit against the `AppController` and `Backend` contracts defined in 1B. Tracks inside a phase can be built in parallel and merged at the phase checkpoint.
- Phases 0–5 were built on branch `ccr-5a4f3c4f-vxgl6r`, one commit per track, and merged into `main` in PR #1. Later work goes on its own branch and a pull request into `main`; CI runs on `windows-latest` and `ubuntu-latest`.
- Only Phases 0 and 5 spend compute units. Everything else runs against `FakeBackend` or `LocalOllamaBackend`.

## 5. Risks still open
| Risk | Mitigation |
|---|---|
| No transport works (S5 fails) | Stop and re-plan (an authenticated tunnel would need a new decision) |
| `/tun/m/ccu-info` is undocumented and could change | Fall back to estimated burn; the balance is read only in `ColabBackend.balance()` (through fastcolab's `usage()`) |
| fastcolab API churn | Pin the version; it's wrapped behind `Backend` |
| Google refuses the Colab **discovery document** when it's requested with ADC plus a quota project (403 `ACCESS_DENIED`), while real API calls with the same credentials work (seen in the first spike run) | Fetch the public discovery documents anonymously and build the fastcolab client from them (`connect_colab` in the spike); the 2A backend does the same |
| GPU tier full at peak times | Auto keeps retrying for up to the *keep trying for* setting (30 min by default), with an optional hourly price limit (§7); the UI shows `Queued` and the time waited |
| Colab's 24 h cap or capacity reclaim | Detect `Reclaimed`, notify, and offer one-click re-provision of the same model |
| Model tags go stale | Catalog JSON plus a registry check before pull. A model restored from the Drive cache skips the registry, so it stays at the saved version until the cache is emptied |

---

## 6. After acceptance (December 2026)

Merged in PR #2, after Phase 5. Built and tested against `FakeBackend` (215 tests, plus browser checks at
1440, 1024 and 390 px in light and dark), then checked on real Colab (§12.1).

**Dashboard layout** (replaces the 3A shell):
- **Left rail:** logo, **New chat**, a page menu (Chat, GPUs & Models, API & Logs, Setup) that drives the
  hidden Gradio tabs, and a **Colab GPU** card with the GPU picker and Start / Stop & release. It stays in
  view while the page scrolls.
- **Top bar:** GPU state and figures (GPU, VRAM, speed, session, units used, balance). The local API
  address is no longer shown there.
- **Chat:** the conversation, and a composer with the model and thinking chips above the message box;
  **Download model** appears there once the GPU is ready. A right rail lists the chats (with search,
  export, delete), holds **Parameters** (system prompt, temperature, context length) and shows how much of
  the context window the chat fills, from the last reply's token counts.
- **API & Logs** is the only page with the local API: addresses, API key (show, new key), **Access**
  (require the key, allowed browser origins), client snippets, the request log and the app log.
- **Setup** also holds the GPU protections (auto-start, stop on sleep, idle timeout, unit cap, balance floor).
- **Look:** warm stone ground, soft shadowed panels instead of hard borders, one copper accent, Figtree;
  dark mode follows the system.
- **Fix:** the chat list was built once at server start; it now refreshes on page load and on returning to Chat.

**App icon:** a copper G on a warm ink tile, drawn in Pillow (`win/tray.py`) for the tray (with its status
dot), the shortcut `.ico` and the favicon, and as matching SVG in the dashboard.

**Thinking level** (replaces the "Show thinking" switch), next to the model:
- **GPT-OSS:** Low / Medium / High, sent as `think: "low" | "medium" | "high"` (it can't turn thinking off).
- **Other thinking models** (Qwen3, Qwen 3.5/3.6, DeepSeek-R1): On / Off, sent as `think: true | false`.
- **Models without thinking:** the choice is hidden and `think` is left out.
- Capabilities come from the catalog's `capabilities`; for other tags, from `/api/show` on the running GPU,
  else On / Off. A model that refuses `think` is retried without it, as before.

**Still to check on real Colab** (a few units on an L4):
1. GPT-OSS 20B answers on Low and on High, and thinks longer on High.
2. Qwen3 8B or DeepSeek-R1 32B with Thinking off answers with no thinking block.
3. Devstral or Gemma 4: the thinking choice is hidden and chat works.
4. The new tray icon reads on the taskbar; `install_shortcut.ps1` gives the shortcuts the new icon.

## 7. Features after the review (December 2026)

Merged in PR #6. Built and tested against `FakeBackend` and a stand-in Drive API (321 tests, plus browser checks), then
checked on real Colab and real Google Drive (§12.1).

- **Waiting for a GPU:** when every GPU is full, *Auto* keeps retrying (8, 15, 25, 30 s, then every
  minute) up to the *keep trying for* setting (30 min by default; 3 min to *Until I stop*). An optional hourly
  price limit for *Auto* skips dearer GPUs, and refuses to start when every GPU is over it.
- **Health page:** GPU machine, Ollama version, tunnel, last heartbeat, dead-man's switch countdown, idle
  shutdown, local API, Google sign-in; *Check now* runs a heartbeat.
- **Chat:** Retry and Edit (both drop what follows), image and text attachments (images only for models
  with vision; files stored under `attachments/`), per-chat model and parameters (history schema v3),
  *Summarise and continue* at 85% of the context window, and *Export all chats* (zip of Markdown, JSON
  and files). Export now downloads on the first click.
- **Model cache on Drive** (off by default): a stdlib job on the VM copies a pulled model's manifest and
  blobs to a *GC-Labs model cache* folder (resumable uploads, sha256-checked, shared layers stored once,
  skipped when Drive is short of space) and restores it on the next machine before trying the registry.
  The VM gets a `drive.file` token, renewed by the heartbeat. Setup adds *Turn on the Drive API* and asks
  for the Drive scope in the sign-in step.

**Still to check on real Colab:**
1. With the cache on, the first pull of `qwen3.6:27b` is saved to Drive, and a new machine restores it
   and reaches Ready faster than a download.
2. gcloud's sign-in accepts the `drive.file` scope for the account.
3. An L4 request at a busy time waits and starts once one frees up.

## 8. Review fixes and follow-ups (December 2026)

Merged in PRs #4 and #5, between §6 and §7. A full review of the app; each fix has a regression test.

- **Security:**
  - Chat text is escaped, so a saved chat can't run script on the dashboard (stored XSS through SVG `javascript:` links).
  - The dashboard answers only its own origin, and the API key is no longer in `/config`.
  - The local API refuses ambiguous paths, and only a POST wakes the GPU. Cross-site requests with no Origin are refused using `Sec-Fetch-Site`.
  - Logs are redacted, tracebacks included.
  - The gcloud project ID is validated before it reaches `gcloud.cmd`.
- **GPU cost leaks:**
  - A runtime is named and recorded before it's created, so a start that fails mid-create is still deleted.
  - The dead-man's switch is armed before the install, and the agent never exits on failure.
  - Stop, sleep and shutdown cancel a start in progress.
  - Start-up cleanup checks every recorded runtime.
  - A request silent for 30 minutes no longer holds the GPU awake.
- **Bugs:**
  - A read race in the history store.
  - External chats merged or split wrongly.
  - Stale controls after a reload.
  - `--backend fake` was saved for good.
  - Export failed on Windows.
  - Notices reached only one tab.
  - Catalog lookups were case-sensitive.
  - The speed test missed thinking models' tokens.
  - `OLLAMA_NUM_PARALLEL=1` is now set.
- **Follow-ups (PR #5):**
  - Regenerated replies and tool-only agent turns stay in one chat (history schema v2).
  - Context-window warnings at 85% and 98%.
  - A hardened GGUF header reader.
  - Decimal GB everywhere.
  - A high-RAM setting for T4 and A100, off by default.
  - The speed test uses the loaded model.
  - CI runs once per change, with actions pinned to SHAs.

## 9. Windows polish (December 2026)

Merged in PR #7. Built and tested against `FakeBackend` (331 tests, plus browser checks in light and dark), then checked on
real Windows with real Colab (§12.1).

- **No console windows:** Setup's gcloud commands start with `CREATE_NO_WINDOW`. A command that times out or is abandoned is
  ended with what it started (`taskkill /T`), since it can no longer be closed by hand.
- **Dropdowns are pickers:** the fixed-choice dropdowns can't be typed into (`filterable=False`), and every dropdown shows a
  pointer. (PR #9 made the Model picker read-only too, §10.)
- **No frames while replying:** Gradio's copper "running" frames and the waiting spinners are hidden on reply events
  (`show_progress="hidden"`, `.wrap.generating`).
- **Bulk delete:** *Select* on the chat list ticks chats to delete, with *Select all* and *Delete all chats*. A delete is one
  transaction, queued behind a reply that's still being written.
- **The app's own confirm dialog** (`window.cbAsk`, `theme.ask_js`) replaces `confirm()`. It asks before deleting chats,
  emptying the Drive cache, signing out and making a new API key; the last two asked nothing before.
- **Context length on load:** *Load selected model* carries the GPUs & Models context length to the chat. The warm-up loads
  the model with that `num_ctx`, so Ollama doesn't load it again on the first message. *Download model*, *Start GPU* and a
  chat that starts the GPU do the same.

## 10. Pickers and the starting page (December 2026)

Merged in PR #9, after the owner's report on Windows. Built and tested against `FakeBackend` (333 tests, plus browser checks
in light and dark, windows 330–800 px tall).

- **Option lists open in place and scroll.** The blurred-glass panels (`backdrop-filter`) became the containing block of
  Gradio's `position: fixed` option list, so in the composer and the GPU panel the list opened about 100 px from its box and
  was cut to a row or two. Panels holding a dropdown go without the blur (`.cb-panel:has(.secondary-wrap)`), and the list is
  capped at 340 px and scrolls.
- **Every dropdown is read-only, the Model picker included.** It keeps `allow_custom_value` (set `filterable = False` after
  construction, which Gradio's constructor refuses but its page handles), so a chat pinned to an unlisted model still shows
  it. Other Ollama tags go in **Another Ollama model** on GPUs & Models (`guide_tab.TAG_RE`).
- **Keys don't filter a read-only list.** Gradio filtered the open list by the box's text on any key, so a letter cut it to
  the chosen entry. `theme.KBD_SCRIPT` lets only the list keys through (arrows, Home/End, Page keys, Enter, Escape, Tab).
- **No ring on a click.** A clicked dropdown shows no box round its text and no copper ring; after Tab (`cb-kbd` on the page)
  the ring shows, for keyboard users.
- **Bug:** *Load selected model* with nothing selected went on to load the chat's current model (`.then` → `.success`).
- **Starting page.** `ui/server.py` (`DashboardServer`, no Gradio import) binds the dashboard port first and serves a page
  that names the current step, polls `/cb-starting` and reloads into the dashboard. The dashboard is attached in place: its
  ASGI lifespan (where Gradio starts its queue) is run by hand. The browser opens on it at once; the page says so if the app
  stops while starting. The page answered 0.47 s after launch here.
- **Faster start.** Gradio, most of the start-up time (2.1 of 3.2 s here, more on a cold Windows start), is imported in a
  background thread while the app checks Colab for a leftover GPU and starts the local API.

## 11. Security review and speed-ups (December 2026)

Merged in PR #11. Four reviewers read the app in parallel (local API, dashboard, Colab and the VM, performance); each finding
was checked against the code before it was fixed. Also: `pip-audit` (no known vulnerabilities in 108 packages) and `bandit`
(two false positives). 359 tests, plus a browser check on `FakeBackend`.

**Security**
- **Chat rendering.** `views.safe_md` was rewritten around a strict code mask (fences only at indent 0–3, single-line code
  spans, nothing taken as code after a link's `](` or in a URL), so a model's reply can't get HTML or a remote image into the
  page. Fuzzed against markdown-it: 0 leaks in 300,000 cases; the old version leaked in 11%.
- **Dashboard headers.** Every response carries a Content-Security-Policy (`frame-ancestors 'none'`, images and media from the
  app only), `X-Frame-Options: DENY`, `nosniff` and `no-referrer`; a frame request from another site gets a 403. Uploads are
  capped at 20 MB. A script CSP isn't possible: Gradio's page has five inline scripts.
- **Errors** shown in the dashboard are HTML-escaped (`views.err`).
- **Local API.** A malformed Host header is a 403, not a 500. Refused requests are logged in full 20 a minute, then counted, so
  a page firing thousands can't push the real lines out of the log. Request bodies over 1 MB are inspected off the event loop.
- **GPU cost.** Stop also cancels a start waiting behind another one (`_stops`). A start's leftover runtimes are kept on record
  and swept in the background, rather than forgotten. Pull and warm-up have timeouts (5 minutes of silence; 15 minutes), so a
  dead tunnel can't leave a billed GPU *Pulling* for good. The session unit cap counts from when the GPU is assigned
  (`RuntimeManager.on_provisioned`), so it covers the model download too.
- **Drive cache job.** Model names and layer digests are checked (`NAME_PART`, `sha256:<64 hex>`) before they become paths on
  the VM, so a doctored manifest can't write outside Ollama's models folder.
- **Dead-man's switch.** The heartbeat sends the token's time left (`token_expires_in`), counted on the VM's clock, so a PC
  clock that is off can't push the switch past the token's expiry.

**Speed**
- **Start-up.** The check for a GPU left running only blocks when one is on record; otherwise the account is checked in the
  background, and only reported. FastAPI (used only by the simulated GPU) is imported lazily: start-up imports went from 0.6 s
  to 0.35 s. Here, the starting page answered after 0.7 s and the dashboard after 4.1 s.
- **Setup's gcloud check** runs when Setup is opened (or is the first page), not on every page load; its two gcloud calls run
  at once.
- **Chat.** Replies reach the browser in 50 ms batches, not per token (each update re-escaped the whole reply). Images are
  encoded in a worker thread. The context meter reads one row (`HistoryStore.last_context`).
- **History.** One transaction per saved API turn, and `synchronous = NORMAL` under WAL (safe against corruption; skips the
  wait for the disk on each commit).
- **Health** refreshes only while it's on screen. After a sign-in change, every open tab reloads its GPU list
  (`sign_in_generation`), not only the first.
- Stream capture splits each chunk once; dead code removed (`installed_models`, `release_orphans`, `benchmarks`,
  `conversation_hash`).

**Left as is:** the two known limits below (no key on the tunnel's local port, no dashboard login); saving an API turn still
runs on the event loop (now one quick commit); the per-thread message counts (indexed, cheap); the unused `prefix_hash` column
(dropping it needs a migration on every install).

**CI.** Merging two pull requests seconds apart cancelled the first merge's run on main (the runs shared one concurrency
group). Each push to main now has its own group; only a pull request's newer push cancels its older run.

## 12. What's left

Nothing required. The real-Colab check run passed, and the feature set is complete as it stands: the ideas left over from
the review (a spending view, per-app API keys, scheduled start and stop, shared benchmarks) were dropped by choice. What
remains is limits kept on purpose.

### 12.1 Check run on real Colab and Windows: passed

Run by the owner on Windows with the real Google account (December 2026). All 13 checks passed, so everything from §6–§9
now works outside the fakes as well. The checks were:

**Start, stop and cost safety** (PR #4)
1. Press Stop while the top bar says *Installing Ollama*. The GPU should be released at once, and the Colab console should
   list nothing left running.
2. Start, then end the app from Task Manager. The VM should delete itself within 10 minutes (the dead-man's switch), and the
   Health page's countdown should match.

**Setup and dashboard** (PR #7)

3. Run a Setup step (*Check again*): no console window should appear.
4. Choose 32k on GPUs & Models, then a model, then *Load selected model*. The app log should say "Warmed up … (context: 32768)",
   and the first chat message should answer without a second load.
5. Delete a chat, and press *New key*: the app's dialog should appear, not the browser's.

**Thinking levels** (§6)

6. GPT-OSS 20B answers on Low and on High, and thinks longer on High.
7. Qwen3 8B with Thinking off answers with no thinking block.
8. Devstral or Gemma 4: the thinking choice is hidden, and chat works.
9. The tray icon reads well on the taskbar, and `install_shortcut.ps1` gives the shortcuts the new icon.

**Waiting and the Drive cache** (§7)

10. An L4 request at a busy time waits, shows the time waited, and starts once one frees up.
11. gcloud's sign-in accepts the `drive.file` scope for the account (so the cache needs no OAuth client of its own).
12. With the cache on, the first pull of `qwen3.6:27b` is saved to Drive (about 17 GB; free accounts have 15 GB), and a new
    machine restores it and reaches Ready faster than a download.
13. Attach an image to Gemma 4 or Qwen 3.6: the reply describes it.

PRs #9 and #11 came after this run. They need no units to check: in normal use, the starting page should show when the app
is opened from the shortcut, dropdown lists should open against their box, and a model download, chat and Stop should work as
before. Report anything that doesn't.

### 12.2 Known limits, kept on purpose

| Limit | Why it stays (or what would change it) |
|---|---|
| The Google credential stays in gcloud's file, not Credential Manager | It's how gcloud works; moving it means owning an OAuth client (§3.1) |
| A runtime left by a crash is released, not re-attached | Simpler and safe; re-attaching would save one start (2–4 min) after a crash |
| Attachments: images and text files only, no PDF or Office | Would need a document-to-text step on the PC |
| Each attached file shows as its own chat bubble | Gradio crashes when a message with a file and text is edited |
| A model restored from Drive isn't checked against the registry | Restoring is the point; empty the cache to update |
| The Drive cache uses the user's Drive storage | A model that doesn't fit is skipped with a notice |
| The chat list shows the latest 100 chats | Search finds older ones; *Delete all chats* covers every chat |
| An app's request that wakes the GPU loads the model at Ollama's default context | The app's `num_ctx` isn't known until its request arrives; Ollama reloads at the right size then |
| Tool messages in an imported agent chat are sent to the model as-is when it's continued in the dashboard | Rare; converting them would need each client's tool format |
| The Model picker lists only catalog models that fit the GPU | Any other tag goes in *Another Ollama model* on GPUs & Models |
| A branch push without a pull request doesn't run CI | CI runs on PRs and on main; start it from the Actions tab if needed |
| The SSH tunnel's local port is a plain Ollama port on 127.0.0.1, with no key | Another program on the PC could use the GPU while it runs. Closing it means a custom transport over SSH channels, which needs real Colab to test |
| The dashboard has no login | Any program or user on the PC can open 127.0.0.1:7860. A launch-token cookie would close it |
