# Product Requirements Document (PRD)
## Project Name: **GC-Labs** (formerly Colab-Ollama Bridge & Desktop GUI, Windows)
**Version:** 1.2 (supersedes [v1.1](PRD_v1.1_original.md))
**Date:** December 2026
**Target platform:** Windows 10 (build 19041+) / Windows 11, x64
**Stack:** Python 3.12 (installed by `uv`), Gradio 6, FastAPI + uvicorn, httpx, `fastcolab` (Colab REST API, `colaboratory.googleapis.com` v1beta), `pystray`, `pywin32`, SQLite

---

## 0. What changed from v1.1

| # | v1.1 said | v1.2 says | Why |
|---|---|---|---|
| D1 | Fixed tiers: L4, A100 40 GB, A100 80 GB | Show only the accelerators the account can use (`runtimespecs.list`: T4, L4, A100, G4, H100), plus **Auto**. Detect the exact card after boot with `nvidia-smi` | Colab doesn't let you choose 40 vs 80 GB, and G4 (96 GB) and H100 now exist |
| D2 | Custom OAuth + REST + `jupyter_client` | Built on **`fastcolab`**, behind our own `Backend` interface | It already handles runtime create/get/delete, token refresh and kernels |
| D3 | `build_windows.bat` + PyInstaller | **`run_windows.bat` with `uv`**: installs Python 3.12 and the locked dependencies into `.venv`, starts windowless with `pythonw`. `install_shortcut.ps1` makes shortcuts | No antivirus false positives, no 300 MB bundle, updates are a `git pull` |
| D4 | Gradio 5 | **Gradio 6** | Current major version |
| D5 | (not covered) | **Auto-start on request**: an API request wakes the GPU. On by default; a toggle in the sidebar and tray turns it off | Apps like VS Code shouldn't fail because the GPU is off |
| D6 | Keep-alive ping every 4 min | Heartbeat every 15 s; **dead-man's switch** ends the VM after **10 min** of silence. **Stop on sleep** is on by default | A ping keeps the VM alive after the PC dies; a dead-man's switch doesn't |
| D7 | (not covered) | **External apps' chats are saved to history**, tagged with the app. Autocomplete goes to the request log only | Lets you review what tools sent |
| D8 | (not covered) | **API key required by default** on the local API | Any local program or web page could otherwise spend your units |
| D9 | Manual Cloud Console setup with a "Testing" OAuth client | **Setup Wizard using `gcloud`**, each command shown before it runs. The manual OAuth client stays as an advanced option | Testing-mode refresh tokens expire every 7 days |
| D10 | — | The user runs the real-Colab spike and acceptance tests on Windows; the app lives at the repo root | — |

Corrections:

- **Compute-unit rates** come from Colab's live `ccu-info` (balance + burn rate). Static rates are a
  fallback only: T4 ≈2, L4 ≈3, G4 ≈7.8, A100 ≈11, H100 ≈18 units/hour (v1.1's 1.7 / 6.0 / 7.8 were stale).
- **70B models need ≥ 80 GB** (A100-80, H100, G4); v1.1 listed them for A100-40.
- **Model memory is read from the model files** (GGUF headers in the Ollama registry), not guessed:
  hybrid-attention and sliding-window models (Qwen 3.5/3.6, Gemma 4) need far less memory per token
  of context, so `qwen3.6:27b` runs at 64k context on an L4. `qwen3.5:122b` is 81 GB and only fits the 96 GB G4.
- **Proxying forwards every path** (`/api/embed`, `/api/ps`, `/api/version`, `/api/pull`,
  `/v1/embeddings`, `HEAD /`, ...), not a fixed list. Native Ollama endpoints stream **NDJSON**, `/v1`
  endpoints stream **SSE**; both pass through unbuffered.
- **Thinking mode** uses Ollama's `think` parameter and the `message.thinking` field; `<think>` tag
  parsing is a fallback.
- **Ollama on Colab** has no systemd: `ollama serve` runs in a long-running kernel cell with
  `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_KEEP_ALIVE=-1`,
  `OLLAMA_MAX_LOADED_MODELS=1`; `zstd` is installed first.
- **States added:** `Queued` (GPU tier full, retrying), `Stopping`, `Error`, `Reclaimed` (by Colab), `Signed out`.
- **Proxy security added:** Host-header allowlist, Origin allowlist, API key, port-conflict handling.
- **`atexit` is not relied on** (it doesn't run on shutdown or when killed). Release happens in the
  app's shutdown path, the Windows session/power handlers, at next launch, and by the dead-man's switch.
- **No separate keep-alive toggle**: the heartbeat must run for the dead-man's switch to work.

---

## 1. Executive Summary

**GC-Labs** is a Windows app that runs Ollama on the GPU included with a **Google AI Pro**
subscription (Google Colab compute units) and makes it look local. One launch gives:

- a browser dashboard at `http://127.0.0.1:7860` (chat, GPU & model guide, API & logs, setup);
- an Ollama- and OpenAI-compatible API at `http://127.0.0.1:11434` for other apps;
- a tray icon showing whether a GPU (and so money) is in use.

The app provisions a Colab GPU runtime through the Colab REST API with no notebook open, installs and
supervises Ollama on it, forwards requests over Google's authenticated connection, and releases the
runtime whenever it isn't wanted.

---

## 2. Goals & Non-Goals

### 2.1 Goals
* **No notebooks:** provision, use, monitor and release Colab GPUs from the dashboard alone.
* **Two ways in:** the built-in chat, and a local API that VS Code Continue/Cline, Open WebUI,
  AnythingLLM and scripts use as if Ollama were installed.
* **Know before you pull:** a GPU & Model Guide that shows which models fit which GPU at which
  context length, expected and measured speed, and what each GPU costs per hour.
* **Protect compute units:** idle shutdown, stop on sleep/shutdown/quit, a dead-man's switch on the
  VM, crash recovery, a minimum balance and an optional per-session cap.
* **Windows-first:** one double-click to install and run; tray icon; shortcuts.
* **Private:** everything binds to `127.0.0.1`; no analytics or outside requests besides Google.

### 2.2 Non-Goals
* Exposure to the network or other users. Both servers bind to loopback only.
* macOS/Linux packaging in v1 (the code runs there for development, without the tray).
* Getting around Colab's terms, idle reclaim or 24-hour runtime limit.
* A standalone `.exe`.

---

## 3. System Architecture

```text
+--------------------------------------------------------------------+
|                         WINDOWS 10/11 PC                            |
|  Browser (127.0.0.1:7860)        Other apps (VS Code, Open WebUI…)  |
|          |                                   |                      |
|  +-------v-----------------------------------v-------------------+  |
|  |               One Python process (asyncio)                    |  |
|  |  uvicorn #1 :7860  FastAPI + Gradio 6 (loopback Host check)   |  |
|  |  uvicorn #2 :11434 Proxy: API key, Host/Origin allowlists,     |  |
|  |                    wake-on-request, capture, offline answers   |  |
|  |  AppController (the only thing UI, tray and proxy talk to)    |  |
|  |   ├─ RuntimeManager (state machine) ─ Backend interface        |  |
|  |   │      ColabBackend · LocalOllamaBackend · FakeBackend       |  |
|  |   ├─ Guardians: idle, budget, heartbeat, balance               |  |
|  |   ├─ Store: SQLite history.db   ├─ Catalog: models/GPU fit    |  |
|  |   └─ EventBus → toasts, tray notifications                     |  |
|  |  Tray thread (pystray) · Hidden window (shutdown/sleep msgs)   |  |
|  +------------------------------+--------------------------------+  |
+---------------------------------|-----------------------------------+
                                  | HTTPS/WSS, Google-authenticated
+---------------------------------v-----------------------------------+
|                 GOOGLE COLAB GPU RUNTIME                            |
|  busy kernel cell: ollama serve supervisor · heartbeat listener     |
|  (dead-man's switch, 10 min) · metrics (nvidia-smi, /api/ps)        |
+---------------------------------------------------------------------+
```

**Transport.** No public tunnels (ngrok etc.). The connection uses Colab's authenticated runtime
proxy (`connectionInfo` URL + proxy token, refreshed ≥5 min before its ~1 h expiry), with SSH over
`wss://…/colab/ssh` or a kernel relay as fallbacks. The Phase 0 spike (`spikes/colab_spike.py`)
decides which.

---

## 4. Prerequisites & Google setup

1. An active **Google AI Pro** subscription (compute units, 90-day rollover).
2. Windows 10 build 19041+ or Windows 11. Python is **not** a prerequisite; the launcher installs it.
3. Google setup, done once in the app's **Setup** tab with `gcloud`; each command is shown before it runs:
   1. Install `gcloud` if missing (`winget install Google.CloudSDK`).
   2. `gcloud auth login`.
   3. Create (`colab-ollama-bridge-<random>`) or pick a Cloud project.
   4. `gcloud services enable colaboratory.googleapis.com`.
   5. `gcloud auth application-default login --scopes=openid,…/cloud-platform,…/userinfo.email,…/colaboratory`.
   6. `gcloud auth application-default set-quota-project <project>`.

**Security trade-off (shown in the wizard).** `gcloud`'s refresh token includes the broad
`cloud-platform` scope and sits in `%APPDATA%\gcloud\`, readable by the user's programs, as for any
`gcloud` user. Mitigations: tokens sent to the VM are limited to `colaboratory` and expire within an
hour; **Sign out and revoke** runs `gcloud auth application-default revoke`; secrets are redacted
from logs. **Advanced:** use your own Desktop OAuth client (`credentials.json`, least privilege).

---

## 5. Functional Requirements

### 5.1 Feature 1: Dashboard + local API
* **FR-1.1** Start the proxy on `127.0.0.1:11434` and the dashboard on `127.0.0.1:7860` in one process.
  If 11434 is taken (e.g. by a local Ollama), use **11435** and say so; never take the port from
  another program (`SO_EXCLUSIVEADDRUSE` on Windows).
* **FR-1.2** Open the default browser once both servers answer health checks. Launching again opens
  the running instance's dashboard instead of starting a second copy.
* **FR-1.3** Forward **every** path to Ollama on the runtime, streaming NDJSON and SSE unbuffered.
* **FR-1.4** **API key** required by default (`Authorization: Bearer` or `x-api-key`, constant-time
  compare). Generated on first run, stored in Windows Credential Manager, regenerable, can be turned
  off. The dashboard calls the controller in-process and needs no key.
* **FR-1.5** **Host-header allowlist** (loopback names, plus `host.docker.internal` on the proxy) to
  block DNS rebinding; **Origin allowlist** (empty by default, editable) to block web pages.
* **FR-1.6** **Offline answers** at 0 units while no GPU runs: `/api/tags`, `/v1/models`,
  `/api/version`, `/api/ps`, `/api/show` from cache; inference gets an Ollama-shaped 503 with
  `Retry-After` and a reason.
* **FR-1.7** Sidebar shows the Ollama URL, the `/v1` URL and the key, each with a copy button; the
  API & Logs tab has config snippets (Continue, Cline, Open WebUI incl. Docker, Python `openai`, `curl`).

### 5.2 Feature 2: Status header
* **FR-2.1** A header refreshed every **5 s** shows: state (`GPU off`, `Waiting for a GPU`,
  `Starting GPU`, `Installing Ollama`, `Downloading model`, `Ready`, `Stopping`, `Error`,
  `Reclaimed by Colab`, `Signed out`), GPU name, VRAM used/total, last tok/s, session time,
  **units used this session** (live, or `~` estimated), **balance** with hours left at the current
  rate, requests in flight / idle time, the local API address.
* **FR-2.2** tok/s comes from Ollama's `eval_count / eval_duration` (native), or is timed at the
  proxy for `/v1`; TTFT is measured at the proxy.
* **FR-2.3** Balance and burn rate are polled from Colab every 60 s. When it reports the session
  as expired, the state becomes `Signed out` and the Setup tab is offered.

### 5.3 Feature 3: Compute-unit protection
* **FR-3.1 Idle shutdown.** No inference request or pull (from the dashboard or the API) for the
  set time (15/30/60 min/off; default **30**) → a 60-second warning (toast + tray), then release.
  Never while a request is in flight.
* **FR-3.2 Dead-man's switch.** The app sends a heartbeat every 15 s (it also carries metrics). The
  VM ends itself after **10 min** without one, so a crash, power cut or killed process can't
  leave it running. Last resort if the self-delete fails: stop Ollama and end the busy cell so
  Colab's ~90-min idle reclaim applies.
* **FR-3.3 Exit and Windows events.** The runtime is released on: **Stop & release GPU**; tray
  **Release GPU & quit**; Ctrl+C/console close; Windows shutdown, restart and sign-out (the app
  shows a shutdown-block reason while releasing, within ~20 s); **sleep** (default on; if Windows
  doesn't allow enough time, release is retried on resume). Release always happens before servers stop.
* **FR-3.4 Crash recovery.** The runtime ID is saved to disk. On next launch, a runtime this app
  left behind is released; other runtimes on the account (e.g. an open notebook) are reported, never deleted.
* **FR-3.5 Budget guard.** Refuse to start below a **minimum balance** (default 5 units). Optional
  **per-session cap** in units, with a warning before it stops the runtime.
* **FR-3.6 Wake-on-request.** If auto-start is on, an inference request (`/api/chat`, `/api/generate`,
  `/api/embed`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`) starts the GPU. The
  request waits up to `wake_wait_seconds` (default 300; SSE clients get keep-alive comments), else
  gets 503 + `Retry-After`. Not within **5 min** of an idle stop unless from the dashboard. The
  budget guard applies. A toast and a tray notification name the app that woke it.
* **FR-3.7 Token refresh.** The runtime proxy token is refreshed at least 5 min before it expires.

### 5.4 Feature 4: Models
* **FR-4.1** One **Model** box: a dropdown of presets that **fit the current (or chosen) GPU at the
  chosen context length**, labelled "name · size · max context", which also accepts any Ollama tag.
* **FR-4.2** **Load model** pulls with progress streamed to the UI; a chat with a model that isn't
  on the GPU pulls it first.
* **FR-4.3** Ollama on the VM runs with `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`,
  `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_MAX_LOADED_MODELS=1`.
* **FR-4.4** The catalog (`models.json`, `gpus.json`) records download sizes and attention layouts
  read from the registry; `scripts/refresh_catalog.py` updates it and fails on a tag that no longer exists.

Presets (December 2026): `qwen3.6:27b` (default), `qwen3-coder:30b`, `gemma4:26b`, `gemma4:31b`,
`devstral:24b`, `deepseek-r1:32b`, `gpt-oss:20b`, `qwen3:8b`, `qwen3.6:27b-q8_0`, `llama3.3:70b`,
`deepseek-r1:70b`, `gpt-oss:120b`, `llama4:16x17b`, `qwen3.5:122b`, `qwen3-embedding:0.6b`.
Which fit where is computed, not listed by hand.

### 5.5 Feature 5: Windows app
* **FR-5.1** The Python process owns everything (servers, timers, database, Windows hooks); closing
  the browser tab changes nothing.
* **FR-5.2** **Tray icon** whose dot shows the state (grey off, amber busy, green ready, red error);
  tooltip with state and balance. Menu: **Open dashboard** (default, on click), status line,
  **Start GPU**, **Stop & release GPU**, **Auto-start on request** (checkable), **Copy local API
  address**, **Release GPU & quit**. Windows notifications for wake, idle warning, budget warning
  and stop, reclaim and sign-out (also shown as dashboard toasts).
* **FR-5.3** A hidden top-level window receives `WM_QUERYENDSESSION`/`WM_ENDSESSION` and
  `WM_POWERBROADCAST` (`PBT_APMSUSPEND`, resume), registered with `RegisterSuspendResumeNotification`;
  a console control handler covers runs from a terminal.
* **FR-5.4** `run_windows.bat`: installs `uv` if missing (`winget install astral-sh.uv`, else Astral's
  installer pinned to a version), `uv sync --frozen`, then starts with `pythonw` (no console).
  Options: `--console`, `--setup-only`. `install_shortcut.ps1` creates desktop and Start-menu
  shortcuts (`-Startup` to start with Windows) with the app's icon.
* **FR-5.5** Single instance per user (lock file); a second launch opens the dashboard.

### 5.6 Feature 6: History and chat controls
* **FR-6.1** Conversations, messages, model, source and token metrics in
  `%APPDATA%\GC-Labs\history.db` (SQLite).
* **FR-6.2** History list with search, **New chat**, **Delete**, **Export** (`.md`).
* **FR-6.3** **Parameters**: system prompt presets (None, Helpful assistant, Coding assistant,
  Explain simply) plus a free-text system prompt, temperature (0.0–1.5, default 0.7), context length
  (4k–128k, with a warning when it doesn't fit the GPU), **Show thinking** (rendered as a
  collapsible block; retried without thinking if the model doesn't support it).
* **FR-6.4** **External apps' chats** (`/api/chat`, `/v1/chat/completions`) are saved as threads,
  tagged with the source detected from `User-Agent`. Each request is matched to an existing thread
  by its message prefix, so one conversation stays one thread. Autocomplete/fill-in-the-middle go
  to the request log only (a setting can save them).
* **FR-6.5** A reply stopped half-way is saved as far as it got.

### 5.7 Feature 7: GPU & Model Guide tab
* **FR-7.1** A top-level tab **GPU & Model Guide** next to **Chat**, **API & Logs** and **Setup**.
* **FR-7.2** Cards for each GPU the account can use: memory, bandwidth, units/hour (live when
  running), hours the balance buys.
* **FR-7.3** **Show models for** (GPU) and **Context length** pick a table of fitting models: use
  case, tag, download size, memory needed at that context, estimated tok/s, why it fits. Click a
  row → **Load selected model** switches to Chat and pulls it.
* **FR-7.4** **Speed on every GPU** table with estimates labelled as such, next to **your
  measured** results; A100 results are filed as A100-40 or A100-80 per the card received.
* **FR-7.5** **Run speed test** (10 s): a standard prompt on the loaded model; records TTFT and tok/s
  in the `benchmarks` table.

### 5.8 Feature 8: API & Logs and Setup tabs
* **FR-8.1** Request log: time, client, path, model, tokens, tok/s, status; app log tail (redacted).
* **FR-8.2** Setup tab as in §4, opened automatically while the Colab backend has no working credential.

---

## 6. User Interface Layout

```text
+------------------------+----------------------------------------------------------------------+
| ◼ GC-Labs              |  ● Ready  [simulated GPU]                                            |
|                        |  GPU                 VRAM     Speed   Session Units Balance Local API|
| GPU  (hidden while on) |  NVIDIA L4 · Standard 17.4/22 48.2/s  0:42:10 2.10  183.4   127.0…   |
| [ Auto (best avail.) ▾]|----------------------------------------------------------------------|
| [ Start GPU ]  ← or    |  Chat   GPU & Model Guide   API & Logs   Setup                       |
| [ Stop & release GPU ] |  ‾‾‾‾                                                                |
|                        |  [ New chat ]            | +-------------------------------------+  |
| Model                  |  [ Search chats ]        | |                 Explain a KV cache… | |
| [ Qwen 3.6 27B · 18 GB▾]|  Refactor FastAPI…      | | ▸ Thinking                          | |
| [ Load model ] (ready) |  VS Code · 16 Dec 14:02  | | A KV cache stores…                  | |
| Downloading… 71%       |  Debug tray icon         | +-------------------------------------+  |
| ---------------------- |  Dashboard · 15 Dec      |  qwen3.6:27b · 48.2 tokens/s             |
| Local API            › |  [Delete] [Export]       | [ Message (Enter to send)…        ➤ ■ ]  |
| ---------------------- |  Parameters            › |                                          |
| Protections          › |                          |                                          |
+------------------------+----------------------------------------------------------------------+
```

Visual system: one neutral palette (cool grey ground `#eef0f3`, white panels, near-black ink
`#0b0c0e`) with one accent, cobalt `#1f2de6` (`#5b8cff` in dark mode), used only for the main
button, focus rings, links, checks and progress. Figtree for text and JetBrains Mono for URLs,
keys, tags and code, both bundled with the app. Panels are white with a 1px hairline and 8px
corners, without shadows. Labels are 13px in sentence case. One filled button per view: Start GPU
and Stop & release GPU swap places with the GPU's state. Buttons step up 1px on hover and press
down on click; focus shows a 2px ring; nothing moves under reduced motion. Dark mode follows the
Windows setting. Notifications appear bottom-right, clear of the status bar.

Progressive disclosure: controls appear only when they can be used. While the GPU is off, the
header shows only the balance and the local API; the GPU, memory, session and units figures appear
once a GPU runs, and speed once it has been measured. The GPU picker hides while one runs (it can't
change then), **Load model** and the Guide's **Run speed test** appear once the GPU is ready, Delete
and Export appear once a chat is open, the setup steps hide once setup is complete, and rarely
changed settings (API-key requirement, browser origins, the Google Cloud project) sit in collapsed
sections.

GPU strength: every GPU carries a grade from 1 to 5, combining memory (which models fit) and
bandwidth (how fast they run): T4 *Basic*, L4 *Standard*, A100 40 GB *Strong*, A100 80 GB and G4
*Very strong*, H100 *Maximum*. The sidebar list, the Guide's cards (five bars) and GPU switch, the
header and the tray show it.

---

## 7. Security & Privacy
* **Loopback only.** Both servers bind to `127.0.0.1`; settings reject any other address.
* **Local API protection:** API key (default on), Host allowlist (anti-DNS-rebinding), Origin
  allowlist (anti-web-page), exclusive port binding.
* **Dashboard protection:** loopback Host check; no key needed because it isn't reachable off the PC.
* **Secrets:** API key in Windows Credential Manager (`keyring`), DPAPI-protected file fallback.
  Google credentials via `gcloud` ADC (see §4). Tokens and keys are redacted from all logs and
  diagnostic reports. `credentials.json`, `spike_report.json` and similar are git-ignored.
* **No telemetry:** Gradio analytics and Hugging Face telemetry are disabled, fonts are local; the
  only outside connections are to Google (and the Ollama registry when a model is pulled on the VM).

---

## 8. Repository & build

```text
colab-ui/
├── run_windows.bat · install_shortcut.ps1 · pyproject.toml · uv.lock · README.md
├── spikes/colab_spike.py             # Phase 0 go/no-go script (user-run)
├── scripts/refresh_catalog.py
├── src/colab_bridge/
│   ├── __main__.py · runner.py · controller.py · config.py · events.py · chat.py · logging_setup.py
│   ├── auth/      secrets.py · gcloud_wizard.py
│   ├── backends/  base.py · fake.py · fake_ollama.py · local.py · colab.py (Phase 2A)
│   ├── runtime/   state.py · manager.py
│   ├── guardians/ activity.py · idle.py · budget.py · monitors.py
│   ├── proxy/     server.py · security.py · capture.py · wake.py
│   ├── catalog/   models.json · gpus.json · catalog.py · fit.py · gguf.py · benchmark.py
│   ├── store/     db.py · export.py
│   ├── ui/        app.py · theme.py · views.py · sidebar.py · chat_tab.py · guide_tab.py · logs_tab.py · wizard.py
│   └── win/       tray.py · lifecycle.py · power.py · single_instance.py
├── tests/                             # run against FakeBackend; CI on Windows and Linux
└── docs/  PRD_v1.1_original.md · PRD_v1.2.md · PLAN.md
```

Milestones are in [`PLAN.md`](PLAN.md): Phase 0 spike → 1 foundations → 2 Colab backend, proxy,
guardians → 3 dashboard → 4 Windows integration → 5 acceptance on real Colab.

---

## 9. Acceptance Criteria
1. `run_windows.bat` on a clean machine: the tray icon appears and the browser opens to
   `127.0.0.1:7860` once both servers are healthy (target: 10 s after the first-run install).
2. On first run the Setup tab completes Google setup without leaving the app (other than Google's
   sign-in pages).
3. **Start GPU** (Auto or L4) reaches `Ready` with the default model, no Colab tab open; the header
   shows the live balance and burn rate.
4. The Guide tab lists only GPUs the account can use; **Load selected model** pulls and activates
   the model; **Run speed test** stores a result.
5. A dashboard prompt streams, the thinking block renders, the header updates VRAM and tok/s.
6. VS Code Continue (or the `openai` SDK) on `http://127.0.0.1:11434/v1` **with the key** streams
   completions, and the conversation appears in history tagged with its source. Without the key → 401.
7. With the GPU off and auto-start on, an external request wakes it; with auto-start off, it gets a
   clear 503.
8. In each case Colab then shows zero runtimes: (a) idle timeout; (b) tray **Release GPU & quit**;
   (c) the process is killed in Task Manager → gone within 10 min; (d) the PC sleeps; (e) Windows
   restarts; (f) a launch after a crash releases the runtime left behind.
9. A request to `127.0.0.1:11434` from a web page origin, or with a foreign Host header, is rejected.
