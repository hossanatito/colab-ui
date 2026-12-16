# Product Requirements Document (PRD)
## Project Name: **Colab-Ollama Bridge & Desktop GUI (Windows)**
**Version:** 1.1  
**Target Platform:** Windows 10 / Windows 11 (x64)  
**Primary Tech Stack:** Python 3.11+, Gradio 5.x, FastAPI/Uvicorn, Google Colab REST API (`colaboratory.googleapis.com`), `jupyter_client`

---

## 1. Executive Summary
**Colab-Ollama Bridge** is a locally hosted Windows application with a browser-based Gradio GUI that orchestrates remote GPU compute from a user's **Google AI Pro** subscription (200 compute units/month). 

Instead of manually opening Google Colab notebooks, installing Ollama via shell cells, and copying temporary tunnel URLs, the user launches one local Python application. The app authenticates via Google OAuth 2.0, provisions an NVIDIA L4 or A100 runtime headlessly via the official Google Colab REST API, configures Ollama over the authenticated Jupyter WebSocket, exposes a local OpenAI/Ollama-compatible proxy on `http://localhost:11434`, and serves a full-featured Gradio chat, telemetry, and GPU benchmark guide dashboard at `http://localhost:7860`.

---

## 2. Goals & Non-Goals

### 2.1 Goals
* **Zero-Browser-Notebook Workflow:** Provision, configure, monitor, and terminate Colab GPU runtimes purely through the local Gradio dashboard.
* **Dual-Mode Inference:** Provide both a built-in Gradio chat interface (`localhost:7860`) and a transparent local REST proxy (`localhost:11434`) so Windows apps (VS Code Continue/Cline, Open WebUI, AnythingLLM, Python scripts) can use the remote GPU as if Ollama were running locally.
* **Built-In Hardware & Model Reference:** Give users an interactive **GPU Benchmarks & Model Guide** tab inside the app so they can compare expected `tokens/sec` speeds, VRAM footprints, CCU burn rates, and one-click pull recommended models for L4, A100 (40GB), and A100 (80GB).
* **Compute Unit Protection:** Prevent accidental drainage of the user's 200 monthly compute units via real-time burn-rate estimation, idle auto-shutdown timers, and process exit hooks (`atexit` / Windows `CTRL_CLOSE_EVENT`).
* **Windows-First Packaging:** Support simple `.bat` launcher execution as well as single-folder Windows executable packaging via `PyInstaller`.

### 2.2 Non-Goals
* Public internet exposure or multi-user SaaS hosting (all endpoints bind strictly to `127.0.0.1`).
* Supporting macOS or Linux native packaging in v1.0.
* Bypassing Google Colab Terms of Service or idle limits when the user's PC is powered off/asleep.

---

## 3. System Architecture

```text
+-------------------------------------------------------------------+
|                        WINDOWS 10/11 HOST                         |
|                                                                   |
|  +-----------------------+      +------------------------------+  |
|  |   Default Browser     |      | External Local Apps          |  |
|  |  (localhost:7860)     |      | (VS Code, Cline, Python SDK) |  |
|  +-----------+-----------+      +--------------+---------------+  |
|              |                                 |                  |
|              v                                 v                  |
|  +-------------------------------------------------------------+  |
|  |              Python Orchestrator Process                    |  |
|  |  +-------------------+   +-------------------------------+  |  |
|  |  |   Gradio 5 UI     |   | FastAPI Local Proxy (:11434)  |  |  |
|  |  | - Chat Tab        |   +---------------+---------------+  |  |
|  |  | - GPU Guide Tab   |                   |                  |  |
|  |  | - API & Logs Tab  |                   |                  |  |
|  |  +---------+---------+                   |                  |  |
|  |            +---------------+-------------+                  |  |
|  |                            v                                |  |
|  |  +-------------------------------------------------------+  |  |
|  |  | Colab Runtime Manager & Jupyter Kernel Client         |  |  |
|  |  | - Google OAuth2 (Windows Credential Manager / Token)  |  |  |
|  |  | - REST Client (runtimes.create / get / delete)        |  |  |
|  |  | - Token Auto-Refresher & Idle Watchdog Thread         |  |  |
|  |  | - SQLite Chat History Store & Benchmark Catalog       |  |  |
|  |  +-------------------------+-----------------------------+  |  |
|  +----------------------------|--------------------------------+  |
+-------------------------------|-----------------------------------+
                                | HTTPS / WSS (X-Colab-Runtime-Proxy-Token)
                                v
+-------------------------------------------------------------------+
|                   GOOGLE COLAB GPU RUNTIME                        |
|  +-----------------------+      +------------------------------+  |
|  | Jupyter Server Proxy  | ---> | Ollama Daemon (127.0.0.1)    |  |
|  | (Authenticated WSS)   |      | + Flash Attention + Q8 KV    |  |
|  +-----------------------+      +------------------------------+  |
+-------------------------------------------------------------------+
```

### Transport Strategy (No Third-Party Public Tunnels Required)
Rather than relying on unauthenticated public tunnels (ngrok/Pinggy), the local FastAPI proxy (`127.0.0.1:11434`) communicates directly with the Colab runtime using Google's authenticated `connectionInfo` URL and `X-Colab-Runtime-Proxy-Token` header (either via Colab's built-in HTTP port-forwarding proxy endpoint `/proxy/11434/` or multiplexed over the authenticated Jupyter WebSocket channel). This keeps traffic encrypted and authenticated end-to-end with Google OAuth.

---

## 4. Phase 0: Prerequisites & Google Cloud Setup
*Must be completed once by the user before first launch (and documented inside the app's Setup Wizard).*

1. **Google Account Eligibility:** Active **Google AI Pro** subscription (provides 200 CCUs/month with 90-day rollover).
2. **Google Cloud Console Configuration:**
   * Navigate to [console.cloud.google.com](https://console.cloud.google.com) and create a new project (e.g., `colab-ollama-bridge`).
   * Go to **APIs & Services > Library**, search for **Colaboratory API** (`colaboratory.googleapis.com`), and click **Enable**.
   * Go to **APIs & Services > OAuth consent screen**:
     * Select **External** (or Internal if Workspace) and fill in App Name (`Colab Ollama Bridge`) and developer contact email.
     * Add the scope: `https://www.googleapis.com/auth/colaboratory`.
     * Under **Test users**, add your Google AI Pro email address.
   * Go to **APIs & Services > Credentials > Create Credentials > OAuth client ID**:
     * Application type: **Desktop app**.
     * Download the JSON file and save it to the application directory as `credentials.json`.
3. **Windows Environment:**
   * Windows 10 (build 19041+) or Windows 11.
   * Python 3.11 or 3.12 installed (or standalone PyInstaller release).

---

## 5. Functional Requirements (Features 1–7)

### 5.1 Feature 1: Dual-Mode Access (Gradio UI + Local `11434` Bridge)
* **FR-1.1:** Launch a FastAPI server bound to `127.0.0.1:11434` concurrently with the Gradio web UI on `127.0.0.1:7860`.
* **FR-1.2:** Automatically open the user's default Windows browser to `http://127.0.0.1:7860` once both local servers pass health checks.
* **FR-1.3:** Proxy all standard Ollama endpoints (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/embeddings`) and OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/models`) transparently to the active Colab runtime, supporting Server-Sent Events (SSE) token streaming.
* **FR-1.4:** Provide a one-click **"Copy Local Endpoint"** button in the UI (`http://localhost:11434` and `http://localhost:11434/v1`) with connection status badge (`Online / Offline`).

### 5.2 Feature 2: Live Compute Unit & Telemetry Bar
* **FR-2.1:** Display a persistent top header bar in Gradio updating every **5 seconds** via `gr.Timer`:
  * **Runtime Status:** `Disconnected` | `Provisioning` | `Installing Ollama` | `Pulling Model` | `Ready`
  * **Hardware Spec:** Active GPU name (`NVIDIA L4`, `NVIDIA A100-SXM4-40GB`, `NVIDIA A100-SXM4-80GB`) and CPU/System RAM.
  * **VRAM Meter:** Used VRAM vs. Total VRAM (e.g., `17.2 / 24.0 GB`) queried via `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`.
  * **Inference Speed:** Live **tokens/sec** (`eval_count / eval_duration`) extracted from the last Ollama response metadata.
  * **Session Burn Estimator:** Live session timer (`HH:MM:SS`) multiplied by the hardware's estimated CCU/hr rate (~1.7/hr for L4, ~6.0/hr for A100-40GB, ~7.8/hr for A100-80GB) to display estimated units consumed in the current session.

### 5.3 Feature 3: Smart Idle Auto-Shutdown & Keep-Alive Toggle
* **FR-3.1:** **Keep-Alive Heartbeat Toggle (Default: ON while window open):** Dispatches a lightweight authenticated ping (`GET /api/tags` + Jupyter kernel heartbeat) every **4 minutes** so Colab does not reclaim the runtime while the user is reading output or coding in VS Code.
* **FR-3.2:** **Idle Auto-Kill Watchdog:** Tracks timestamp of the last inference request (from either Gradio UI or `localhost:11434` proxy). If no inference occurs for a user-configurable threshold (default: **30 minutes**; options: `15m`, `30m`, `60m`, `Disabled`), display a 60-second warning banner and automatically call `runtimes.delete` to terminate the VM.
* **FR-3.3:** **Graceful & Forced Exit Cleanup:** Register Windows console control handlers (`win32api.SetConsoleCtrlHandler` / `atexit`) and a prominent **"Stop & Release GPU"** red button in the UI that immediately calls `DELETE /v1beta/runtimes/{runtimeId}` before exiting.
* **FR-3.4:** **Proxy Token Auto-Refresh:** Background worker checks `connectionInfo.expireTime` every 60 seconds and calls `runtimes.get` to refresh `X-Colab-Runtime-Proxy-Token` at least 5 minutes prior to expiration.

### 5.4 Feature 4: One-Click Model Preset Manager
* **FR-4.1:** Dynamically filter recommended models based on the currently attached GPU's VRAM capacity:
  * **L4 (24 GB) Presets:** `qwen3.6:27b`, `qwen3-coder:30b`, `gemma4:26b`, `gemma4:31b`, `devstral:24b`, `deepseek-r1:32b`.
  * **A100 (40 GB) Presets:** All L4 presets plus `qwen3.6:27b-q8_0`, `llama3.3:70b`, `deepseek-r1:70b`.
  * **A100 (80 GB) Presets:** All above plus `gpt-oss:120b`, `llama4:16x17b`, `qwen3.5:122b`.
* **FR-4.2:** Include a **Custom Ollama Tag** text input (e.g., `mistral-small:24b`) and a **"Pull / Switch Model"** button that streams download progress bars directly into the UI.
* **FR-4.3:** Automatically configure Ollama environment variables on the Colab VM before launch:
  * `OLLAMA_FLASH_ATTENTION=1`
  * `OLLAMA_KV_CACHE_TYPE=q8_0`
  * `OLLAMA_KEEP_ALIVE=-1`

### 5.5 Feature 5: Browser Window & Windows Packaging
* **FR-5.1:** All features work identically in Browser Mode because the Python backend owns the FastAPI proxy, timers, token refreshers, SQLite database, and Windows process hooks.
* **FR-5.2:** Provide a **Windows System Tray Icon** (`pystray`) alongside the browser UI so closing the browser tab does *not* accidentally orphan the Python background server without warning; tray menu includes *Open Dashboard*, *Active GPU Status*, and *Kill Runtime & Quit*.
* **FR-5.3:** Include a `build_windows.bat` script using `PyInstaller` to bundle the app into a standalone `ColabOllamaBridge.exe` folder with desktop shortcut creation.

### 5.6 Feature 6: Local Conversation History & Inference Controls
* **FR-6.1:** Persist all conversations, messages, model tags, and token metrics locally in `%APPDATA%\ColabOllamaBridge\history.db` (SQLite).
* **FR-6.2:** Left sidebar in Gradio displaying searchable past chat threads with **New Chat**, **Delete**, and **Export to Markdown (`.md`)** buttons.
* **FR-6.3:** Collapsible **Model Parameters** accordion in the UI:
  * **System Prompt** preset selector (*Default Assistant*, *Senior Windows/Python Engineer*, *Concise Code Reviewer*, *Custom*).
  * **Temperature** slider (`0.0` – `1.5`, default `0.7`).
  * **Context Length (`num_ctx`)** dropdown (`4096`, `8192`, `16384`, `32768`, `65536`).
  * **Thinking / Reasoning Mode** toggle that renders `<think>` blocks inside collapsible accordions in the chat bubble.

### 5.7 Feature 7: GPU Benchmarks & Model Compatibility Guide Page (Dedicated Tab)
* **FR-7.1:** Add a dedicated top-level tab in the main Gradio workspace titled **`GPU & Model Guide`** right next to `Chat` and `Local API & Logs`.
* **FR-7.2:** **Interactive GPU Filter & Compute Unit Calculator:**
  * Selector pills to filter by GPU tier (`All GPUs`, `NVIDIA L4 (24 GB)`, `NVIDIA A100 (40 GB)`, `NVIDIA A100 (80 GB)`), displaying each GPU's memory bandwidth (`300 GB/s` vs `1,555–2,039 GB/s`), hourly CCU burn rate, and estimated hours per 200 monthly units.
* **FR-7.3:** **Expected Throughput (`tokens/sec`) Benchmark Table:**
  * Structured comparison table showing estimated generation speed (`tok/s`) across model classes (4-bit quantized) for L4 vs. A100, alongside a live comparison badge showing the user's **Actual Measured Speed** from their current session:
    * *Small / Sparse MoE (e.g., Gemma 4 E2B, Qwen3-Coder 30B-A3B):* L4 `~75–115 tok/s` | A100 `~130–180+ tok/s`
    * *8B – 12B Dense (e.g., Llama 3.1 8B, Gemma 4 12B):* L4 `~40–55 tok/s` | A100 `~75–110 tok/s`
    * *14B – 24B Dense (e.g., Qwen 2.5 14B, Devstral 24B):* L4 `~20–30 tok/s` | A100 `~60–85 tok/s`
    * *27B – 32B Dense (e.g., Qwen 3.6 27B, Gemma 4 31B):* L4 `~14–20 tok/s` | A100 `~45–65 tok/s`
    * *70B Dense (e.g., Llama 3.3 70B, DeepSeek-R1 70B):* L4 `Won't fit` | A100 `~25–40 tok/s`
    * *109B – 120B MoE (e.g., GPT-OSS 120B, Llama 4 Scout):* L4 `Won't fit` | A100 (80GB) `~55–85 tok/s`
* **FR-7.4:** **Curated Best-Fit Models Table with One-Click Load:**
  * Displays recommended models per GPU tier with columns: **Use Case**, **Model Name**, **Ollama Pull Tag**, **VRAM Footprint**, **Est. Speed**, and **Why It Fits Best**.
  * Clicking any row (or a **"Load Selected Model"** button beneath the table) automatically populates the active model tag, switches to the `Chat` tab, and triggers `ollama pull` on the connected GPU runtime.
* **FR-7.5:** **Built-In Micro-Benchmark Runner (`Run 10s Speed Test`):**
  * Optional button on the Guide page that sends a standardized prompt to the currently loaded model and logs the exact `eval_count / eval_duration` (`tok/s`) and Time-to-First-Token (`TTFT` in ms) directly into the benchmark comparison view.

---

## 6. User Interface Layout (Gradio 5 Wireframe)

```text
+---------------------------------------------------------------------------------------------------+
| [Status: READY] | GPU: NVIDIA L4 (24GB) | VRAM: 17.4/24.0 GB | Speed: 48.2 tok/s | Est: 0.42 CCU  |
+---------------------------------------------------------------------------------------------------+
| SIDEBAR (Left 25%)                        | MAIN WORKSPACE (Right 75%)                            |
|                                           |                                                       |
| [ + New Chat ]                            |  [ Chat ]   [ GPU & Model Guide ]   [ API & Logs ]    |
|                                           |  ===================================================  |
| -- Runtime Control --                     |  (Active Tab: GPU & Model Guide)                    |
| Account: user@gmail.com [Sign Out]        |                                                       |
| Accelerator: [ L4 (24GB) v ]              |  Filter Tier: (o) All  ( ) L4 24GB  ( ) A100 40/80GB   |
| [ Start GPU Runtime ] [ Stop & Release ]  |  +-------------------------------------------------+  |
|                                           |  | Expected Tokens/Sec by Model Size (Q4)        |  |
| -- Model Selector --                      |  | Model Class       | L4 (24GB)    | A100 (40/80GB) |  |
| Preset: [ qwen3.6:27b (17GB) v ]          |  | Small / MoE 30B   | 75-115 tok/s | 130-180+ tok/s |  |
| Custom Tag: [________________] [ Pull ]   |  | 27B - 32B Dense   | 14-20 tok/s  | 45-65 tok/s    |  |
|                                           |  | 70B Dense         | Won't fit    | 25-40 tok/s    |  |
| -- Protection & Proxy --                  |  +-------------------------------------------------+  |
| Local Proxy: http://localhost:11434 [Copy]|                                                       |
| [x] Keep-Alive Heartbeat                  |  +-------------------------------------------------+  |
| Idle Auto-Kill: [ 30 mins v ]             |  | Best Open-Source Models for Colab               |  |
|                                           |  | Use Case   | Tag             | VRAM  | Est. Speed |  |
| -- Chat History --                        |  | All-Around | qwen3.6:27b     | 17 GB | 16 tok/s   |  |
| > Refactoring FastAPI middleware...         |  | Fast Code  | qwen3-coder:30b | 19 GB | 85 tok/s   |  |
| > Debug Windows PyInstaller spec...       |  | Multimodal | gemma4:26b      | 17 GB | 70 tok/s   |  |
| [ Export .md ]                            |  +-------------------------------------------------+  |
|                                           |  [ Load Selected Model ]   [ Run 10s Speed Test ]     |
+---------------------------------------------------------------------------------------------------+
```

---

## 7. Security & Credential Handling (Windows)
* **OAuth Token Storage:** Store the encrypted OAuth refresh token in Windows Credential Manager via the `keyring` Python library (fallback to DPAPI-protected local file in `%APPDATA%\ColabOllamaBridge\token.dat`).
* **Localhost Isolation:** Bind both FastAPI (`11434`) and Gradio (`7860`) strictly to `127.0.0.1` so no other device on the local Wi-Fi/LAN can access the bridge.
* **No Hardcoded Secrets:** `credentials.json` is loaded locally at runtime and excluded via `.gitignore`.

---

## 8. Implementation Roadmap & File Structure

### 8.1 Proposed Repository Structure
```text
colab-ollama-bridge/
├── app.py                  # Main entrypoint (starts FastAPI, Tray icon, & Gradio)
├── colab_api.py            # Google OAuth2 + Colab REST API (create/get/delete runtime)
├── jupyter_bridge.py       # Remote Jupyter WebSocket execution & Ollama bootstrapper
├── proxy_server.py         # FastAPI local bridge (localhost:11434 -> Colab Ollama)
├── telemetry.py            # nvidia-smi poller, tok/s tracker, & CCU burn estimator
├── benchmarks_data.py      # GPU tok/s matrix, model presets, & micro-benchmark runner
├── database.py             # SQLite conversation persistence & Markdown exporter
├── ui.py                   # Gradio 5 layout (Chat, GPU Guide, & Logs tabs)
├── tray.py                 # Windows System Tray integration (pystray)
├── requirements.txt        # Pinned Windows dependencies
├── run_windows.bat         # One-click Windows launcher
├── build_windows.bat       # PyInstaller standalone .exe builder
└── README.md               # Phase 0 Google Cloud setup & quickstart guide
```

### 8.2 Build Milestones
1. **Milestone 1 (Auth & Runtime Lifecycle):** Implement `colab_api.py` and `jupyter_bridge.py` to authenticate via Google OAuth, provision an L4 runtime, install Ollama, and cleanly delete the runtime on exit.
2. **Milestone 2 (Local Proxy Bridge):** Implement `proxy_server.py` on `127.0.0.1:11434` with streaming SSE support and verify connectivity using `curl` and the `openai` Python SDK.
3. **Milestone 3 (Gradio UI, Benchmarks Guide & Telemetry):** Build `ui.py`, `benchmarks_data.py`, `telemetry.py`, and `database.py` with live VRAM/CCU stats, the dedicated `GPU & Model Guide` tab with one-click model loading, reasoning block rendering, and SQLite chat history.
4. **Milestone 4 (Windows Polish):** Add `tray.py` (System Tray watchdog), `run_windows.bat`, and `build_windows.bat` (`PyInstaller`).

---

## 9. Acceptance Criteria
1. Launching `run_windows.bat` opens the default browser to `http://127.0.0.1:7860` within 5 seconds and places an active icon in the Windows System Tray.
2. Clicking **Start GPU Runtime** provisions a Colab L4 GPU, installs Ollama, and pulls `qwen3.6:27b` without opening a Colab notebook tab.
3. Opening the **GPU & Model Guide** tab displays the L4 vs. A100 `tokens/sec` table and best-fit models table, and clicking **Load Selected Model** pulls and activates that model on the connected GPU.
4. Sending a prompt in the Gradio UI streams tokens smoothly and updates the top bar with live VRAM usage and `tokens/sec`.
5. Configuring a third-party Windows app (e.g., VS Code Continue or a local Python script) to point at `http://localhost:11434/v1` successfully receives streamed completions from the same Colab GPU.
6. Leaving the app idle past the configured timeout—or clicking **Quit** in the Windows System Tray—terminates the Colab runtime via `DELETE /v1beta/runtimes/{runtimeId}`, verified by confirming zero active sessions in Colab's Resource Monitor.