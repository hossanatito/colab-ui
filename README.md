# GC-Labs

Run [Ollama](https://ollama.com/) on your **Google Colab GPU** (Google AI Pro) and use it from Windows as if it were running locally.

- **Web Dashboard** (`http://127.0.0.1:7860`) — Chat with models, compare GPUs and model fit, inspect health/logs, and manage setup.
- **Local API** (`http://127.0.0.1:11434`) — Ollama- and OpenAI-compatible endpoints for VS Code (Continue, Cline), Open WebUI, scripts, and other local tools.
- **System Tray App** — Shows live GPU status at a glance and lets you stop & release the GPU in one click.
- **Compute Unit Safeguards** — The GPU only starts when needed and automatically releases on idle, sleep, quit, shutdown, or crash.

---

## Requirements

- **OS:** Windows 10 or Windows 11
- **Google Account:** Google Colab with GPU access / compute units (e.g., Google AI Pro)
- **Internet connection**
- **Installed automatically on first run** (no manual setup required):
  - [`uv`](https://docs.astral.sh/uv/) (installed via `winget` or Astral's official installer)
  - Python 3.12 and all Python dependencies (isolated in a local `.venv` folder)
  - Google Cloud CLI (`gcloud`), guided step-by-step inside the app's **Setup** tab
- **Optional:** Extra Google Drive storage if you enable the Drive model cache (a 27B model takes ~17 GB).

---

## How to Launch

### 1. Download the repository

Clone with Git:

```powershell
git clone https://github.com/hossanatito/colab-ui.git
cd colab-ui
```

Or click **Code → Download ZIP** on GitHub and extract it to a folder.

### 2. Run the launcher

Double-click **`run_windows.bat`**.

- **First run:** Automatically installs `uv`, Python 3.12, and all dependencies into `.venv` (takes 1–2 minutes; nothing else on your PC is modified).
- **Subsequent runs:** Starts in a few seconds.
- Your browser opens automatically to a startup page that transitions into the dashboard once ready, and an icon appears in the Windows system tray (near the clock, possibly under `^`).

> **Note:** Closing the browser tab does **not** stop GC-Labs or release the GPU—the app stays active in the system tray so local apps can keep using the API. To exit completely and release the GPU, right-click the tray icon and choose **Release GPU & quit**.

### 3. Complete first-time Google setup

On first launch, the **Setup** tab opens automatically until your Google credential is configured. Click **Run this step** in order for each guided step:

| Step | What it does |
|---|---|
| **Install gcloud** | Installs Google Cloud CLI via `winget` (only shown if not already installed) |
| **Sign in** | Opens your browser to sign in with your Google AI Pro account (`gcloud auth login`) |
| **Project** | Creates a `gc-labs-…` Google Cloud project (or lets you pick an existing one) |
| **Enable Colab API** | Enables `colaboratory.googleapis.com` for the project |
| **Enable Drive API** | Enables `drive.googleapis.com` (only shown if the Drive model cache is enabled) |
| **App credential** | Signs in for application-default credentials used by GC-Labs |
| **Quota project** | Sets your project for free API quota billing (does not use compute units) |

### Optional: Create Windows shortcuts

To launch GC-Labs from your Desktop or Start menu without opening the folder, run in PowerShell from the repo directory:

```powershell
powershell -ExecutionPolicy Bypass -File .\install_shortcut.ps1            # Desktop + Start menu
powershell -ExecutionPolicy Bypass -File .\install_shortcut.ps1 -Startup   # Also start with Windows
```

After updating GC-Labs (`git pull` or a new ZIP), run `run_windows.bat` once so dependencies stay in sync.

### Launcher options

| Command | Behavior |
|---|---|
| `run_windows.bat` | Starts the app with no console window (tray + browser) |
| `run_windows.bat --console` | Starts with a console window showing live logs (helpful for troubleshooting) |
| `run_windows.bat --setup-only` | Installs or updates dependencies and exits |
| `run_windows.bat --console --headless` | Runs the local API only (no dashboard or tray) |
| `run_windows.bat --console --headless --start` | Headless mode and immediately starts a GPU |
| `run_windows.bat --console --backend fake` | Runs with a simulated GPU (no Google account or compute units needed) |

Launching a second time will not start a duplicate instance—it simply opens the existing dashboard.

---

## How to Use

### Chat in the dashboard

1. **Start a GPU (optional):** In the **Colab GPU** card at the bottom of the left sidebar, choose a GPU (or leave it on **Auto**, which tries L4 first and falls back if unavailable) and click **Start GPU**. Provisioning takes ~2–4 minutes (`Provisioning → Installing Ollama → Pulling Model → Ready`).
   - *Tip:* You don't have to click Start GPU manually—sending a chat message starts it automatically.
2. **Choose a model:** Select a model above the message box (filtered to models that fit the active GPU). Click **Download model** to pull it ahead of time, or use **Another Ollama model** on the **GPUs & Models** page for any custom Ollama tag.
3. **Start chatting:**
   - **Thinking controls:** Toggle thinking on/off (e.g., Qwen3, DeepSeek-R1) or choose Low / Medium / High (e.g., GPT-OSS) when supported.
   - **Attachments:** Attach images (for vision-capable models) and text files (code, CSV, Markdown, JSON). PDFs and Office files are not supported.
   - **Parameters & history:** Adjust system prompt, temperature, and context length in the right sidebar. Each chat remembers its model and parameters.
   - **Thread tools:** Retry or edit messages, **Summarise and continue** when context hits 85%, export a chat as Markdown (or all chats as a ZIP), and bulk-select/delete chats.

The top bar displays live status, active GPU, VRAM usage, generation speed, session duration, **compute units used**, and your **remaining balance**.

### GPUs & Models

Open the **GPUs & Models** tab to compare available GPUs, see which models fit at a given context length, load a model directly into Chat, or click **Run speed test** on a running GPU to benchmark real throughput.

| GPU | Strength | VRAM | ~Units / hr | Best for |
|---|---|---|---|---|
| **T4** | Basic | 15 GB | 2 | Small models (8B–14B) |
| **L4** *(default)* | Standard | 22 GB | 3 | Best value for models up to ~30B (e.g., `qwen3.6:27b`) |
| **A100** | Strong / Very strong | 40 or 80 GB | ~11 | Larger models; Colab assigns 40 or 80 GB automatically |
| **G4** (RTX PRO 6000) | Very strong | 96 GB | ~8 | Large models (70B, 120B MoE) at roughly half the H100 rate |
| **H100** | Maximum | 80 GB | ~18 | Fastest throughput, highest compute-unit cost |

*Rates shown are fallback estimates; while a GPU is running, the dashboard displays the live rate reported by Colab.*

### Connect other apps (Local API)

Open the **API & Logs** tab to view your endpoints, copy your API key, and grab ready-to-paste client configs.

| Setting | Value |
|---|---|
| **Ollama URL** | `http://127.0.0.1:11434` *(uses `11435` automatically if `11434` is already taken)* |
| **OpenAI-compatible URL** | `http://127.0.0.1:11434/v1` |
| **API key** | Found in **API & Logs → Show key** (`Authorization: Bearer <key>` or `x-api-key: <key>`) |

**Python (OpenAI SDK):**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="<your-key>")
stream = client.chat.completions.create(
    model="qwen3.6:27b",
    stream=True,
    messages=[{"role": "user", "content": "Hello"}],
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

**cURL (Ollama API):**

```sh
curl http://127.0.0.1:11434/api/chat \
  -H "Authorization: Bearer <your-key>" \
  -d '{"model":"qwen3.6:27b","messages":[{"role":"user","content":"Hello"}]}'
```

**Client tips:**
- **VS Code (Continue / Cline):** Select the Ollama provider (`http://127.0.0.1:11434`) or OpenAI-compatible provider (`http://127.0.0.1:11434/v1`) and paste your API key.
- **Open WebUI (Docker):** Use `http://host.docker.internal:11434` as the Ollama URL, and add your browser origin (e.g., `http://localhost:3000`) under **API & Logs → Access → Allowed browser origins**.
- Listing models (`/api/tags`, `/v1/models`) is served from cache while the GPU is off and costs 0 compute units.

### Optional: Cache models on Google Drive

Enable **Keep downloaded models on Google Drive** under **Setup → Model cache on Google Drive** to back up downloaded models to a *GC-Labs model cache* folder on your Drive. Future GPU sessions restore models from Drive much faster than re-downloading them.

- Uses only the `drive.file` scope (GC-Labs can only access files it creates).
- Enabling it adds two Setup steps: enabling the Drive API and re-signing in with Drive access.
- Use **Check the cache** to inspect stored models or **Empty the cache** to reclaim Drive space.

### Compute unit protections & system tray

GC-Labs includes multiple safeguards to prevent wasted compute units:

| Safeguard | Default | Configurable in |
|---|---|---|
| **Idle shutdown** | 30 min (60s warning; never cuts off active requests) | Setup → GPU protections |
| **Stop on PC sleep** | On (releases on sleep or immediately on wake) | Setup → GPU protections |
| **Shutdown / restart / quit** | Always releases the GPU before exiting | Always on |
| **Dead-man's switch** | VM self-terminates after 10 min without heartbeat (crash/power loss) | Always on |
| **Crash recovery** | Cleans up leftover GC-Labs runtimes on next launch (never touches your own Colab notebooks) | Always on |
| **Minimum balance guard** | Refuses to start below 5 units | Setup → GPU protections |
| **Session unit cap** | No limit | Setup → GPU protections |
| **Auto GPU price limit** | No limit (skips GPUs above hourly cap) | Setup → GPU protections |
| **Queue retry timeout** | 30 min when all GPUs are busy | Setup → GPU protections |
| **Auto-start on API request** | On (5 min cooldown after an idle stop) | Setup or tray menu |

**System tray icon colors:** Grey (off), Amber (starting/stopping), Green (ready), Red (error).  
Check the **Health** tab anytime for live status on the VM, Ollama version, SSH tunnel, heartbeat, and dead-man's switch countdown.

---

## Security & Privacy

- **Local-only binding:** The API and dashboard bind strictly to `127.0.0.1`, blocking external network access, unauthorized browser origins, and DNS-rebinding attacks.
- **Scoped credentials:** Tokens sent to the Colab VM are scoped to Colab and expire within an hour. Your API key is stored in Windows Credential Manager; Google auth uses standard `gcloud` credentials in `%APPDATA%\gcloud\`.
- **No telemetry:** Nothing is sent anywhere except Google (your Colab GPU and, if enabled, your Google Drive).
- **Revoking access:** Use **Setup → Sign out → Sign out and revoke** to revoke your `gcloud` application-default credential.

---

## FAQ & Troubleshooting

- **Where is my data stored?**  
  In `%APPDATA%\GC-Labs\` (`settings.json`, `history.db`, `attachments\`, `logs\`). Run `.venv\Scripts\python -m colab_bridge --where` to print the path.
- **Upgrading from Colab-Ollama Bridge?**  
  Your data migrates automatically from `%APPDATA%\ColabOllamaBridge` to `%APPDATA%\GC-Labs` on first launch, your API key stays intact, and `install_shortcut.ps1` replaces old shortcuts.
- **Does it cost anything while the GPU is off?**  
  No. Compute units are only consumed while a Colab GPU runtime is active.
- **My app gets `401 Unauthorized`.**  
  Check that your API key matches **API & Logs → Show key**. If a client cannot send an API key, you can disable **Require API key** in **API & Logs** (allows any local app on your PC).
- **My app gets `503 GPU is off`.**  
  Auto-start on request is turned off, a balance/session limit was reached, or the GPU hit an idle stop within the last 5 minutes. The error response states the exact reason.
- **A model won't load ("doesn't fit").**  
  Choose a larger GPU, a smaller model, or a shorter context length. Check **GPUs & Models** to see what fits.
- **Something went wrong — where are the logs?**  
  Run `run_windows.bat --console`, or open **API & Logs → App log**. Logs never include your API key or Google tokens.
- **How do I uninstall?**  
  1. *(Optional)* Click **Sign out and revoke** in the **Setup** tab.
  2. Right-click the tray icon → **Release GPU & quit**.
  3. Delete the repo folder, any shortcuts you created, and (if desired) `%APPDATA%\GC-Labs`.

---

## Development

```powershell
uv sync            # Install Python 3.12 and all dev dependencies from uv.lock
uv run pytest      # Run unit tests (no Google account or GPU needed)
uv run ruff check  # Run linter
```

Useful dev commands:

```powershell
uv run gc-labs --backend fake                # Dashboard with a simulated GPU
uv run gc-labs --backend local               # Forward to a local Ollama instance
uv run gc-labs --headless --backend fake --no-tray
uv run gc-labs --catalog                     # Print GPU grades and preset model fit
```

Source code lives in `src/colab_bridge/`. See [`docs/PRD_v1.2.md`](docs/PRD_v1.2.md) for product requirements and [`docs/PLAN.md`](docs/PLAN.md) for the implementation plan.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
