# GC-Labs

Run Ollama on the GPU that comes with your Google AI Pro plan (Google Colab), and use it on Windows
as if Ollama were installed on your PC:

- a **dashboard** at `http://127.0.0.1:7860`: chat, GPU and model guide, request log, setup;
- a **local API** at `http://127.0.0.1:11434`, compatible with Ollama and OpenAI, for VS Code Continue,
  Cline, Open WebUI, scripts and anything else that speaks to Ollama;
- a **tray icon** that shows whether a GPU is running and lets you stop it with one click.

The GPU starts only when you ask for it (or when an app sends a request, if you allow that), and it is
released when you stop it, go idle, quit, shut down or put the PC to sleep.

GC-Labs was called *Colab-Ollama Bridge* before. Updating keeps everything: the data folder moves
from `%APPDATA%\ColabOllamaBridge` to `%APPDATA%\GC-Labs` on first start, the API key stays the same,
and `install_shortcut.ps1` replaces the old shortcuts. The Python package is still `colab_bridge`.

> **Status (December 2026).** Complete. All 14 acceptance checks pass on Windows with a real Google
> AI Pro account: chat, the local API and its protections, auto-start, and every way the GPU gets
> stopped (idle timeout, tray Quit, sleep, a crash, the process being killed). See
> [`docs/PLAN.md`](docs/PLAN.md). To try the app without spending compute units, start it with
> `--backend fake`: a **simulated GPU**, marked by an orange label in the top bar, that answers with
> test text.

---

## Quick start (Windows 10 or 11)

1. Download this repository: **Code → Download ZIP** on GitHub, then extract it, or `git clone` it.
2. Double-click **`run_windows.bat`**.
   - The first run installs [`uv`](https://docs.astral.sh/uv/) if you don't have it (through `winget`,
     or Astral's official installer if `winget` is missing). `uv` then installs Python 3.12 and the
     exact package versions this app was tested with into a `.venv` folder next to the script.
     Nothing else on your PC is changed. Allow a minute or two.
   - Later runs start in a few seconds.
3. Your browser opens at once on a *GC-Labs is starting* page that says what the app is doing, and turns
   into the dashboard by itself when it's ready. An icon appears in the system tray (near the clock; it may
   be hidden under the **^** arrow).
4. Optional: create shortcuts so you don't need the `.bat` file again. Open PowerShell in the folder and run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install_shortcut.ps1            # desktop + Start menu
   powershell -ExecutionPolicy Bypass -File .\install_shortcut.ps1 -Startup   # also start with Windows
   ```

   After you update the app (a new ZIP or `git pull`), run `run_windows.bat` once so the packages
   match the new version.

**Closing the browser tab does not stop the app.** The tray icon keeps it running so your other
apps can keep using the local API. To quit, right-click the tray icon → **Release GPU & quit**.
Quitting always releases the GPU first.

Launcher options:

| Command | What it does |
|---|---|
| `run_windows.bat` | Starts the app with no console window |
| `run_windows.bat --console` | Starts it with a console that shows the log (useful when something is wrong) |
| `run_windows.bat --setup-only` | Installs or updates the packages and exits |
| `run_windows.bat --console --headless` | Local API only, no dashboard or tray (see [Headless mode](#headless-mode)) |

Launching it a second time doesn't start a second copy; it opens the dashboard of the one already running.

---

## First-time Google setup (the Setup tab)

The **Setup** tab opens by itself until the app has a Google credential. It uses Google's own
command-line tool, `gcloud`, and shows you each command before it runs it. Press **Run this step**
for each step in order:

| Step | Command it runs | Why |
|---|---|---|
| Install gcloud | `winget install Google.CloudSDK` | Only shown if `gcloud` isn't installed |
| Sign in | `gcloud auth login` | Opens your browser to sign in with your Google AI Pro account |
| Project | `gcloud projects create gc-labs-…` (or use one you have) | Google requires a project to call the Colab API |
| Enable the API | `gcloud services enable colaboratory.googleapis.com` | Turns on the Colab API for that project |
| Drive API | `gcloud services enable drive.googleapis.com` | Only shown when the model cache on Drive is on |
| App credential | `gcloud auth application-default login --scopes=…` | Opens your browser again; this is the sign-in the app uses. With the model cache on, it also asks for Drive access (only to files the app creates) |
| Quota project | `gcloud auth application-default set-quota-project …` | Bills API quota (not compute units) to your project; it's free |

**Security notes** (also shown in the tab):

- `gcloud` keeps a refresh token in `%APPDATA%\gcloud\`. Any program running as your Windows user
  can read it. That is how `gcloud` works for every developer, and it is the trade-off for not having
  to create an OAuth client by hand (whose tokens expire every 7 days in testing mode).
- The app asks only for the scopes it needs (Colab, your email, and the `cloud-platform` scope `gcloud`
  requires). Tokens it sends to the Colab VM are limited to Colab and expire within an hour.
- **Sign out and revoke** (in the **Sign out** section of the tab) runs
  `gcloud auth application-default revoke`, which cancels the credential with Google.
- Nothing is sent anywhere except Google. The dashboard has no analytics, loads no web fonts and
  makes no outside requests.

---

## Using it

### Start a GPU and chat

1. In the **Colab GPU** card at the foot of the left rail, pick a **GPU** (or *Auto*, which tries L4 first and falls back to
   others if it's full) and press **Start GPU**. Each GPU is labelled by strength, from *Basic* (T4) through
   *Standard* (L4), *Strong* (A100 40 GB) and *Very strong* (A100 80 GB, G4) to *Maximum* (H100), with
   its cost in units per hour. It takes about 2–4 minutes: the top bar shows
   *Provisioning → Installing Ollama → Pulling Model → Ready*.
2. Pick a **Model** in the chip above the message box (the list shows only models that fit the GPU; for any
   other Ollama tag, use **Another Ollama model** on the GPUs & Models page). Once the GPU is ready, **Download model** fetches it ahead of your first message;
   the progress shows under the message box.
3. Chat on the **Chat** page. Next to the model, choose how much it thinks: **Thinking on / off** for models
   such as Qwen3 and DeepSeek-R1, **Low / Medium / High** for GPT-OSS; the choice is hidden for models that
   don't think. Their reasoning shows in a collapsible block. The right rail lists your chats, holds
   **Parameters** (system prompt, temperature, context length) and shows how much of the context window the
   chat fills.

You don't have to press Start GPU: sending a chat message starts it for you.

If every GPU is taken, *Auto* keeps trying (every 8 seconds at first, then once a minute) for up to
30 minutes, and the top bar shows how long it has waited. **Stop waiting** gives up. Change the wait
under Setup → GPU protections → *When every GPU is taken, keep trying for*, up to *Until I stop*.

More in the chat:

- **Retry** under a reply asks again; **Edit** on your message changes it and sends it again. Both drop
  what came after.
- **Attach** images (for models that see, such as Qwen 3.6, Gemma 4 and Llama 4) and text files (code, CSV,
  Markdown, JSON). Each file shows as its own bubble. PDFs and Office files aren't supported.
- Each chat **remembers its model and parameters**; opening it brings them back.
- When a chat fills 85% of the context window, **Summarise and continue** starts a new chat that begins
  with a summary of this one.
- **Export** saves the open chat as Markdown; **Export all chats** saves a zip with every chat as
  Markdown, all of them as JSON, and their files.
- **Select** (next to *Chats*) puts a tick box on each chat: tick some and press **Delete**, or
  **Select all**. **Delete all chats** clears the whole history, including chats from your apps.
- Deleting, emptying the Drive cache, signing out and making a new API key ask first, in the app's
  own dialog. **Cancel** has the focus, so Enter never deletes by accident; Escape cancels.

The top bar shows the state, GPU, memory use, last speed, session time, **units used this session**
and your **balance** with the hours it lasts at the current rate.

### GPUs & Models page

- Cards for each GPU your account can use: its strength (five bars, *Basic* to *Maximum*), memory,
  bandwidth, units per hour and the hours your balance buys. Hover a GPU's name for the full card name.
- A table of models for the chosen GPU at the chosen context length, with memory needed, whether it
  fits (or the longest context that does) and estimated speed. Click a row and press **Load selected model**: it switches to Chat with that model and context
  length, downloads the model and loads it with that context window (or starts the GPU first).
- **Run speed test** (shown while a GPU is ready) measures the real speed of the loaded model on your GPU and saves it. Your
  results then appear next to the estimates.

Which GPU to pick:

| GPU | Strength | Memory | ~Units/hour | Good for |
|---|---|---|---|---|
| T4 | Basic | 15 GB | 2 | Small models (8B–14B) |
| **L4** (default) | Standard | 22 GB | 3 | The best value for models up to ~30B, such as `qwen3.6:27b` |
| A100 | Strong (40 GB) or Very strong (80 GB) | 40 or 80 GB | ~11 | Colab chooses 40 or 80 GB; the app detects which you got |
| G4 (RTX PRO 6000) | Very strong | 96 GB | ~8 | Big models (70B, 120B MoE) at about half the H100's price |
| H100 | Maximum | 80 GB | ~18 | The fastest, and the most expensive |

Strength combines memory (which models fit) and memory bandwidth (how fast they answer), on a
scale of 1 to 5.

The rates are fallbacks. While a GPU runs, the app shows the live rate that Colab reports.

### Health page

One row each for the GPU machine, Ollama (with its version), the connection to the GPU, the last
heartbeat, the dead-man's switch (minutes left before the VM ends itself if the app goes quiet), idle
shutdown, the local API and the Google sign-in. **Check now** runs a heartbeat at once.

### Keep models on Google Drive

Turn on **Keep downloaded models on Google Drive** under Setup → *Model cache on Google Drive*. After
a model downloads on the GPU, the app copies it to a *GC-Labs model cache* folder on your Drive, in
the background. The next GPU copies it from Drive in a fraction of the time instead of downloading it
again; if that fails, it downloads as before.

- It uses your Drive storage: a 27B model takes about 17 GB, and free accounts have 15 GB. A model
  that doesn't fit is skipped, with a notice. Models that share layers store them once.
- A model copied from Drive is the version you saved. To get a newer one, empty the cache.
- The app can see only the files it creates on your Drive (the `drive.file` permission).
- Turning it on adds two Setup steps: **Turn on the Drive API** and the sign-in again with Drive access.
- **Check the cache** lists what it holds and the space used; **Empty the cache** deletes the folder.

### Use it from other apps (the local API)

The **API & Logs** page has the addresses and the API key, with copy buttons, and ready-to-paste
settings for each client with your key filled in. The local API's details appear only there.

| Setting | Value |
|---|---|
| Ollama URL | `http://127.0.0.1:11434` |
| OpenAI-compatible URL | `http://127.0.0.1:11434/v1` |
| API key | Shown on **API & Logs** (**Show key**). Send it as `Authorization: Bearer <key>` or `x-api-key: <key>` |

Examples:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="<your key>")
for chunk in client.chat.completions.create(model="qwen3.6:27b", stream=True,
                                            messages=[{"role": "user", "content": "Hello"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

```sh
curl http://127.0.0.1:11434/api/chat -H "Authorization: Bearer <your key>" \
     -d '{"model":"qwen3.6:27b","messages":[{"role":"user","content":"Hello"}]}'
```

- **VS Code Continue / Cline:** choose the Ollama provider with the URL above and the key, or the
  OpenAI-compatible provider with the `/v1` URL. The API & Logs tab has the exact settings.
- **Open WebUI in Docker:** use `http://host.docker.internal:11434` as the Ollama URL. If you open
  Open WebUI in your browser at a local address, add that address (for example
  `http://localhost:3000`) under API & Logs → Access → **Allowed browser origins**.
- Requests from other apps appear in the **API & Logs** tab. Chat requests are also saved to your
  chat history, tagged with the app's name, and one conversation in VS Code stays one thread.
  Autocomplete requests go to the log only.
- Listing models (`/api/tags`, `/v1/models`) works even while the GPU is off, from a cache, and
  costs nothing.

If another program (such as a local Ollama install) already uses port 11434, the app uses 11435
instead and tells you when it starts. It never takes over the port of your local Ollama.

---

## What protects your compute units

| Protection | Default | Where to change it |
|---|---|---|
| **Stop when idle**: no chat or API request for the set time releases the GPU, with a 60-second warning first. A request still running is never cut off. | 30 min | Setup → GPU protections → *Stop when idle for* |
| **Stop on sleep**: putting the PC to sleep releases the GPU. If Windows sleeps too fast, it's released as soon as the PC wakes. | On | *Stop the GPU when this PC sleeps* |
| **Shutdown, sign-out or restart** releases the GPU first. Windows shows "Releasing the Colab GPU so it stops using compute units" while it does. | Always | — |
| **Quit** (tray or Ctrl+C) releases the GPU first. | Always | — |
| **Dead-man's switch**: if the app disappears without saying goodbye (crash, power cut, Task Manager), the VM ends itself after 10 minutes without hearing from it. | 10 min | — |
| **Crash recovery**: the next launch releases a runtime the app left behind. A notebook you opened yourself in Colab is never touched, only reported. | Always | — |
| **Minimum balance**: refuse to start when your balance is below this. | 5 units | *Don't start below this balance* |
| **Session cap**: stop after this many units in one session. | No limit | *Stop after this many units per session* |
| **Auto price limit**: *Auto* skips GPUs that cost more than this per hour. | No limit | *Auto: skip GPUs costing more than this many units an hour* |
| **Wait for a free GPU**: how long *Auto* keeps trying when every GPU is taken. | 30 min | *When every GPU is taken, keep trying for* |
| **Auto-start on request**: an app's request starts the GPU. Turn it off and such requests get a clear "GPU is off" error instead. It won't restart within 5 minutes of an idle stop. | On | *Start the GPU when an app sends a request*, or the tray menu |

The **tray icon** shows the state at a glance: grey off, amber starting or stopping, green ready,
red error. Its menu has Open dashboard, Start GPU, **Stop & release GPU**, Auto-start on request,
Copy local API address and **Release GPU & quit**. Windows notifications tell you when an app
starts the GPU, when idle shutdown is about to happen and when a budget rule stops it.

---

## FAQ

**Where is my data?** In `%APPDATA%\GC-Labs\`: `settings.json`, `history.db` (chat history),
`logs\`. Run `.venv\Scripts\python -m colab_bridge --where` to print the folder. The API key is kept in
Windows Credential Manager, and the Google credential is the one `gcloud` keeps. Files you attach are kept in
`attachments\`. Nothing is uploaded except your prompts and files to your own Colab GPU and, if you turn on the
model cache, models to your own Google Drive.

**Does it cost anything when the GPU is off?** No. Units are used only while a GPU runtime exists.
The top bar shows when one is running, and so does the tray icon.

**I closed the browser. Is the GPU still running?** The app is, and the GPU is too if it was started.
Idle shutdown still applies. Click the tray icon to reopen the dashboard, or use its menu to stop.

**My app says 401.** The key is missing or wrong. Copy it again from **API & Logs**. If an app has no
way to send a key, you can turn off **Require API key**: then any program on your PC can use the API.

**My app says 503 "GPU is off".** Auto-start on request is off, the minimum balance or session cap
blocked a start, or the GPU was idle-stopped less than 5 minutes ago. The message says which.

**A model won't load: "doesn't fit".** Pick a bigger GPU, a smaller model or a shorter context. The
Guide tab shows which models fit each GPU at each context length.

**Is it safe to leave running?** It listens only on `127.0.0.1`, so other devices on your network
can't reach it. Web pages can't call the local API (browser origins are blocked unless you allow
them), and it rejects requests that don't name a local host, which stops DNS-rebinding tricks.

**How do I uninstall it?** Quit from the tray, delete the folder, delete the shortcuts and, if you
want, `%APPDATA%\GC-Labs`. To cancel the Google credential, use **Sign out and revoke** first.

**Something went wrong.** Start it with `run_windows.bat --console` to see the log, or open the
**API & Logs** tab → **App log**. The log never contains your API key or Google tokens.

---

## Headless mode

To run only the local API with no dashboard or tray (for example on a machine you don't sit at):

```sh
run_windows.bat --console --headless           # Colab GPU
run_windows.bat --console --headless --start   # and start the GPU at once
```

It prints the endpoint and API key. Ctrl+C releases the GPU and exits.

---

## Development

```sh
uv sync            # installs Python 3.12 and all dependencies from uv.lock
uv run pytest      # unit tests (no Google account or GPU needed)
uv run ruff check  # lint
```

```sh
uv run gc-labs --backend fake    # the dashboard with a simulated GPU
uv run gc-labs --backend local   # forwards to an Ollama already running on this PC
uv run gc-labs --headless --backend fake --no-tray
uv run gc-labs --catalog             # GPU strength grades and which preset models fit
```

The code is in `src/colab_bridge/`. [`docs/PRD_v1.2.md`](docs/PRD_v1.2.md) is the current
requirements document, and [`docs/PLAN.md`](docs/PLAN.md) is the build plan with what's done.
CI runs the tests on Windows and Linux, and checks the Windows launcher and shortcut script.
