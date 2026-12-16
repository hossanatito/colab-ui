# Phase 0 spike: run this on your Windows PC

This script checks, on your real Google account, the parts of the plan that
can't be proven from documentation alone. It has two stages:

| Stage | Command | Cost |
|---|---|---|
| 1. Sign-in and account checks | `uv run python spikes/colab_spike.py --free-only` | **Nothing**: no runtime is created |
| 2. Full test on one small GPU | `uv run python spikes/colab_spike.py` | About **1–1.5 compute units** (T4, under 25 min) |

Stage 2 asks you to type `yes` before it creates anything. It **always deletes
the runtime**: when it finishes, on any error, on Ctrl+C, and unconditionally
after 25 minutes. If the window is closed mid-run, see "If something goes wrong" below.

When it's done, send me the `spike_report.json` it writes. Access tokens,
proxy tokens and email addresses are removed from it. Skim it first if you like.

---

## One-time setup (about 10 minutes)

Open **PowerShell** (not as administrator) and run these one at a time.

### 1. Install the tools

```powershell
winget install --id Google.CloudSDK -e
winget install --id astral-sh.uv -e
winget install --id Git.Git -e
```

Close and reopen PowerShell afterwards so the new commands are on your PATH.

### 2. Google Cloud project and sign-in

Use the Google account that has your **Google AI Pro** plan.

```powershell
gcloud auth login
```

Create a project. The ID must be globally unique, so keep the random number:

```powershell
$proj = "gc-labs-$(Get-Random -Maximum 999999)"
gcloud projects create $proj
gcloud config set project $proj
gcloud services enable colaboratory.googleapis.com
```

Give applications on this PC a Colab sign-in. A browser window opens; approve it.

```powershell
gcloud auth application-default login "--scopes=openid,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/colaboratory"
gcloud auth application-default set-quota-project $proj
```

> **What this stores.** `gcloud` saves a sign-in token on your PC at
> `%APPDATA%\gcloud\application_default_credentials.json`. Programs running as
> your Windows user can read it. It includes the broad `cloud-platform`
> permission, which `gcloud` requires. The finished app will copy it into
> Windows Credential Manager and only ever use narrowed, Colab-only tokens.
> Check S2b in the spike verifies that narrowing works.
> To undo all of this later: `gcloud auth application-default revoke`.

### 3. Get the code

```powershell
cd $HOME
git clone -b ccr-5a4f3c4f-vxgl6r https://github.com/hossanatito/colab-ui.git
cd colab-ui
uv sync
```

`uv sync` downloads Python 3.12 and every dependency into `.venv` inside the
folder. Nothing is installed system-wide.

---

## Run it

```powershell
uv run python spikes/colab_spike.py --free-only
```

If every check says PASS (S2b may say FAIL, which is useful to know too), run the full test:

```powershell
uv run python spikes/colab_spike.py
```

Useful options:

| Option | What it does |
|---|---|
| `--gpu L4` | Test on a specific GPU instead of the cheapest eligible one (T4) |
| `--gpu CPU` | Cheapest possible run (~0.2 units); transport tests still work, GPU checks don't |
| `--max-minutes 15` | Lower the hard time limit |
| `--skip-deadman` | Skip the self-delete test (S7) |

## What each check proves

| Check | Question it answers |
|---|---|
| S1 | Do `fastcolab` and its dependencies work on Windows? |
| S2 | Does the `gcloud` sign-in reach the Colab API, and is the plan recognised as paid? |
| S2b | Can the app narrow its token to Colab-only access (for the dead-man's switch)? |
| S3 | Which GPUs can this account use? Can the app read the live balance and burn rate? |
| S4 | How long do provisioning, installing Ollama and pulling a model take? Does a busy kernel cell keep Ollama running? |
| S5a/b/c | Which of the three ways of reaching Ollama on the VM works, and does streaming arrive token by token? |
| S6 | Does a streaming reply survive the hourly proxy-token refresh? |
| S7 | Can the VM delete itself when the PC stops sending heartbeats? That's the protection against sleep, crashes and Wi-Fi drops. |
| S8 | Is the runtime really gone at the end? |

## If something goes wrong

- **The window was closed, or the PC slept mid-run.** The runtime may still be
  running and using units. Run:
  ```powershell
  uv run python spikes/colab_spike.py --cleanup
  ```
  It lists **all** your active Colab runtimes, including any you opened in the
  browser, and asks before deleting them. You can also check the Colab website:
  *Runtime → Manage sessions*.
- **S2 fails with "403 Forbidden" or "Colab API refused the sign-in".** The script now
  prints Google's reason and the command that fixes it. Usually the Colab API is off in the
  project your sign-in bills to:
  ```powershell
  Select-String quota_project_id $env:APPDATA\gcloud\application_default_credentials.json
  gcloud services enable colaboratory.googleapis.com --project <that project id>
  ```
- **"No usable Google credentials".** Repeat the `application-default login` step.
- **"cloud-platform scope is required but not requested".** PowerShell split the
  scope list at its commas. Keep the double quotes around `"--scopes=…"`.
- **"Token lacks the colaboratory scope".** The `--scopes=` part of the login
  command was cut off. Paste it again as one line.
- **S2 says the tier is FREE.** The signed-in account isn't the one with Google AI
  Pro. Run `gcloud auth application-default login ...` again and pick the right account.
