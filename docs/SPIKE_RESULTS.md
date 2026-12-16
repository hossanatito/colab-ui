# Phase 0 spike results

Run 1: 16 Dec 2026, Windows 11 (AMD64), Python 3.12, fastcolab 0.0.2, personal Gmail account on
Google AI Pro (`SUBSCRIPTION_TIER_PRO`). T4, 7.7 minutes in all, about 0.3 compute units.

## What it proved

| Check | Result | What it means for the app |
|---|---|---|
| S1 fastcolab on Windows | Pass (Proactor event loop) | The Colab library works as-is on Windows. |
| S2 Sign-in via `gcloud` ADC | Pass, tier Pro | The Setup tab's `gcloud` route works with a personal account. Google refuses the API's **discovery document** when it's requested with ADC plus a quota project (403 `ACCESS_DENIED`), while real calls with the same credentials work. The app fetches the public discovery documents without credentials (see `connect_colab`). Without a quota project, real calls fail (`SERVICE_DISABLED` on gcloud's own project), so the quota project stays required. |
| S2b Colab-only token | Pass | A token narrowed to the `colaboratory` scope can be minted from the same refresh token: safe to send to the VM for the dead-man's switch. |
| S3 GPUs and balance | Pass | Eligible on Pro: T4, L4, A100, G4 (and CPU, TPU v5e-1 and v6e-1, which the app hides: Ollama needs a GPU). **H100 is not eligible on Pro.** `ccu-info` returned the balance (360 units) and burn rate (0 when idle). |
| S4 Provision + Ollama | Pass | Provisioning 7 s, installing Ollama 35 s, pulling `qwen3:0.6b` 7 s. A busy kernel cell keeps `ollama serve` running. Ollama 0.40.22, Tesla T4 15 GB, 53 GB RAM, 8 CPUs, 253 GB disk. |
| S5a Transport A: `/proxy/11434/` | **Fail** (404 on both paths) | The runtime's HTTP proxy doesn't reach arbitrary ports. |
| S5b Transport B: SSH over `wss://…/colab/ssh` + local port forward | Pass | Connects in 8.7 s. The first request through it took about 3 minutes and looked buffered; see "Open" below. |
| S5c Transport C: relay through the kernel | Pass | Works; 173 tok/s on the warm model. |
| S6 Token refresh mid-stream | Pass | The SSH tunnel keeps working after the proxy token is refreshed. |
| S7 Dead-man's switch | Pass, `delete` mode | The VM deletes its own runtime with the Colab-only token: gone 47 s after the last heartbeat (the test used a short timeout). |
| S8 Clean-up | Pass | No runtime left. |

## Decisions

- **Transport:** B (SSH port forward), with C (kernel relay) as the fallback. A is dropped.
- **Dead-man's switch:** the VM calls `runtimes.delete` on itself with a `colaboratory`-only token
  that the desktop pushes with each heartbeat; 10 minutes without a heartbeat ends the runtime.
- **GPU list:** only eligible GPU accelerators; TPUs and CPU are hidden. On Pro that's T4, L4,
  A100 and G4.
- **Client construction:** discovery documents are fetched anonymously.

## Run 2: stopped early

16 Dec 2026, `--skip-deadman`. Sign-in, GPU list and balance passed again (balance 359.9), and the T4
was ready in 4.5 s with Ollama installed in 34 s. Then one write through Colab's Jupyter file
service (`PUT /api/contents/...`) timed out after the previous one had worked, and the run stopped.
Clean-up still deleted the runtime.

**Decision:** every call to the runtime's Jupyter services is retried with back-off when it times out
or the connection drops (read-only checks freely; uploads overwrite, so they're safe to repeat).
Code that changes the machine, like the install, is not blindly re-run. The spike now does this and
records each retry in the report.

## Run 3: stopped early

16 Dec 2026, `--skip-deadman`. Same start (T4 in 4.5 s). This time the kernel WebSocket closed
("websocket connection lost") about 20 s into the Ollama install, which was running as an ordinary
cell whose output streamed back over that WebSocket. Clean-up deleted the runtime.

**Decision:** anything that takes more than a few seconds on the runtime (installing Ollama, pulling
a model, the Ollama supervisor) runs **detached**: in its own kernel, printing to a log file that
the desktop follows over plain HTTP reads, which are retried. A dropped connection then costs a
retry, not the job. A launch that drops is only repeated if the job's log shows it never started.
Short read-only checks are simply re-run. Two drops in the first two minutes of two runs, after a
clean run 1, say the backend must expect them routinely.

## Run 4: complete

16 Dec 2026, `--skip-deadman`, T4, 6.2 minutes, no retries needed.

| Measure | Result |
|---|---|
| SSH tunnel: connect / first request / later requests | 5.8 s / 0.88 s / 0.44 s |
| Warm reply through the tunnel (S6) | 118 tokens arrived over 0.67 s while Ollama generated for 0.69 s: **streams token by token** |
| Warm speed, `qwen3:0.6b` on T4 | ~171 tok/s (tunnel and kernel relay alike) |
| **First reply on a fresh GPU** | **155 s** to the first byte: Ollama load 82 s, prompt 61 s, generation 11 s (120 tokens at 10.6 tok/s). Run 1's first reply was ~170 s too. |
| Second reply, same model | 1.7 s to headers, load 0 s |
| Detached jobs | install 77.5 s in all for 33 s of work; pull 18 s vs 7 s in run 1: each new kernel costs ~10–40 s |

The cold-start cost is on the GPU machine, not the tunnel: Ollama's own timers account for it, and
the tunnel answered `/api/version` in under a second. On a fresh T4 every runtime pays it once;
the likeliest cause is CUDA warming up for the first time on a new VM. Whether L4 (the default) pays
the same is not measured yet.

## Decisions from run 4

- **Transport B confirmed** for streaming; C stays as the fallback.
- **Warm-up before Ready.** After the model is pulled, the runtime sends it a one-token request and
  only then reports *Ready* (shown as *Warming up model*). Otherwise the user's first message would
  wait minutes with no explanation.
- **Fewer kernels.** One detached job installs Ollama and then supervises `ollama serve` (one kernel,
  not two). Models are pulled through the tunnel with Ollama's own `/api/pull`, which streams
  progress to the sidebar and needs no kernel at all.
- **Expect dropped connections** (runs 2 and 3): retries and detached jobs as described above.

## Still worth measuring

- Cold start on **L4**: `uv run python spikes/colab_spike.py --skip-deadman --gpu L4` (~0.3 units).
