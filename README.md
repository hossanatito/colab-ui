# Colab-Ollama Bridge

Run Ollama on the GPU included with your Google AI Pro plan (Google Colab), and use it from Windows
as if it were installed locally: a Gradio dashboard on `http://127.0.0.1:7860` and an
Ollama/OpenAI-compatible endpoint on `http://127.0.0.1:11434`.

> **Status:** under construction. See [`docs/PLAN.md`](docs/PLAN.md) for the build plan.
> Phase 0 (the feasibility spike) is in [`spikes/`](spikes/README.md).

## Development

```sh
uv sync            # installs Python 3.12 and all dependencies from uv.lock
uv run pytest      # unit tests (no Google account or GPU needed)
uv run ruff check  # lint
```

### Run it

```sh
uv run colab-bridge --backend fake    # dashboard on http://127.0.0.1:7860 with a simulated GPU
uv run colab-bridge                    # the real thing (needs the Colab backend, Phase 2A, and the Setup tab)
```

The dashboard opens in your browser. Ctrl+C releases the GPU and exits.

### Headless mode (local API only)

```sh
uv run colab-bridge --headless --backend fake    # simulated GPU, for trying clients
uv run colab-bridge --headless --backend local   # forwards to an Ollama you already run locally
```

It prints the endpoint and API key. Point any Ollama or OpenAI client at it, for example:

```sh
curl http://127.0.0.1:11434/api/chat -H "Authorization: Bearer <key>" \
     -d '{"model":"qwen3:8b","messages":[{"role":"user","content":"hello"}]}'
```

When port 11434 is taken (for example by a local Ollama), it serves on 11435 instead and says so.
Ctrl+C releases the GPU before exiting.
