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
