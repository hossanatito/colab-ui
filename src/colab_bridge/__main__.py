"""Entry point: ``uv run colab-bridge`` (or ``python -m colab_bridge``).

Starts the dashboard (http://127.0.0.1:7860) and the local API
(http://127.0.0.1:11434). ``--headless`` runs only the local API.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import BackendKind, Settings, data_dir


def _print_catalog() -> None:
    from .catalog.catalog import default_catalog

    cat = default_catalog()
    for key, tier in cat.gpus.items():
        for v in tier.variants:
            presets = cat.presets_for(v)
            print(f"{key:5} {v.gpu_name:46} {v.vram_gb:6.1f} GB  ~{tier.units_per_hour:>4} units/hr  "
                  f"{len(presets)} presets fit at 8k context")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="colab-bridge", description="Colab-Ollama Bridge")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--where", action="store_true", help="print the data directory and exit")
    parser.add_argument("--catalog", action="store_true", help="print the GPU/model catalog summary and exit")
    parser.add_argument("--headless", action="store_true",
                        help="run the local API and protections without the dashboard")
    parser.add_argument("--backend", choices=[b.value for b in BackendKind],
                        help="override the backend for this run (colab, local, fake)")
    parser.add_argument("--start", action="store_true", help="start the GPU right away")
    parser.add_argument("--no-browser", action="store_true", help="don't open the dashboard in a browser")
    args = parser.parse_args(argv)

    if args.where:
        print(data_dir())
        return 0
    if args.catalog:
        _print_catalog()
        return 0
    settings = Settings.load()
    if args.backend:
        settings.backend = BackendKind(args.backend)
    from .logging_setup import setup_logging
    from .runner import main as run_main

    setup_logging()
    return run_main(settings, ui=not args.headless, start_gpu=args.start,
                    open_browser=False if args.no_browser else None)


if __name__ == "__main__":
    sys.exit(main())
