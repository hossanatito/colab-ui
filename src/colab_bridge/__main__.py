"""Entry point: ``uv run colab-bridge`` (or ``python -m colab_bridge``).

Phase 1 only exposes diagnostics; the servers, tray and UI are wired up in
Phases 2-4.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import Settings, data_dir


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
    args = parser.parse_args(argv)

    if args.where:
        print(data_dir())
        return 0
    if args.catalog:
        _print_catalog()
        return 0
    settings = Settings.load()
    print(f"Colab-Ollama Bridge {__version__}: backend={settings.backend}, data in {data_dir()}")
    print("The dashboard and proxy arrive in Phase 2-3. Try --catalog.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
