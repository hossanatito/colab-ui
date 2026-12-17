"""Entry point: ``uv run gc-labs`` (or ``python -m colab_bridge``).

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
    for tier in cat.gpus.values():
        for v in tier.variants:
            presets = cat.presets_for(v)
            print(f"{tier.key_for(v):8} {v.grade_label:11} {v.gpu_name:46} {v.vram_label:>6}  "
                  f"~{tier.units_per_hour:>4} units/hr  "
                  f"{len(presets)} presets fit at 8k context")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gc-labs", description="GC-Labs")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--where", action="store_true", help="print the data directory and exit")
    parser.add_argument("--catalog", action="store_true", help="print the GPU/model catalog summary and exit")
    parser.add_argument("--headless", action="store_true",
                        help="run the local API and protections without the dashboard")
    parser.add_argument("--backend", choices=[b.value for b in BackendKind],
                        help="override the backend for this run (colab, local, fake)")
    parser.add_argument("--start", action="store_true", help="start the GPU right away")
    parser.add_argument("--no-browser", action="store_true", help="don't open the dashboard in a browser")
    parser.add_argument("--no-tray", action="store_true", help="don't show the system-tray icon")
    parser.add_argument("--make-icon", metavar="PATH", help="write the app icon (.ico) and exit")
    args = parser.parse_args(argv)

    if args.where:
        print(data_dir())
        return 0
    if args.catalog:
        _print_catalog()
        return 0
    if args.make_icon:
        from .win.tray import write_ico

        write_ico(args.make_icon)
        return 0
    settings = Settings.load()
    if args.backend:
        settings.set_for_this_run(backend=BackendKind(args.backend))
    from .logging_setup import setup_logging
    from .runner import main as run_main

    setup_logging()
    return run_main(settings, ui=not args.headless, start_gpu=args.start,
                    open_browser=False if args.no_browser else None, tray=not args.no_tray)


if __name__ == "__main__":
    sys.exit(main())
